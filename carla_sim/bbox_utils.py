"""3D-to-2D bounding box projection, occlusion estimation, and collision logging.

Designed to work with live CARLA 1.0 actors/transforms as well as lightweight
mock objects during offline unit testing.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ProjectedBox:
    """Projected 2D bounding box and visibility metadata for a single actor."""

    track_id: int
    actor_class: str
    bbox: list[float]
    depth_m: float
    occlusion: float
    visibility: str  # "visible" | "occluded"

    def to_dict(self) -> dict[str, Any]:
        """Convert projection record to a JSON-serializable dictionary."""
        return {
            "track_id": self.track_id,
            "class": self.actor_class,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "depth_m": round(float(self.depth_m), 3),
            "occlusion": round(float(self.occlusion), 4),
            "visibility": self.visibility,
        }


def compute_camera_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Build the 3x3 pinhole camera intrinsic matrix K from resolution and horizontal FOV."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}.")
    if not (0.0 < fov_deg < 180.0):
        raise ValueError(f"FOV must lie in (0, 180) degrees, got {fov_deg}.")

    focal_px = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array(
        [
            [focal_px, 0.0, width / 2.0],
            [0.0, focal_px, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _extract_loc_rot(transform: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Extract (x, y, z) and (pitch, yaw, roll) from a CARLA Transform or mapping."""
    if isinstance(transform, Mapping):
        loc = transform["location"]
        rot = transform["rotation"]
        return (
            (float(loc["x"]), float(loc["y"]), float(loc["z"])),
            (float(rot["pitch"]), float(rot["yaw"]), float(rot["roll"])),
        )
    loc = transform.location
    rot = transform.rotation
    return (
        (float(loc.x), float(loc.y), float(loc.z)),
        (float(rot.pitch), float(rot.yaw), float(rot.roll)),
    )


def build_camera_to_world_matrix(transform: Any) -> np.ndarray:
    """Build 4x4 camera-to-world homogeneous matrix following UE/CARLA left-handed axes."""
    if hasattr(transform, "get_matrix") and callable(transform.get_matrix):
        return np.asarray(transform.get_matrix(), dtype=np.float64)

    (x, y, z), (pitch_deg, yaw_deg, roll_deg) = _extract_loc_rot(transform)
    c_y, s_y = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    c_p, s_p = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    c_r, s_r = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    # Matches CARLA/UE4-UE5 Transform::GetMatrix() convention.
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0] = c_p * c_y
    matrix[0, 1] = c_y * s_p * s_r - s_y * c_r
    matrix[0, 2] = -c_y * s_p * c_r - s_y * s_r
    matrix[0, 3] = x

    matrix[1, 0] = s_y * c_p
    matrix[1, 1] = s_y * s_p * s_r + c_y * c_r
    matrix[1, 2] = -s_y * s_p * c_r + c_y * s_r
    matrix[1, 3] = y

    matrix[2, 0] = s_p
    matrix[2, 1] = -c_p * s_r
    matrix[2, 2] = c_p * c_r
    matrix[2, 3] = z
    return matrix


def build_world_to_camera_matrix(transform: Any) -> np.ndarray:
    """Build 4x4 world-to-camera extrinsic matrix from a CARLA Transform or dict."""
    if hasattr(transform, "get_inverse_matrix") and callable(transform.get_inverse_matrix):
        return np.asarray(transform.get_inverse_matrix(), dtype=np.float64)
    return np.linalg.inv(build_camera_to_world_matrix(transform))


def get_actor_bbox_world_corners(actor: Any) -> np.ndarray:
    """Compute the 8 world-space 3D corners (8x3) of an actor's bounding box."""
    bbox = actor.bounding_box
    ex, ey, ez = float(bbox.extent.x), float(bbox.extent.y), float(bbox.extent.z)
    bx, by, bz = (
        float(bbox.location.x),
        float(bbox.location.y),
        float(bbox.location.z),
    )

    local_corners = np.array(
        [
            [bx - ex, by - ey, bz - ez],
            [bx + ex, by - ey, bz - ez],
            [bx + ex, by + ey, bz - ez],
            [bx - ex, by + ey, bz - ez],
            [bx - ex, by - ey, bz + ez],
            [bx + ex, by - ey, bz + ez],
            [bx + ex, by + ey, bz + ez],
            [bx - ex, by + ey, bz + ez],
        ],
        dtype=np.float64,
    )

    actor_to_world = build_camera_to_world_matrix(actor.get_transform())
    ones = np.ones((8, 1), dtype=np.float64)
    world_h = (actor_to_world @ np.hstack([local_corners, ones]).T).T
    return world_h[:, :3]


def _classify_actor(actor: Any) -> str:
    """Normalize CARLA actor type_id into a coarse semantic class name."""
    type_id = str(getattr(actor, "type_id", "")).lower()
    if type_id.startswith("walker."):
        return "pedestrian"
    if "truck" in type_id or "carlacola" in type_id or "firetruck" in type_id or "fuso" in type_id:
        return "truck"
    if "van" in type_id or "ambulance" in type_id or "sprinter" in type_id:
        return "van"
    if "motorcycle" in type_id or "harley" in type_id or "kawasaki" in type_id or "yamaha" in type_id:
        return "motorcycle"
    if "bicycle" in type_id or "bh." in type_id or "diamondback" in type_id or "gazelle" in type_id:
        return "bicycle"
    if type_id.startswith("vehicle."):
        return "car"
    return "object"


def _clip_segment_near_plane(
    p_in: np.ndarray,
    p_out: np.ndarray,
    z_near: float = 0.1,
) -> np.ndarray:
    """Interpolate a 3D point in CV camera frame onto the near plane z = z_near."""
    dz = p_in[2] - p_out[2]
    if abs(dz) < 1e-9:
        return p_in.copy()
    t = (z_near - p_out[2]) / dz
    return p_out + t * (p_in - p_out)


def project_3d_corners_to_2d(
    corners_world: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    *,
    z_near: float = 0.1,
    min_area_px: float = 16.0,
) -> tuple[list[float], float, float] | None:
    """Project 8 world 3D corners into a clipped 2D bbox [x1, y1, x2, y2].

    Returns `(clipped_bbox, mean_depth_m, truncation_ratio)` or `None` if the
    object is behind the camera or outside the image frustum.
    """
    ones = np.ones((corners_world.shape[0], 1), dtype=np.float64)
    cam_ue = (world_to_camera @ np.hstack([corners_world, ones]).T).T[:, :3]

    # Convert CARLA/UE camera frame (X=forward, Y=right, Z=up) -> CV frame (X=right, Y=down, Z=depth).
    cam_cv = np.column_stack([cam_ue[:, 1], -cam_ue[:, 2], cam_ue[:, 0]])

    in_front = cam_cv[:, 2] > z_near
    if not np.any(in_front):
        return None

    # Include front points plus near-plane intersections for edges crossing z_near.
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    pts_cv: list[np.ndarray] = [cam_cv[i] for i in range(8) if in_front[i]]
    for i, j in edges:
        if in_front[i] != in_front[j]:
            p_in = cam_cv[i] if in_front[i] else cam_cv[j]
            p_out = cam_cv[j] if in_front[i] else cam_cv[i]
            pts_cv.append(_clip_segment_near_plane(p_in, p_out, z_near=z_near))

    pts_arr = np.asarray(pts_cv, dtype=np.float64)
    proj = (intrinsics @ pts_arr.T).T
    us = proj[:, 0] / proj[:, 2]
    vs = proj[:, 1] / proj[:, 2]

    raw_x1, raw_y1 = float(np.min(us)), float(np.min(vs))
    raw_x2, raw_y2 = float(np.max(us)), float(np.max(vs))
    raw_area = max(0.0, raw_x2 - raw_x1) * max(0.0, raw_y2 - raw_y1)
    if raw_area <= 0.0:
        return None

    cx1 = max(0.0, min(float(width), raw_x1))
    cy1 = max(0.0, min(float(height), raw_y1))
    cx2 = max(0.0, min(float(width), raw_x2))
    cy2 = max(0.0, min(float(height), raw_y2))

    clipped_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if clipped_area < min_area_px or cx2 <= cx1 or cy2 <= cy1:
        return None

    truncation_ratio = max(0.0, min(1.0, 1.0 - (clipped_area / raw_area)))
    mean_depth = float(np.mean(pts_arr[:, 2]))
    return [cx1, cy1, cx2, cy2], mean_depth, truncation_ratio


def _box_intersection_area(a: list[float], b: list[float]) -> float:
    """Compute intersection area between two [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def project_actors_to_camera(
    actors: Sequence[Any],
    camera_transform: Any,
    width: int,
    height: int,
    fov_deg: float,
    *,
    max_distance_m: float = 60.0,
    min_area_px: float = 16.0,
    occlusion_threshold: float = 0.5,
) -> list[ProjectedBox]:
    """Project all vehicles/walkers within `max_distance_m` into a camera's 2D plane."""
    intrinsics = compute_camera_intrinsics(width, height, fov_deg)
    world_to_cam = build_world_to_camera_matrix(camera_transform)
    cam_loc, _ = _extract_loc_rot(camera_transform)
    cam_pos = np.asarray(cam_loc, dtype=np.float64)

    candidates: list[tuple[int, str, list[float], float, float]] = []
    for actor in actors:
        type_id = str(getattr(actor, "type_id", "")).lower()
        if not (type_id.startswith("vehicle.") or type_id.startswith("walker.")):
            continue
        if hasattr(actor, "is_alive") and not actor.is_alive:
            continue

        actor_loc, _ = _extract_loc_rot(actor.get_transform())
        dist = float(np.linalg.norm(np.asarray(actor_loc, dtype=np.float64) - cam_pos))
        if dist > max_distance_m:
            continue

        corners_world = get_actor_bbox_world_corners(actor)
        projected = project_3d_corners_to_2d(
            corners_world,
            world_to_cam,
            intrinsics,
            width,
            height,
            min_area_px=min_area_px,
        )
        if projected is None:
            continue
        bbox, depth_m, trunc_ratio = projected
        candidates.append((int(actor.id), _classify_actor(actor), bbox, depth_m, trunc_ratio))

    # Depth-sort front-to-back to estimate inter-object occlusion.
    candidates.sort(key=lambda item: item[3])
    results: list[ProjectedBox] = []
    for idx, (track_id, actor_class, bbox, depth_m, trunc_ratio) in enumerate(candidates):
        area = max(1e-6, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        covered_area = 0.0
        for closer in candidates[:idx]:
            covered_area += _box_intersection_area(bbox, closer[2])
        inter_occ = min(1.0, covered_area / area)
        occlusion = min(1.0, 1.0 - (1.0 - trunc_ratio) * (1.0 - inter_occ))
        visibility = "occluded" if occlusion >= occlusion_threshold else "visible"
        results.append(
            ProjectedBox(
                track_id=track_id,
                actor_class=actor_class,
                bbox=bbox,
                depth_m=depth_m,
                occlusion=occlusion,
                visibility=visibility,
            )
        )
    return results


class CollisionEventLogger:
    """Thread-safe collector for CARLA `sensor.other.collision` events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def record_event(self, event: Any) -> dict[str, Any]:
        """Extract timestamp, actor IDs, and impulse intensity from a collision event."""
        actor = getattr(event, "actor", None)
        other = getattr(event, "other_actor", None)
        impulse = getattr(event, "normal_impulse", None)

        if impulse is not None:
            ix, iy, iz = float(impulse.x), float(impulse.y), float(impulse.z)
            intensity = math.sqrt(ix * ix + iy * iy + iz * iz)
        else:
            ix, iy, iz, intensity = 0.0, 0.0, 0.0, 0.0

        record = {
            "frame": int(getattr(event, "frame", -1)),
            "timestamp": round(float(getattr(event, "timestamp", 0.0)), 4),
            "actor_id": int(getattr(actor, "id", -1)) if actor is not None else -1,
            "actor_type": str(getattr(actor, "type_id", "unknown")),
            "other_actor_id": int(getattr(other, "id", -1)) if other is not None else -1,
            "other_actor_type": str(getattr(other, "type_id", "unknown")),
            "normal_impulse": [round(ix, 4), round(iy, 4), round(iz, 4)],
            "impulse_intensity": round(intensity, 4),
        }
        with self._lock:
            self._events.append(record)
        return record

    def get_events(self) -> list[dict[str, Any]]:
        """Return a shallow copy of all logged collision events."""
        with self._lock:
            return list(self._events)

    def save(self, path: str | Path) -> Path:
        """Persist logged collision events to `gt_events.json`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.get_events(), indent=2), encoding="utf-8")
        return target
