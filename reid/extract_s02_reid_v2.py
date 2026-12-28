import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from torchvision import transforms, models

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
CKPT_PATH = Path(r"C:\Users\LENOVO\EVI-VLA\checkpoints\reid_resnet50_cityflow_v2.pth")
OUT_NPZ = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_reid_v2_features.npz")

DEVICE = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
SAMPLES_PER_TRACK = 8
BATCH_SIZE = 64


class ResNet50ReID(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet50(weights=None)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.bottleneck = nn.BatchNorm1d(2048)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, num_classes, bias=False)

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        bn_feat = self.bottleneck(feat)
        return F.normalize(bn_feat, dim=1)


def load_v2_reid():
    print(f"Loading v2 Re-ID checkpoint from {CKPT_PATH} on {DEVICE}...")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    img_size = tuple(ckpt.get("img_size", (224, 224)))
    model = ResNet50ReID(ckpt["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.eval().to(DEVICE)
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, tf


@torch.no_grad()
def encode_crops_tta(model, tf, crops_rgb):
    feats = []
    for i in range(0, len(crops_rgb), BATCH_SIZE):
        batch = torch.stack([tf(c) for c in crops_rgb[i : i + BATCH_SIZE]]).to(DEVICE)
        emb1 = model(batch)
        emb2 = model(torch.flip(batch, dims=[3]))
        emb = F.normalize(emb1 + emb2, dim=1)
        feats.append(emb.cpu().numpy())
    return np.vstack(feats)


def main():
    model, tf = load_v2_reid()
    cams = ["c006", "c007", "c008", "c009"]

    all_cam_ids, all_track_ids, all_t_starts, all_t_ends, all_embs = [], [], [], [], []

    for cam in cams:
        df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        video_path = S02_DIR / cam / "vdo.avi"

        frame_requests = {}
        track_meta = {}
        for tid, grp in df.groupby("track_id"):
            grp = grp.sort_values("frame")
            track_meta[tid] = (float(grp["timestamp"].min()), float(grp["timestamp"].max()))
            idxs = np.linspace(0, len(grp) - 1, min(SAMPLES_PER_TRACK, len(grp)), dtype=int)
            for _, row in grp.iloc[idxs].iterrows():
                f_idx = int(row["frame"])
                frame_requests.setdefault(f_idx, []).append(
                    (int(tid), int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]))
                )

        cap = cv2.VideoCapture(str(video_path))
        crop_list, crop_tids = [], []
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_idx += 1
            if f_idx in frame_requests:
                h, w = frame.shape[:2]
                for tid, x1, y1, x2, y2 in frame_requests[f_idx]:
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 - x1 >= 10 and y2 - y1 >= 10:
                        crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                        crop_list.append(crop_rgb)
                        crop_tids.append(tid)
        cap.release()

        print(f"{cam}: extracted {len(crop_list)} crops for {len(track_meta)} tracklets -> encoding...")
        crop_embs = encode_crops_tta(model, tf, crop_list)

        tid_to_embs = {}
        for tid, emb in zip(crop_tids, crop_embs):
            tid_to_embs.setdefault(tid, []).append(emb)

        for tid, emb_list in sorted(tid_to_embs.items()):
            mean_emb = np.mean(emb_list, axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
            t_start, t_end = track_meta[tid]
            all_cam_ids.append(cam)
            all_track_ids.append(tid)
            all_t_starts.append(t_start)
            all_t_ends.append(t_end)
            all_embs.append(mean_emb)

    np.savez(
        OUT_NPZ,
        cam_ids=np.array(all_cam_ids),
        track_ids=np.array(all_track_ids),
        t_starts=np.array(all_t_starts),
        t_ends=np.array(all_t_ends),
        embeddings=np.vstack(all_embs),
    )
    print(f"\nSaved {len(all_embs)} v2 Re-ID tracklet embeddings -> {OUT_NPZ}")


if __name__ == "__main__":
    main()