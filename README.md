# EVI-VLA-carla

Core simulation, evidence contract, action-gating, and evaluation backbone for **EVI-VLA** (*Evidence-Grounded Uncertainty-Aware Multi-Agent Vision-Language-Action Framework for Cross-Camera Urban Incident Verification and Safe Response*).

## Target Environment
- **Simulator:** CARLA 1.0 (Unreal Engine 5.8) using `_Opt` maps (e.g., `Town10HD_Opt`, `Town03_Opt`) and `ScenarioRunner` (`ue58-dev` branch)
- **Hardware:** NVIDIA RTX 5070 GPU
- **Runtime:** Python 3.10+ (verified on `env1`), PyTorch + CUDA

## Repository Layout
```text
EVI-VLA-carla/
├── README.md
├── requirements.txt
├── configs/
│   ├── carla_rig.yaml
│   ├── degradation.yaml
│   └── action_policy.yaml
├── carla_sim/
│   ├── __init__.py
│   ├── cctv_rig.py
│   ├── scenario_generator.py
│   ├── degradations.py
│   └── bbox_utils.py
├── evidence/
│   ├── __init__.py
│   └── schema.py
├── action_policy/
│   ├── __init__.py
│   └── action_gate.py
├── evaluation/
│   ├── __init__.py
│   └── metrics.py
├── tests/
│   ├── test_schema_and_metrics.py
│   └── test_action_gate.py
├── experiments/
├── logs/
└── results/
```

## Task 1 Contracts
- **`evidence/schema.py`**: Strict Pydantic v2 data contracts (`DetectedObject`, `QualityMetrics`, `EvidenceRecord`, `FusedBelief`, `ActionDecision`) plus JSON/batch serialization & validation helpers.
- **`evaluation/metrics.py`**: Classification metrics (`accuracy`, `precision`, `recall`, `macro_f1`, `fpr`, `fnr`), calibration (`compute_ece`, `compute_brier_score`, `plot_reliability_diagram`), and selective prediction / safety (`compute_coverage`, `compute_selective_risk`, `compute_unsafe_action_rate`, `compute_risk_coverage_curve`). Note: `unsafe_action_rate` is always spelled out explicitly in all keys and logs.

## Running Tests
```powershell
.\env1\Scripts\pytest.exe EVI-VLA-carla\tests -v
```
