# Bifrost-RL: Bridging Alpha–Beta Search and Neural MCTS for Tablut

**JC4004 Computational Intelligence (2026–27) — University of Aberdeen, Group 01 (`Team01`)**  
**Authors:** Chenghua Zhu · Siyan Wu · Yixiang Chen · Anzhe Liu · Haolin Wu

Bifrost-RL is a from-scratch dual-engine AI system for asymmetric 9×9 Tablut. Offline, a compact path-aware CPU **PVS-NNUE** engine bootstraps a `10×128` global-pooling **MCTS-ResNet** via teacher distillation, followed by pure-GPU 1,024-simulation self-play. Online, `Team01.py` adapts to available hardware via untimed throughput routing: GPU MCTS-ResNet handles spatial planning, while the frozen Stage 1 PVS-NNUE supplies a pre-search 3-ply Mate Guard, a post-search 4-ply tri-state Blunder Guard, and full CPU fallback under the official 60.0s cumulative game clock.

---

## Repository Layout

```text
Bifrost-RL/
├── JC4004 Coursework Assignment_2026(1).pdf   # Official coursework specification
├── Tablut.py                                  # Official 9×9 Tablut game framework
├── Team00.py                                  # Official manual example player
├── requirements.txt                           # Official Python 3.12 environment specification
├── Report01.pdf                               # 4-page technical report
├── Team01.py                                  # Standalone adaptive dual-engine player (147 KB)
├── Team01_MCTS_ResNet_weights.npz             # Stage 3 Round 10 ResNet weights (6.10 MB, 3.16M params)
├── Team01_PVS_NNUE_weights.npz                # Stage 1 Gen 13 NNUE weights (124 KB, 21,922 params)
└── train/                                     # Reproducible from-scratch training pipeline
    ├── README.md                              # Complete runbook & dataset schema
    ├── *.py                                   # All 14 training, distillation, MCTS & export modules
    └── outputs/
        ├── stage1/                            # Stage 1 checkpoints, replay pools & results JSON
        ├── stage2/                            # Stage 2a distillation datasets (66.3 MB), pretrained weights & JSON
        ├── stage3/                            # Stage 3 checkpoints, replay pools & results JSON
        └── stage4/                            # Export parity & isolated verification audit JSON
```

> **Complete Reproducible Archive**: The entire `train/` directory—including all 14 Python modules, Stage 1–3 checkpoints and replay pools, both Stage 2a distillation datasets (`stage2_policy_dataset.npz` and `stage2_policy_dataset_games_lossless.npz`), and all JSON evaluation/audit records—is tracked directly in this repository.

---

## Key Results (Local Official-Rules 60.0s Evaluation)

| Stage / Milestone | Compute | W–D–L | League Pts (`2W+D`) | Exact 60.0s Elo | Head-to-Head vs Prior Stages |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 0: Pure Search | CPU | 1–1–28 | 3 / 60 | `0.0` | Handcrafted baseline (`nn_scale = 0.0`) |
| Stage 1: PVS-NNUE (Gen 13) | CPU | 9–9–12 | 27 / 60 | `+395.5` | `90.0%` vs Stage 0 |
| Stage 2: Distilled MCTS-ResNet | GPU + Guards | 17–9–4 | 43 / 60 | `+589.9` | `95.0%` vs Stage 0; `75.0%` vs Stage 1 |
| **Stage 3: MCTS-ResNet (Round 10)** | **GPU + Guards** | **20–7–3** | **47 / 60** | **`+639.8`** | **`100%`, `80%`, `55%` vs Stages 0–2** |

- **Zero faults & zero clock overruns** across all 60 games (6 pairs × 10: 2 standard starts + 8 role-swapped 2-ply openings).
- **Consumer-hardware compute budget**: `24.50h` total recorded pipeline time (`14.16h` CPU-first Stages 1–2a + `10.34h` on one consumer RTX 4090 for Stages 2b–3), with `124 KB` CPU weights providing full non-GPU fallback.

---

## Quick Start

### 1. Environment Setup (Official Python 3.12)
Requires only `numpy`, `numba`, and `torch` (see [train/README.md](train/README.md) for the exact CUDA 12.1 `requirements.txt` installation steps).

### 2. Run `Team01.py` with Official `Tablut.py`
`Team01.py` sits directly alongside `Tablut.py` and locates both `.npz` weight files automatically relative to `__file__`:

```python
from Tablut import Tablut
from Team01 import Player

bot = Player()  # untimed startup: JIT, schema check, throughput routing
game = Tablut()
move = bot.play_attacker(game.board)
print("Opening move:", move)
```

### 3. Replay the Stage 2a Lossless Distillation Dataset
All 16,000 Depth-8 teacher games (`801,117` moves) are stored losslessly in CSR format (`train/outputs/stage2/stage2_policy_dataset_games_lossless.npz`) and can be replayed directly against official `Tablut.py`:

```bash
PYTHONPATH=.:train python3 - <<'PY'
import numpy as np
from Tablut import Tablut

z = np.load("train/outputs/stage2/stage2_policy_dataset_games_lossless.npz", allow_pickle=False)
print("Archived games:", len(z["game_outcome"]), "| Total moves:", len(z["played_moves"]))
PY
```

### 4. End-to-End Training Reproduction
See [train/README.md](train/README.md) for the complete step-by-step runbook covering Stages 1–3, export parity verification, and isolated deployment checks.
