# Group 01: reproducible Tablut training and submission

## 1. Overview and submission directory architecture

**In one minute (plain-language overview).** This directory contains the complete, start-from-scratch four-stage recipe for building and verifying our 9×9 Tablut AI (`Team01.py`). Tablut is an asymmetric Viking board game where 16 attackers try to capture a central king while 8 defenders try to escort the king to any board edge. Training a large graphics-card (GPU) neural network from random moves alone is slow and unstable, so we train a **fast, lightweight CPU engine first** (Stage 1), let it generate 16,000 deep teacher games to warm-start a **larger GPU neural network** (Stage 2), let the GPU network surpass its teacher through unconstrained self-play (Stage 3), and package both engines into one standalone Python player with two adjacent weight files (Stage 4). At match time, `Team01.py` measures the grading machine's actual speed: fast GPUs run the neural tree-search engine with short CPU tactical safety checks, while weak GPUs or CPU-only machines automatically switch to the full CPU engine.

### Quick navigation

| Task | Jump to |
|---|---|
| Understand the system | [Design rationale](#2-why-we-built-it-this-way) · [Technical stage descriptions](#3-what-each-stage-does-and-how) |
| Prepare the machine | [Environment](#4-exact-official-python-312-environment-jc4004_eval) |
| Run the pipeline | [Step-by-Step Runbook](#step-by-step-runbook) · [Stage contracts](#stage-contracts) |
| Test and submit | [Local matches and packaging](#local-matches-and-packaging) · [Troubleshooting](#6-troubleshooting-and-common-pitfalls) |

### Four-stage pipeline at a glance

Stage 2 has two operational steps. Each arrow below carries the selected checkpoint, rather than simply the newest checkpoint.

```mermaid
flowchart TB
    S1["Stage 1: CPU self-play and selection; owner: outputs/stage1/ (CPU weights and pools)"]
    S2A["Stage 2a: CPU teacher distillation; owner: outputs/stage2/ (flat dataset and CSR archive)"]
    S2B["Stage 2b: GPU supervised pretraining; owner: outputs/stage2/ (pretrained ResNet)"]
    S3["Stage 3: GPU self-play and selection; owner: outputs/stage3/ (ResNet weights and pools)"]
    S4["Stage 4: export and five verification gates; evidence: outputs/stage4/stage4_audit.json"]
    E["Adjacent deployment files: Team01.py, Team01_MCTS_ResNet_weights.npz, Team01_PVS_NNUE_weights.npz"]
    R{"Untimed startup: GPU available and both throughput thresholds met?"}
    G["GPU: ResNet-MCTS"]
    C["CPU: PVS-NNUE"]
    S1 -->|"selected CPU checkpoint"| S2A
    S2A --> S2B
    S2B -->|"exact round 0"| S3
    S1 -->|"CPU checkpoint read in place"| S3
    S3 -->|"selected ResNet checkpoint"| S4
    S1 -->|"selected CPU checkpoint"| S4
    S4 --> E --> R
    R -->|"Yes"| G
    R -->|"No / CPU only"| C
    G -->|"Two consecutive qualifying slow moves"| C
```

The tree below describes the completed delivery. Checkpoints, datasets, the player, the report, and the zip are generated or prepared separately; their listing is not a claim that training has already run. `gen{gen:02d}` and `r{rnd:02d}` denote two-digit generation and round numbers, respectively (for example, `gen01` and `r01`).

```text
Bifrost-RL/
├── Team01.py                               exported player
├── Team01_MCTS_ResNet_weights.npz          exact Stage 3 ResNet checkpoint
├── Team01_PVS_NNUE_weights.npz             exact Stage 1 CPU evaluator checkpoint
├── Report01.pdf                            final coursework report (upload as Team01.pdf if a portal requires that stem)
├── train.zip                               packaged training directory
└── train/
    ├── README.md
    ├── stage1_train_pvs.py           CPU self-play, evaluator training, selection
    ├── stage2_distill.py             teacher dataset and complete game archive
    ├── stage2_train_resnet.py        supervised neural-network pretraining
    ├── stage3_train_mcts.py          neural-network self-play and selection
    ├── stage4_export.py              deployment assembly and five verification gates
    ├── pvs_engine.py                 CPU rules, search, incremental evaluator
    ├── openings.py                   balanced legal opening generation
    ├── encoding.py                   board/action encoding and symmetry transforms
    ├── resnet.py                     residual network and weight input/output
    ├── mcts_core.py                  batched tree-search kernels
    ├── mcts_selfplay.py              concurrent self-play games
    ├── mcts_trainer.py               training and inference helpers
    ├── throughput.py                 measured hardware routing
    ├── eval_harness.py               legality, clock and match verification
    └── outputs/
        ├── stage1/
        │   ├── stage1.log
        │   ├── stage1_results.json
        │   ├── stage1_PVS_NNUE_weights_gen0_handcrafted.npz
        │   ├── stage1_PVS_NNUE_weights_gen{gen:02d}.npz
        │   └── stage1_PVS_NNUE_pool_gen{gen:02d}.npz
        ├── stage2/
        │   ├── stage2_distill.log
        │   ├── stage2_resnet.log
        │   ├── stage2_policy_dataset.npz
        │   ├── stage2_policy_dataset_games_lossless.npz
        │   ├── stage2_distill_meta.json
        │   ├── stage2_MCTS_ResNet_weights_pretrained.npz
        │   └── stage2_MCTS_ResNet_results.json
        ├── stage3/
        │   ├── stage3.log
        │   ├── stage3_results.json
        │   ├── stage3_MCTS_ResNet_weights_r{rnd:02d}.npz
        │   └── stage3_MCTS_ResNet_pool_r{rnd:02d}.npz
        └── stage4/
            ├── stage4.log
            └── stage4_audit.json
```

There are exactly 14 Python modules in `train/`. The primary report filename follows the official PDF specification (`Report01.pdf`); use the same PDF under `Team01.pdf` only if a specific submission portal requests that stem.

## 2. Why we built it this way

### 2.1. Problem structure and two-stage curriculum

**Three-axis structural positioning of 9×9 Tablut (between Chess and Go).** Choosing between Alpha-Beta search and neural MCTS depends on three structural properties:
1. **Branching factor and pruning efficiency:** Chess averages ~35 legal moves (where Alpha-Beta + Efficiently Updatable Neural Network (NNUE) compresses effective branching to ~2), whereas Go averages ~250 non-forcing moves (requiring Policy-guided MCTS). 9×9 Tablut sits squarely in between at **60–120 (up to ~130) rook-like sliding moves per ply** (one ply = one player's single move)—2–3× wider than Chess, making Policy priors essential to focus search.
2. **Local additivity versus 2D spatial topology:** Unlike Chess's largely additive material structure, Tablut's open king escape corridors and multi-layer encirclement nets are global 2D spatial topologies that saturate 1D additive NNUE evaluators and benefit directly from a 2D ResNet with KataGo global pooling.
3. **Tactical sharpness:** Under the official 1732 Linnaeus / JC4004 any-edge-escape ruleset (32 edge escape squares, 16 attackers vs 8 defenders + king, two-side external king capture, and second-occurrence repetition draw—distinct from modern corner-escape Ashton/Copenhagen Tafl variants whose external weights are rule-incompatible), positions contain steep 1–4 ply tactical cliffs where Minimax extremal backups complement MCTS statistical mean backups.

**Why a CPU teacher first, then unconstrained GPU RL:**
- **Fast CPU cold-start vs slow tabula-rasa GPU MCTS:** Alpha-Beta's tactical strength is built into tree search itself—even at `Gen 0` (`nn_scale = 0.0`, sharing the exact Principal Variation Search (PVS) engine as a zero-neural baseline), Depth-8 PVS immediately spots multi-ply captures and escapes and fits its ~22k scalar weights in seconds. By contrast, a randomly initialized 3.16M-parameter ResNet outputs uniform `~1/80–1/120` priors across 2,592 actions, so 512–1,024 MCTS simulations barely expand 1.5–2 plies and risk early collapse under asymmetric rules and first-repetition draws.
- **Why Stage 2 distillation can already surpass its teacher:** Even *before* Stage 3 RL starts, a purely distilled Stage 2 student can beat its Stage 1 CPU teacher through three complementary effects: (1) **search amortization** (training on the teacher's *post-search* Depth-8 moves, search scores, and final outcomes rather than copying the static NNUE leaf evaluator); (2) **2D spatial inductive bias** (`10×128` ResNet + KataGo global pooling modeling sliding lanes and encirclement directly); and (3) **batched MCTS search on top of amortized priors and Win/Draw/Loss (WDL) estimates** (paired with 3/4-ply CPU guards). Stage 2b is intentionally treated as a warm-start springboard (capped at 16,000 games rather than over-cloning every PVS idiosyncrasy and over-sharpening policy entropy before Stage 3 RL), and strength gains are always verified empirically via equal-clock matches rather than assumed from validation loss.
- **Unconstrained Stage 3 RL and consumer-hardware feasibility:** Stage 3 drops all teacher Kullback–Leibler (KL) divergence penalties and parameter anchors so the ResNet improves freely from its own 1,024-sim searches and outcomes. The complete pipeline from scratch finishes in **~24.5 hours** on one consumer workstation (~11.09 h Stage 1 summed across all generations and the final round-robin, ~3.07 h Stage 2a, and ~10.34 h Stages 2b + 3 on one RTX 4090), with Stage 4 isolated five-gate verification adding ~17 minutes (`1,030.7 s` in `stage4_audit.json`). (After a resumed run, a stage JSON's top-level `elapsed_sec` reflects only that invocation—for example `2,238.3 s` for Stage 1's resumed final round-robin—so cumulative wall time sums per-generation/per-round records.) Warm-started 9×9 Tablut reaches diminishing returns in tens of thousands of games rather than millions because of the strong Depth-8 warm start, 81-square / ~40–50 ply horizon with 8× D4 symmetry, first-repetition draws, and omitting dense KataGo-style ownership/opponent-policy auxiliary heads and power-law `W ∝ N^0.75` replay windows.
- **Start from scratch and preserve all evidence:** No historical model weights are bundled. Generation 0 initializes from explicit handcrafted evaluation constants (`nn_scale = 0.0`); Stage 1 learns neural parameters from newly generated games; Stage 2 trains a freshly initialized ResNet on the selected Stage 1 teacher's data; Stage 3 Round 0 is that exact pretrained Stage 2 checkpoint. Every later stage requires explicit input weight paths and raises a clear error if omitted. Every generation/round pool and checkpoint stays on disk even though training reads only the latest three pools; results store paths relative to their stage directory so moving the entire folder preserves resume and SHA-256 verification.

### 2.2. Official rules, history boundaries, and probability calibration

- **Exact official rules (`Tablut.py`):** `Tablut.py` is the single authority for legal moves and outcomes. The king escapes on any edge square; second occurrence of `(board, side_to_move)` is an immediate draw; no legal move is a draw; reducing attackers below two wins for the defender. Capturing the king on the central castle `(4, 4)` requires four attacking neighbors; adjacent to the castle requires the other three sides with the empty castle (`X`) acting as the fourth; away from that region, two opposite attackers capture the king. Any piece (including the king) may pass through the empty castle, but no piece—not even the king after leaving—may land on it. The empty castle is hostile to both sides for ordinary sandwich captures; furthermore, when the king occupies the castle and is surrounded by three attackers, an attacker moving opposite the castle captures a defender sandwiched against the king in the castle (`Tablut.py:84–92`).
- **Search-vs-network history boundary:** Neither the CPU NNUE evaluator (`pvs_engine.py`) nor the 10-plane ResNet (`encoding.py`) receives move-history planes; repetition-draw enforcement lives strictly in the search engines (`O64_HIST`/`O64_PATH` in PVS and `hist_u64`/`path_u64` in MCTS). Because Tablut draws on the *second* occurrence, any live non-terminal board is guaranteed never to have appeared before, whereas repetitions often span 10–30+ plies beyond short history stacks; omitting history planes avoids inflating input bandwidth (`10 → 40+` planes) and trajectory overfitting, with the known trade-off that identical Markovian boards appearing in both decisive and repetition trajectories experience value-target compression toward `0`. In PVS, a transposition table (TT) cannot cache path-dependent draws by board hash alone, so the search tracks path history and repetition-tainted subtrees to block cross-path contamination.
- **Meaningful probabilities (`sw = 1.0`, zero-sum draw `0.0`, outcome `2`):** Every training sample carries uniform weight `sw = 1.0` across wins, draws, losses, and unfinished games, and draws have exact zero value in the zero-sum scale (`+1` attacker win, `0` draw, `-1` defender win). High-level JC4004 Tablut is structurally attacker-favored with high draw rates (~37–41% attacker win, ~48–50% draw, ~11–13% defender win in Stage 3 self-play). Under ~`2.1:1` attacker/defender win ratios, inverse-frequency `1:1` outcome reweighting would shift Bayes-optimal logits by `+ln(w_D/w_A) ≈ +0.75`, turning true 50/50 positions into ~68% defender and distorting the win/loss-vs-`0.0`-draw boundary (while side-to-move turns are already `1:1`). Zero-sum side-to-move backups (`+1/0/-1`) prevent defender "surrender" by rewarding holding a draw (`0`) over losing (`-1`), so stronger defense appears as higher draw share and fewer losses when judged same-role vs same-role. Games stopped at the 160-ply training cap are marked outcome `2` (distinct from official draw `0`) and retain pure search bootstrap (`lam = 0.0`) instead of an invented draw label.
- **D4 symmetry grouping and trajectory caveat:** The 9×9 board has 8 dihedral symmetries (4 rotations × mirror). Stage 1 and Stage 2b split training and validation by entire D4 symmetry classes (pinning the standard initial board's class to training; Stage 3 trains on replay pools without a validation split) so rotated/mirrored copies of training boards cannot leak into validation. As an honest caveat, correlated positions from the same game trajectory can still fall on opposite sides of a D4 split, so validation metrics measure single-step target fitting rather than unseen-game generalization (and `sw = 1.0` removes outcome-odds distortion while balanced openings and deduplication remain an intentional training curriculum).
- **Separate flat training table and lossless CSR archive:** Flat position tables filter unreliable searches and deduplicate identical `(board, turn)` pairs (retaining the first-occurrence teacher label for Markovian network supervision), which is convenient for training but irreversibly discards move order, opening prefixes, and filtered rows. Stage 2a therefore always writes a companion compressed sparse row (CSR) archive storing every played move of every game so full trajectories remain replayable and publishable independently.

### 2.3. Architecture, tactical guards, and evaluation protocol

- **Why `10×128` ResNet with KataGo global pooling (not `15×192`, local-only CNN, or Transformer):** 3×3 convolutions compactly capture Tablut's orthogonal sliding geometry and stay fast at `batch = 32` / `G = 256` under FP16 + CUDA Graphs; global mean/max pooling at blocks 3 and 7 supplies board-wide king-escape and encirclement visibility without Transformer $81\times 81$ self-attention overhead (especially since `requirements.txt` ships native PyTorch without `onnxruntime`). Because CPU leaf collection and GPU inference alternate serially (`sims/s = B / (T_cpu + T_gpu)`), a wider `15×192` (~10.2M) network slowed batches by ~18% and showed mild value-head calibration overfitting (`val_bce` `0.43961` vs `0.43614`) at coursework dataset scale, losing to `10×128` on both strong and throttled GPUs.
- **Why 3/4-ply proven-mate-only CPU guards powered by frozen Stage 1 NNUE (no reverse distillation, no 3rd model):**
  - *Depth & split:* With 80–130 legal moves per position, 5–6-ply root checks would starve GPU MCTS, and putting 3-ply checks inside interior MCTS leaves would inflate CPU cost ~100× (so interior leaves run only a ~50 ns 1-ply immediate-win check that automatically yields 2-ply blunder avoidance). Splitting pre-MCTS 3-ply Mate Guard (skipping MCTS completely on a hit for a net clock savings) from post-MCTS 4-ply Blunder Guard (`1 + 3 = 4` ply only after MCTS's top move) avoids scanning ~100 root moves up front.
  - *Single frozen CPU model & strict boundary:* Reusing Stage 1's trained `PVS-NNUE` accelerates alpha-beta move ordering and cutoffs inside the 2–5 ms budget (reducing `-1` timeouts) while giving one model three clean roles (offline teacher, online sentinel, and full-depth CPU fallback, plus a heterogeneous Alpha-Beta stress-test benchmark). In healthy GPU mode, CPU intervention is strictly **proven-mate-only** (never blending heuristic NNUE scores inside MCTS). Stage 1 NNUE stays frozen—and reverse distillation is omitted—due to the 21,922-parameter capacity ceiling and PVS-leaf vs MCTS-root value domain shift (which would miscalibrate cp pruning margins for CPU fallback); routing weak GPUs directly to Stage 1 PVS-NNUE avoids maintaining a third model.
- **Why `contempt_v = 0.0` in GPU MCTS while CPU PVS keeps a `contempt` TT context tag:** Online GPU MCTS fixes `contempt_v = 0.0` (outperforming dynamic contempt by `+26.1 Elo` in a 40-game same-weights check). In CPU PVS (`pvs_engine.py`), official second-occurrence repetitions always return exact `DRAW_SCORE = 0` (even during Mate/Blunder Guard probes); the per-move `contempt` integer (`-90 / -30 / +75` from `ref_sc`) serves strictly as part of the TT path/context signature rather than injecting a non-zero repetition penalty.
- **Why validation loss is decoupled from champion selection (self-anchor arenas + 60.0-s 5-finalist finals):**
  - *No rollback gating (`cur = cand`):* Training advances unconditionally from each candidate while champion selection stays strictly separate, preventing **gating lock** (where a lucky `+1σ` 100-game spike freezes the parent and stalls self-play progression).
  - *Why actual games & self-anchor:* Validation cross-entropy checks fitting quality (on a shifting 3-pool window in Stage 1), whereas playing strength depends on value calibration across depths and search move ordering (for example, sharper NNUE leaf scores improve alpha-beta cutoffs and completed Depth-8 rates under the 280k cap). Self-anchor arenas operate near 50% score—maximizing binomial Elo resolution—whereas fixed weaker CPU baselines saturate at 80%–92% and reward "teacher-exploiter" specialists.
  - *Bias–variance & cycle suppression:* Comparing `100g × 120ms` against `40g × 20s`, checkpoints with identical architecture/speed/allocator exhibit small short-vs-long ranking bias while sampling variance dominates (`100g` cuts binomial SE by `1.58×`). Requiring `>= 55%` (`+35 Elo`) to promote, `[52.5%, 55%)` to protect, and `fails = 4` suppresses both false-promotion resets and non-transitive "rock-paper-scissors" cycles. Selecting the final champion plus its **top four post-champion challengers** guarantees apples-to-apples ranking against the same opponent, and the uncapped official `60.0s` 5-finalist round-robin (120 games vs 252 for 7 finalists; `1/0.5/0` is rank-equivalent to `2/1/0` league points) adjudicates exports under deployment clocks.
- **Why opening mixes differ across Stage 1, Stage 3, and evaluation:** Under deterministic tournament move choice, the standard initial position yields only two trajectories and frequently locks into repeated draws; side-swapped paired two-ply openings (`paired_2ply`, uniform legal 2-ply; excluding rare 600-ply truncated games (`Tr`) can slightly vary pair counts) separate strength cleanly, and Gate 5 mixes 2 standard starts with 8 paired 2-ply games. During training, deterministic Stage 1 PVS needs `3,200` distinct D4-unique balanced multi-ply openings (`UHO`, built in `openings.py`) to avoid identical-game collapse, whereas stochastic Stage 3 MCTS (Dirichlet + temperature) branches naturally from 50% initial board (`INIT`) + 50% uniform legal 2-ply—avoiding deep 4-ply random noise, keeping the king shielded by 8 defenders, covering ~97.6% of the 550 D4-unique 2-ply states, hardening plies 1–2 against off-book opponents, and preventing forgetting as the 3-round sliding window advances.
- **Why Stage 1 uses `Gen 4 / min_stop 10` whereas Stage 3 uses `Round 0 / min_stop 12`:** Stage 1 cold-starts from zero-neural `Gen 0`, so `Gen 1–3` populate the 3-generation replay window and anneal high initial LRs before setting `Gen 4` as inaugural champion. Stage 3 warm-starts from strong Stage 2b weights (`R0`), so challenging `R0` from `R1` immediately measures RL gains over distillation while `min_stop = 12` protects the 3.16M network's LR decay schedule (`2.5e-4 → 1.2e-5`). Because `fail_streak` accumulates since the last promotion (not reset by `PROTECTED`), failures accrued before `min_stop` can trigger stopping at `min_stop` unless a `>= 55%` promotion resets the counter.

### 2.4. Hardware-adaptive deployment, weight format, and threading

- **Hardware-adaptive dual engine:** Running the 3.16M ResNet on single-threaded CPU drops throughput to ~150 sims/s (~150× slower than GPU), whereas the 21,922-parameter incremental NNUE updates only affected piece-square features per move and drives deep CPU search at hundreds of thousands of nodes/s. Measuring actual CPU and GPU throughput during untimed startup routes strong GPUs to ResNet-MCTS and weak GPUs or CPU-only hosts to PVS-NNUE without assuming grading hardware resembles the training workstation.
- **Weight format and companion layout:** All deployment weights are plain NumPy `.npz` archives loaded with `allow_pickle=False`, avoiding PyTorch `.pt`/`.pth` `pickle`/`weights_only` cross-version hazards, keeping pure-CPU fallback independent of `torch.load`, and requiring no external serializer (`safetensors` is absent from `requirements.txt`). Placing two un-nested companion `.npz` archives beside `Team01.py` avoids ~8 MB Base64 source bloat and preserves direct 1:1 parity with Stage 1 / Stage 3 checkpoints; lookup resolves relative to `__file__` (not the current working directory), so renaming all three files with the same stem preserves lookup.
- **Concurrency model (`--n-workers` vs `NUMBA_NUM_THREADS` vs `torch.set_num_threads(1)`):** Stages 1 and 2a spawn independent Python `ProcessPoolExecutor` subprocesses *after* `argparse` (each with `OMP_NUM_THREADS=1`, immune to OpenMP `prange` barrier contention). Stage 3 runs one process whose Numba `prange` thread pool locks at `import numba` time (*before* `argparse`), where uncapped 32-thread OpenMP barriers without TBB suffer ~500× spin contention on shared hosts; defaulting via `os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, max(1, cpu_count // 2))))` respects container core limits (preventing Numba `ValueError` on 2–6-core hosts), tracks physical cores from logical `cpu_count`, and saturates GPU batching at `G=256`. Deployed `Team01.py` uses neither `prange` nor multiprocessing, and `torch.set_num_threads(1)` prevents PyTorch CPU helper threads from competing with search and timing.

### 2.5. Alternative designs considered and engineering root causes

| Design choice | Alternative considered / rejected | Selection basis (under its evaluated test conditions) |
|---|---|---|
| Batched in-tree GPU MCTS (`batch=32`) with CPU guards & fallback | CPU PVS primary search with GPU only at root (or `batch=1` leaf-by-leaf GPU calls inside PVS) | Alpha-Beta cutoffs are sequential, so `batch=1` GPU calls incur ~50–600 µs launch/PCIe latency (~500–1,500× slower than ~225 ns L1-resident NNUE), while root-only GPU assistance leaves interior nodes on CPU NNUE. Batched in-tree MCTS feeds 32 interior leaves per GPU call throughout the tree (favored in development comparisons under evaluated clocks, without claiming root assistance can never help PVS in other regimes). |
| Uniform legal 2-ply openings in Stage 3 (50% standard / 50% 2-ply) | Policy-network opening generation from the distilled model | Unlike KataGo's random-init start on 19×19 Go, our Depth-8-distilled Stage 2 ResNet has sharply peaked priors that collapsed non-`INIT` opening diversity (Top-5 concentration 14.65% vs 3.03%); uniform legal 2-ply covers ~97.6% of the 550 D4-unique 2-ply starts without deep random noise. |
| `10×128` ResNet + KataGo global pooling (blocks 3 & 7) | Wider `15×192` (~10.2M), local-only CNNs, or board Transformers | Jointly optimized for playing strength and serial `B/(T_cpu+T_gpu)` throughput; `15×192` slowed batches by ~18% and overfit `val_bce` calibration, while `10×128` won on both strong and throttled GPUs under native PyTorch FP16 + CUDA Graphs. |
| Direct virtual-loss batching (`batch=32`) | Extra within-batch leaf deduplication | Measured leaf-collision rate at `batch=32` was only `0.51%` (`2,542/2,555` unique leaves); bookkeeping and sync overhead outweighed collision savings. |
| Piece-Square (`PSQ-243→64`) + 2 king-zone buckets (`IS_CASTLE_ZONE`) + selective PVS pruning + probability-space Binary Cross-Entropy (BCE) | Stockfish `HalfK`, hidden width `H1=32/96/128`, side-to-move dual heads, `4-Bucket`, Quiescence Delta (`QDelta`) / Static Exchange Evaluation (`SEE`) / `ProbCut` / Continuation History (`ContHist`) / `TT-Eval`, `tanh`-MSE | Tablut's rook-like king moves force constant `HalfK` refreshes and sparse overfitting at ~10⁵ positions; `H1=64` (4 cache lines / 8 AVX2 `ymm` regs) peaks speed/accuracy; `IS_CASTLE_ZONE` (~61.5%/38.5%) matches the exact capture-rule boundary without odd-even ply oscillation; `QDelta`/`SEE`/`ProbCut` misfit custodial captures and single-capture escape swings; BCE removes `tanh`-MSE saturation vanishing gradients; retained PVS components passed fixed-clock ablations. |
| Live search from ply 0 & single-threaded online CPU PVS | Offline depth-searched opening books; multi-threaded Lazy-SMP online CPU PVS | Skipping plies 0–3 via an offline book left TT and move-ordering history cold at ply 4 and hurt 60.0-s play; single-threaded CPU PVS (~35 MB RAM) avoids unknown grading-host core contention, TT race thrashing, and `objmode` concurrency hazards. |
| Stage 2a keep-first flat dedup (with lossless CSR) vs Stage 3 un-deduplicated 3-pool concat | Soft-target transposition reaggregation in Stage 2a; deduplicating Stage 3 pools; AlphaStar historical league | Stage 2a balanced 3/4-ply openings already yield `~94.1%` unique positions with deterministic Depth-8 labels (making soft reaggregation near-identical); Stage 3 stochastic self-play keeps duplicates so Monte Carlo outcome multiplicity converges to $\mathbb{E}[z \mid s]$; Tablut is strongly transitive so a 3-round sliding window avoids historical-league overhead. |
| Fresh MCTS tree per move (`node_top = 1`, `edge_top = 0`) | Cross-move MCTS subtree reuse | Rebuilding each move guarantees exact repetition-history paths (`hist_u64`/`path_u64`) without risking stale repetition-contaminated cached subtrees across move orders. |
| Fixed full simulation budget (`1,024` sims/move) + continuous 256-slot refill pool | KataGo Playout Cap Randomization (PCR); wave-based self-play batches | Fixed budgets keep synchronous `G=256` GPU batching and uniform targets simple while avoiding shallow-playout blunder noise on Tablut's sudden-death cliffs (not claimed to be empirically proven harmful); continuous 256-slot replacement eliminates wave-straggler GPU stalls (~6× speedup). |
| Unpruned top-16 raw root visit distribution as policy target | KataGo inverse Predictor-UCT (`PUCT`) Policy Target Pruning | Omitted as a schedule and implementation-risk trade-off (not claimed to be harmful in Tablut). Top-16 retains `97.3%–99.82%` of root visit mass; the `< 2%` per-action probability mask applies strictly to played-move selection (paired with the `0.15` temperature floor to prevent fringe-move blunders) and is separate from inverse-PUCT target pruning. |

| Failure mode / bug diagnosed in development | Concrete root cause and final code fix |
|---|---|
| Stale neural value backed up at stalemate leaves (`mcts_core.py:269–270`) | When first leaf expansion discovers zero legal moves (`nm == 0`) and marks `NODE_TERMINAL` (`node_term_val = 0.0`), backup must overwrite the network prediction `v` with `node_term_val` (`0.0`). |
| Expectation contraction in Stage 3 WDL targets (`mcts_trainer.py:87–98`) | Mapping `[-1, 1]` search values through `[p(1-d), d, (1-p)(1-d)]` shrank expected value to `W - L = q(1 - d)`; solving `W = (1 - d + q)/2`, `L = (1 - d - q)/2` with `d <= 1 - |q|` preserves `W - L = q` identically. |
| Target bias from truncated training games | Labeling 160-ply training truncations as official draws (`0`) distorted value targets; separating outcome `2` with `lam = 0.0` retains pure search bootstrap (with stalemate checked strictly before truncation on ply 160). |
| Repetition-score contamination & Graph-History Interaction (GHI) across move orders (`pvs_engine.py:1442–1450`, `1470–1488`, `1601–1612`) | Path-dependent repetition draws (including in-tree search-path ancestors) polluted unrelated branches when cached by board hash alone; bidirectional isolation mixes `_hash_hist_sig` into `tt_key` (preserving base-key move ordering) and checks ancestor path/`contempt` context on reads while `O8_REP_TAINT` skips storing *all* TT flags (`EXACT`/`LOWER`/`UPPER`) on tainted subtrees. Earlier training-instability ("collapse") hypotheses were refined by these concrete root-cause fixes together with removing draw penalties and scaling to `1,024` sims / `327,680` edges. |
| Stalemate missed in PVS `quiescence_packed` / before Reverse-Futility Pruning (RFP) & Null-Move Pruning (NMP) (`pvs_engine.py:1322, 1449`) | Checking `has_any_legal_move_packed` at the top of `pvs_search_packed` (before TT/RFP/NMP) and in `quiescence_packed` prevents zero-legal-move draws from returning large static NNUE scores. |
| Stale root MCTS tree on `nm == 1` & NNUE `acc[1]` desync in Blunder Guard (`Team01.py:3313–3315, 3240–3241`) | Unconditional root metadata reset (`node_n[0]`, `node_n_edges[0]`, `node_first_edge[0]`) before the `nm == 1` early exit prevents stale root state; recomputing/copying `acc[0] -> acc[1]` after the forced opponent reply in `nm_opp == 1` preserves exact NNUE accumulator parity. |
| Signed-`int8` LLVM de-vectorization & Numba Runtime (NRT) refcount overhead (`pvs_engine.py:63–120`, `1053–1104`) | Flattening 30+ arrays into 6 1D arrays eliminated recursive `NRT_incref` (`265 -> 0`) and cut `NRT_decref` by 99% (`1,030 -> 11`, ~2.29× speedup); branching `if IS_CASTLE_ZONE[king_sq] == 0:` with compile-time-constant offsets (`OW_FC1_W` vs `+3072`) restored AVX2 vectorization (`672.8 ns -> 231.1 ns`). |
| Stage 1 `Gen-0` Squared Clipped ReLU (SCReLU) zero-init dead-gradient trap & `<= 1.2s` GPU `0-sim` emergency degeneration | Inheriting only `tac_w` (fresh random neural init) whenever `parent_scale == 0.0` prevents permanent zero `clip(x,0,1)^2` gradients; pre-root checking `est_batch_s + 2 ms` instead of `stop_margin_s` (`>= 15 ms`) lets fast GPUs execute real MCTS batches inside the `15 ms` emergency hard cap (`rem <= 1.2s`). |
| Eager async vs synchronous CUDA Graph timing bias & silent `Tablut.play()` exception handling | Matching strict end-to-end timing (Host-to-Device `H2D` + forward + softmax + Device-to-Host `D2H` + sync) prevents false CUDA Graph rejection; `eval_harness.py` / Stage 4 wrap players externally (catching exceptions, checking external wall clocks, syncing per-engine Zobrist tables + full opening histories) and exact `INIT_ARR` equality prevents opening-move false new-game resets. |

### 2.6. Known limitations and future improvements

- **Standalone 3/4-ply guard ablation:** Controlled identical-weight matches (guards on vs off) are left for future work to isolate guard Elo contribution versus search-time cost.
- **Multi-ply history planes:** Adding short move-history input planes could reduce non-Markovian value compression in repetition-sensitive endgames at the cost of extra input bandwidth.
- **Larger / multi-seed 60.0-s evaluation suites:** Expanding paired and standard-start full-clock suites would tighten confidence intervals on small-margin gains between late RL checkpoints.
- **Incremental `_hash_hist_sig`:** Precomputing or incrementally updating the pre-root history signature instead of rescanning during PVS search offers a clean low-risk CPU speedup.

## 3. What each stage does and how

### Stage 1 — CPU self-play and evaluator training

> **In plain terms:** Starting from zero neural weights, train a fast, lightweight CPU game engine by having it play thousands of games against itself and select the strongest generation under official 60-second clocks.

Run `stage1_train_pvs.py`. The CPU engine (`pvs_engine.py`) compiles to native machine code via Numba around three low-level foundations:
- **9-bit bitboards & L1 ray LUTs:** Six 9-element `int32` bitboards (`ro, co, ra, ca, rd, cd`—rows and columns for occupied, attacker, and defender) pair with ~4.6 KB of L1-resident 512-entry ray lookup tables (`2^9` occupancy states per line) to turn move generation, target-driven QSearch captures, and tactical features into O(1) bit/table lookups.
- **Zero-NRT flat state packing:** All search buffers pack into six preallocated 1D NumPy arrays (`s_i8`, `s_i16`, `s_i32`, `s_u64`, `s_f32`, `w_f32`) indexed by scalar offsets, eliminating both temporary Python allocations and LLVM atomic `NRT_incref`/`NRT_decref` reference counting inside recursion.
- **Dual-viewpoint Zobrist & path-aware TT:** Because `Tablut.py` uses distinct Zobrist tables per side to move, `apply_move_packed` updates both 64-bit hashes `(h0, h1)` incrementally in O(1) (explicitly typed `np.uint64` across the Python–Numba boundary to avoid signed `int64` overflow). The transposition table indexes `tt_key = cur_hash ^ _hash_hist_sig(n_hist, s_u64)`, normalizes mate scores by `±ply` on store/load to preserve shortest-mate distance, and enforces bidirectional path/history isolation.

**Search mechanisms (`pvs_engine.py`).**
- **Core constants & iterative deepening / aspiration:** `INF = 1,000,000`, `WIN_SCORE = 500,000`, `MATE_BOUND = 499,000` (`WIN_SCORE - 1,000`), `DRAW_SCORE = 0`, `TT_SIZE = 2^21` (`2,097,152` entries), `MAX_PLY = 64`, `MAX_MOVES = 256`, and `MAX_HIST = 1,024`. Iterative deepening enables aspiration windows at `depth >= 4` for non-mate (`abs(asp_center) < MATE_BOUND - 500`) exact TT hits: starting at `asp_delta = 300` with `[a_lo, a_hi] = [asp_center - 300, asp_center + 300]`, fail-low (`best_score <= a_lo` and `a_lo > -INF`) sets `asp_delta *= 3` and widens only the lower bound (`a_lo = -INF if asp_delta >= 2700 else a_lo - asp_delta`), while fail-high (`best_score >= a_hi` and `a_hi < INF`) widens only the upper bound (`a_hi = INF if asp_delta >= 2700 else a_hi + asp_delta`), keeping the opposite bound intact. Internal iterative reduction decrements depth by 1 when no TT move exists at `depth >= 4`.
- **Quiescence, extensions & selective pruning:** Five-ply capture/escape quiescence stabilizes horizon positions, and threat extensions grant extra depth for urgent king threats from root budget `ext_left = 3`.
  - *Null-move pruning (NMP):* At non-PV, non-threat nodes with `abs(beta) < MATE_BOUND`, tests passing at `depth - 3` (requiring `depth >= 3`, `ply > 0`, `n_att >= 6`, `n_def >= 3`, `static_eval >= beta`), with verification search at `depth >= 5` to prevent deep 60.0-s zugzwang/encirclement inversions.
  - *Shallow pruning (`depth <= 2`):* Reverse-futility pruning uses margin `430 * depth` (`improving`) else `500 * depth`; depth-1 razoring verifies `static_eval + 500 <= alpha` with five-ply quiescence; futility pruning uses `450 * depth` (`improving`) else `340 * depth` (skipping `searched_idx >= 3`, non-king, `mv_sc < 22000`); late-move pruning (`not is_pv`, `not in_threat`, `searched_idx >= 8 + 6 * depth`, non-king, `mv_sc < 22000`) skips remaining quiet moves.
- **LMR & move ordering:** Late-move reductions use `LMR_TABLE[d, m] = clamp(int(0.60 + ln(d) * ln(m) / 2.25), 0, max(0, d - 2))` for `depth >= 3`, `searched_idx >= 3`, quiet (`n_caps == 0`), non-king, `mv_sc < 22000`, `not in_threat`. Two independent `-1` adjustments apply (`if is_pv and reduction > 0: reduction -= 1`, then `if mv_sc > 4500 and reduction > 0: reduction -= 1`, subtracting up to 2); otherwise on non-PV, `mv_sc < 60` (`depth >= 4`) adds `+1` and independently `not is_pv and not improving` (`depth >= 4`, `searched_idx >= 5`) adds `+1`, clamped to `[0, depth - 2]`, with zero-window full-depth re-search if `sc > alpha` and full-window PV re-search if `alpha < sc < beta`. Move ordering tries a legal TT move before full generation, then tactical moves, killers (2 slots/ply), countermoves, and history scores (capped at `19,000` so quiet scores never cross the `22,000` tactical/pruning boundary, aged by `>> 1` each move).
- **Repetition isolation & wall-clock polling:** TT reads validate repetition history and path context (including the `contempt` context tag) so path-dependent draws never pollute unrelated branches; official second-occurrence repetitions and no-legal-move positions always return exact `DRAW_SCORE = 0`. Both `pvs_search_packed` and `quiescence_packed` poll real wall-clock `time.perf_counter()` every `1,024` nodes via `numba.objmode` (~0.03% Nodes Per Second (NPS) overhead), and untimed `__init__` warms up JIT past `1,024` nodes so the first in-game poll never triggers a lazy compile stall.

**King-aware NNUE evaluator (`pvs_engine.py`).**
- **Packed layout & AVX2 execution:** The packed evaluator holds 21,938 float slots (21,922 learned parameters, `nn_scale`, and 15 alignment-padding slots) across two king-zone output buckets (king outside vs inside the castle region). Incremental updates add/subtract only moved or captured piece-square columns. Evaluation pre-activates `SCReLU(acc[ply]) = clip(x, 0, 1)^2` once into `s_f32[0:64]` directly contiguous with `tac[0:32]` at `s_f32[64:96]` (`x96`) and executes a branchless 4-way unrolled dot product under `@njit(fastmath=True)` with compile-time-constant bucket offsets (4-way loop unrolling is purely a SIMD optimization, not four parameter buckets). Generation 0 sets `nn_scale = 0.0` to run the handcrafted evaluator cleanly.
- **Inputs (243 PSQ + 32 tactical features):** The 243 binary piece-square inputs (3 piece classes × 81 squares) feed a 64-dim accumulator, whose SCReLU output joins 32 normalized tactical features (`OF32_TAC[0..31]`, counts scaled by `TAC_SCALE`, binary flags in `{0, 1}`):
  - `[0..3]` attacker/defender counts and low-attacker (`n_att == 2`, `== 3`) flags;
  - `[4..8]` open king escape lanes, 1-attacker/1-defender semi-open lanes, 2-ply escape and 2-ply fork counts;
  - `[9..12]` king distance to edge, king mobility, king-in-castle and king-adjacent-castle flags;
  - `[13..18]` king-adjacent attackers/defenders/hostile squares, verified 1-ply king capture flag, reachable capture sides, and attackers still needed for capture;
  - `[19..26]` king-ring attacker/defender counts, choke/outer/same-quadrant attacker control, king row/column attackers and defenders, and empty-castle flag;
  - `[27..31]` vulnerable defenders/attackers, center defenders, non-king piece count `(n_att + n_def) / 24.0`, and side-to-move indicator (`+1.0` attacker / `-1.0` defender).
- **Scoring & short-circuit:** Each bucket computes `96 -> 32 -> 1` with SCReLU hidden activation. Immediate side-to-move tactical wins (`not is_attacker and open_lanes >= 1`, or `is_attacker and verified_cap == 1`) short-circuit to `WIN_SCORE - ply - 1`. Otherwise, the attacker-perspective score is `dot(tactical_features, tactical_weights) + fork_term + 2200 * tanh(neural_output)` (with `fork_term = -2800.0` when attacker-to-move faces `open_lanes >= 2`, `+900.0` when defender-to-move faces `verified_cap == 1`, else `0.0`), truncated via `int(score)`, clamped to `[-(MATE_BOUND - 100), +(MATE_BOUND - 100)]`, and sign-flipped for defender-to-move.

**Balanced openings and deterministic self-play (`openings.py`, `stage1_train_pvs.py`).**
- **Opening schedule:** Starts with all **561** D4-unique prefixes of length 0–2 plies (`1` initial + `10` one-ply + `550` two-ply). Under deterministic Depth-8 search, pure 2-ply starts across 16,000 games yield only `26.3%` unique positions (~70% duplicate compute); extending with D4-unique balanced 3- and 4-ply openings raises unique yield to **`94.1%`**. The remaining quota splits 25% 3-ply / 75% 4-ply across the 10 first-move families, filtered by completed depth-2 searches (`50,000`-node cap, zero repetition score) within an inclusive window around the calibrated same-ply reference median: `±450 cp` for Gen 0 and `±300 cp` for Gen ≥ 1 (~`±14%` win-probability spread under `K = 520 cp`; `cp` is an internal centipawn-like score unit). An unfilled in-window quota raises an error rather than admitting out-of-window starts.
- **Search & filtering:** Training games run deterministic depth-8 iterative deepening with a `280,000`-node cap **per depth** (reset each iteration, `depth = 1` uncapped at `0`, checked every `1,024` nodes via `(nodes & 1023) == 0`; aborted depths are discarded) and no wall-clock deadline. Games truncate after 160 searched plies (excluding openings) with outcome `2` (distinct from draw `0`). A row enters the pool only if `completed_depth >= 2`, `abs(sc) < MATE_BOUND - 200`, and no immediate side-to-move tactical win exists, storing `ply_frac = min(1.0, (r_ply + 1) / (max(1, game_plies) + 2))`. Each generation trains on the latest three pools while preserving all pools and checkpoints on disk.

**Stage 1 replay pool archive contract (`stage1_PVS_NNUE_pool_gen{gen:02d}.npz`).**

| Array | dtype and shape | Meaning and validation |
|---|---|---|
| `boards` | `int8`, `(N, 81)` | Flattened board in `{0..4}`; `CASTLE` (`4`) permitted only at center square `40` |
| `tacs` | `float32`, `(N, 32)` | Finite normalized tactical features; side-to-move is derived as `tacs[:, 31] > 0.0` |
| `forks` | `float32`, `(N,)` | Finite `fork_term` (`-2800.0`, `+900.0`, or `0.0`) |
| `q_att` | `float32`, `(N,)` | Finite attacker-perspective search score (cp units) |
| `outcomes` | `int8`, `(N,)` | Final outcome in `{-1, 0, 1, 2}` |
| `ply_frac` | `float32`, `(N,)` | Finite progress fraction in `[0, 1]` |
| `gids` | `int32`, `(N,)` | Generation-scoped game ID `gen_num * 100000 + schedule_gid` |
| `stats_json` / `meta_json` | NumPy Unicode scalar | Generation statistics and provenance (`protocol`, `gen`, `src_weights_sha256`, `sampling_protocol`, `training_provenance`) |

**Learning (`stage1_train_pvs.py`).** Merge the latest three pools, keep the latest occurrence of each exact `(board, turn)` pair, and retain at most 420,000 positions. A permanent D4-equivalence hash assignment reserves approximately 12% for validation across generations, with the initial-board class pinned to training. Write `sigmoid(x)=1/(1+exp(-x))` and let `clip` bound its first argument. The search target is `p_q = sigmoid(clip(q_att / 520, -20, 20))`; the final target is `(1-lam)*p_q + lam*p_outcome`, where attacker-win/draw/defender-win probabilities are `1/0.5/0`. Use `lam=0.0` for unfinished outcome `2`, `0.25` for draw `0`, and `clip(0.50 + 0.35*ply_frac, 0.50, 0.85)` for decisive outcomes. Here `ply_frac` measures progress through the searched continuation.

The loss is uniform binary cross-entropy (BCE) on score/520, plus `1e-6 * mean((tac_w - handcrafted_anchor)^2)` and `0.02 * bucket_consistency`; consistency sums mean squared differences between the two buckets' corresponding hidden/output weights and biases. AdamW separates neural parameters (`weight_decay=7e-4`) from `tac_w` (`weight_decay=0`, initial LR `0.40` without a learned neural warm start, otherwise `0.25`). Training uses batch 2048, two shuffled passes per epoch, random D4 augmentation, dropout `0.05`, gradient-norm clip `2.0`, and cosine scheduling with floor `0.03 * lr_nn` for both groups. Select the lowest validation-BCE checkpoint.

| Generation | Neural LR / epochs |
|---|---|
| 1–4 | `1.5e-3/24`, `1e-3/22`, `6e-4/20`, `4e-4/20` |
| 5–8 | `3e-4/18`, `2.2e-4/18`, `1.8e-4/18`, `1.5e-4/18` |
| 9–12 | `1.2e-4/18`, `1e-4/18`, `9e-5/18`, `8e-5/18` |
| 13–16 | `7e-5/18`, `6e-5/18`, `5e-5/18`, `4e-5/18` |
| Later generation `g` | `max(3e-5, round(4e-5 * 0.92^(g-16), 7)) / 18` |

Before publishing, compare PyTorch and compiled Numba scores on up to 200 validation rows, excluding mate scores: at least one non-mate comparison must exist and the maximum difference must be `<= 1 cp`. This checks inference parity separately from model quality.

**Self-anchor arena and 5-finalist official finals (`stage1_train_pvs.py`).**
- **Candidate progression & 120-ms self-anchor arena:** Training advances from every candidate regardless of arena result. Generation 4 establishes the inaugural champion; each subsequent candidate plays 100 games at `120 ms/move` against the current champion. For `dec = W + D + L`, `pct = 100 * (W + 0.5 * D) / dec` (`0.0` if `dec == 0`) and `elo = -400 * log10(1 / clip(pct / 100, 0.01, 0.99) - 1)` (`0.0` if `dec == 0`). Scoring `>= 55%` promotes the candidate and resets `fail_streak`; `[52.5%, 55%)` is a **protect band** retaining the champion without incrementing failures; `< 52.5%` (or `dec == 0`) increments failures. Early stopping requires 4 accumulated failures since the last promotion at `gen >= 10` (hard cap `gen = 40`).
- **60.0-s 5-finalist round-robin:** Selects up to five distinct finalists: the final arena champion plus the top four post-champion challengers ranked directly by descending `(pct, elo, generation)` against that champion. Only if the generation ceiling stops before four post-champion challenges finish, remaining slots fill from distinct earlier records by descending anchored cumulative Elo (an auxiliary metric summing arena Elo deltas from 0 at the inaugural champion), then generation; Gen 0 remains the initial baseline. Five finalists play 10 pairings × 12 games (6 side-swapped `paired_2ply` pairs/pairing; 120 uncapped games at `60.0s` per player). Standings sort descending by `(pct, pts, is_arena_champ, gen)`; the winner is written as `selected_weights` under `final_official_60s_round_robin`.

### Stage 2a — teacher distillation into two datasets

> **In plain terms:** Have the best CPU engine from Stage 1 play 16,000 deep games to produce both a labeled training dataset for the GPU network and a complete move-by-move replay archive.

Run `stage2_distill.py` with the selected CPU checkpoint. The default is 16,000 games using the exact same shared `openings.py` generator and deterministic depth-8 / `280,000`-node-per-depth teacher search (`depth = 1` uncapped; aborted depths discarded; no wall-clock `spm` deadline so generated datasets remain hardware- and load-independent). While Stage 1 and Stage 2a share the same opening and search engine, their flat recording views differ by target architecture: Stage 1 trains a static NNUE evaluator and excludes immediate tactical wins, whereas Stage 2a trains a policy + value ResNet that must learn tactical moves (excluding only mate-range scores `|best_sc| >= MATE_BOUND - 500`, `completed_depth < 2`, or invalid `best_pi`). Distillation means recording the teacher's move choices and position estimates so the larger network can learn them efficiently.

`stage2_policy_dataset.npz` contains the flat training arrays below (`N` unique filtered positions). A pre-move position qualifies (`valid_mask == 1`) only when `completed_depth >= 2`, `0 <= best_pi < 2592`, and `abs(best_sc) < MATE_BOUND - 500`; deduplication then keeps the first occurrence of each exact `(board, turn)` pair. `q_att` is the attacker-perspective teacher estimate; `best_pi` is the chosen action index; `ply_frac = min(1.0, (pl + 1) / (max(1, game_plies) + 2))`; `gids` stores the 0-based game index (`0..G-1`) linking each flat row directly to its parent game slice in the CSR archive. Outcome `1` means attacker win, `-1` defender win, `0` official draw, and `2` unfinished truncation. Opening positions absent from this table still exist in the complete archive.

| Flat array | dtype and shape | Meaning |
|---|---|---|
| `boards` | `int8`, `(N, 81)` | Flattened 9×9 board state (`0` empty, `1` attacker, `2` defender, `3` king, `4` empty castle) |
| `turns` | `int8`, `(N,)` | Side to move (`1` attacker, `0` defender) |
| `best_pi` | `int16`, `(N,)` | Teacher policy action index (`0..2591`) |
| `q_att` | `float32`, `(N,)` | Attacker-perspective raw CPU evaluator score |
| `outcomes` | `int8`, `(N,)` | Final game outcome (`1`, `-1`, `0`, or `2`) |
| `ply_frac` | `float32`, `(N,)` | Progress fraction `min(1.0, (pl + 1) / (max(1, game_plies) + 2))` |
| `gids` | `int32`, `(N,)` | 0-based game index into the companion CSR archive (`0..G-1`) |

`stage2_policy_dataset_games_lossless.npz` uses a compressed sparse row (CSR) style layout: one concatenated move stream and offsets marking game boundaries. It is lossless with respect to the played moves, so replay starts from the initial board for every game. Let `G` be the game count and `M` the total number of played moves.

| Array | dtype and shape | Meaning |
|---|---|---|
| `game_offsets` | `int32`, `(G+1,)` | Game `g` occupies `[game_offsets[g]:game_offsets[g+1]]` |
| `game_open_plies` | `int8`, `(G,)` | Number of opening-prefix plies in each game |
| `game_open_cat` | `int8`, `(G,)` | Opening category: `0` initial, `1` one ply, `2` two plies, `3` balanced three plies, `4` balanced four plies |
| `game_outcome` | `int8`, `(G,)` | Attacker-perspective outcome `1`, `-1`, `0`, or `2` |
| `game_term_reason` | `int8`, `(G,)` | Termination code from the table below |
| `played_moves` | `int16`, `(M,)` | Exact played move encoded as `source_square * 81 + destination_square` |
| `teacher_best_pi` | `int16`, `(M,)` | Teacher action index; `-1` for unsearched opening moves and forced single-legal-move continuations |
| `teacher_q_att` | `float32`, `(M,)` | Attacker-perspective raw CPU evaluator centipawn-like score units; opening placeholder `0.0` |
| `teacher_depth` | `int8`, `(M,)` | Completed search depth; opening placeholder `0` |
| `valid_mask` | `uint8`, `(M,)` | Whether this move's pre-move position qualifies for flat training |
| `meta_json` | NumPy Unicode scalar | JSON schema, teacher hash, search settings and opening provenance |

| Termination code | Meaning |
|---|---|
| `0` | King captured; attacker win |
| `1` | King reached an edge; defender win |
| `2` | Fewer than two attackers remain; defender win |
| `3` | Second occurrence of the position; draw |
| `4` | No legal move; draw |
| `5` | Training's searched-ply cap; unfinished outcome `2` |

Within each slice, the first `game_open_plies[g]` entries are the opening. Teacher values and `valid_mask` refer to the position **before** `played_moves[i]`. Preserve the metadata and the full archive when publishing the dataset; publishing only the deduplicated flat rows loses game ordering and filtered moves. The schema records the zero-based termination-code convention.

This ten-line replay example runs from `train/` with `PYTHONPATH=.:..:../..`, needs no model weights, and reconstructs each move using the official game's rules. Square indices are row-major from 0 to 80.

```python
import numpy as np
from Tablut import Tablut
z = np.load("outputs/stage2/stage2_policy_dataset_games_lossless.npz", allow_pickle=False)
for g in range(len(z["game_outcome"])):
    game, attacker = Tablut(), True
    lo, hi = map(int, z["game_offsets"][g:g + 2])
    for packed in z["played_moves"][lo:hi]:
        src, dst = divmod(int(packed), 81)
        if not game.make_move(attacker, [[src // 9, src % 9], [dst // 9, dst % 9]]): raise RuntimeError("Illegal archived move")
        attacker = not attacker
```

Run that snippet with `PYTHONPATH=.:..:../..` so `from Tablut import Tablut` works automatically with the official rules in any of the three supported locations: `train/`, its parent `..`, or its grandparent `../..`.

### Stage 2b — supervised residual-network pretraining

> **In plain terms:** Train a fresh GPU neural network (`10×128` ResNet) to imitate the Stage 1 teacher's moves and win/draw/loss estimates so reinforcement learning starts from a strong policy and value model.

Run `stage2_train_resnet.py` on the flat dataset (`stage2_policy_dataset.npz`).

- **Board & action encoding (`encoding.py`):**
  - *10 input planes (9×9):* attacker occupancy, defender occupancy, king occupancy, castle occupancy, edge squares, castle-region squares, clear king escape rays, player to move, attacker count `/ 16`, and defender count `/ 8` (scalars broadcast across the 9×9 grid).
  - *2,592 orthogonal action space:* `policy_idx = (direction * 8 + (distance - 1)) * 81 + source_square`, with `direction` in `0=Up(-1,0)`, `1=Right(0,+1)`, `2=Down(+1,0)`, `3=Left(0,-1)` and `distance` in `1..8`. Eliminates >60% impossible diagonal/self pairs compared to `81×81 = 6,561`, keeps the policy head purely `1×1` convolutional, and is verified by exact bijection across all 1,296 valid orthogonal moves × 8 D4 transforms. Illegal moves are masked only when constructing search priors; supervised policy cross-entropy runs over all 2,592 logits.
  - *Canonical D4 equivariance (`sym in 0..7`):* applies counter-clockwise `rot90` by `sym % 4` followed by horizontal reflection (`fliplr`) when `sym // 4 == 1`, transforming board planes and action indices equivariantly.
- **Exact `10×128` architecture (`resnet.py`):** A 3×3 Conv + BN + ReLU stem feeds ten 128-channel residual blocks (`Conv3×3+BN+ReLU -> Conv3×3+BN + residual -> ReLU`). Zero-based blocks 3 and 7 add KataGo global pooling over the first 32 channels: board-wide mean and max concatenate into 64 values, project `64 -> 128`, and broadcast back into the block. The policy head applies `1×1` Convs `128 -> 64 -> 32` (BN/ReLU after the first) yielding `32 × 81 = 2,592` logits. The value head applies `1×1` Conv `128 -> 16` + BN/ReLU, flattens to `1,296`, and computes `1296 -> 128 -> 3` (ReLU hidden) producing WDL logits ordered `[Attacker, Draw, Defender]`.
- **Targets, optimization & FP16 export (`stage2_train_resnet.py`):**
  - *WDL & policy targets:* In CPU score units, `p = sigmoid(clip(q_att / 520, -20, 20))`, `d = 0.16 * exp(-(q_att / 380)^2)`, `wdl_q = [p*(1-d), d, (1-p)*(1-d)]`, blended as `(1 - lam) * wdl_q + lam * wdl_outcome` and normalized (`lam = 0.0` unfinished, `0.35` draw, `clip(0.50 + 0.35 * ply_frac, 0.50, 0.85)` decisive). Loss is `WDL_CE + 0.65 * policy_CE` with uniform `sw = 1.0`.
  - *Split & schedule:* Reserves 10% of D4 classes for validation (initial board pinned to training). Sets `torch.backends.cudnn.benchmark = True`, keeps contiguous NCHW layout (no `channels_last`), and leaves `allow_tf32` at PyTorch defaults (explicit TF32 and `channels_last` are enabled in Stage 3's `mcts_trainer.py`). Trains 50 epochs with random D4 augmentation, GPU-resident FP16 features, PyTorch AMP (`GradScaler("cuda")`), batch 512, AdamW (`lr = 1.5e-3`, `weight_decay = 2e-4`), cosine min LR `3e-5`, and grad-norm clip `2.0`. Selects minimum `val_bce + 0.30 * pol_ce` (where `val_bce` evaluates `P(Attacker) + 0.5 * P(Draw)`).
  - *FP16 export parity:* Multidimensional tensors save in FP16 and 1D biases/BN stats in FP32 to `stage2_MCTS_ResNet_weights_pretrained.npz` (used directly as Stage 3 Round 0). Reloading up to 64 validation rows enforces finite outputs with max policy-logit diff `<= 0.25` and value-logit diff `<= 0.05`.

### Stage 3 — GPU self-play and improvement

> **In plain terms:** Drop the CPU teacher and let the GPU neural network improve on its own through thousands of Monte Carlo Tree Search self-play games, then select the strongest round under official 60-second match clocks.

Run `stage3_train_mcts.py`.

**Concurrent self-play and tree search (`mcts_core.py`, `mcts_selfplay.py`).**
- **256-slot continuous pool & buffer sizing:** Keeps 256 games active concurrently (replacing finished games immediately to avoid wave stragglers), batching one leaf per active slot across the GPU. Defaults are 4,096 games/round and `1,024` simulations/move (`--n-sims=1024`; draw value `0.0`). Note that 1,024 simulations do not map to a fixed ply depth (CPU Depth-8 also uses five-ply quiescence and threat extensions), but rather sustain selective exploration where shallower budgets plateau early. Each move resets its tree cleanly (`1,024` sims allocate at most 1,025 nodes inside the 1,280-node slot buffer). Self-play reserves `1280 * 256 = 327,680` edges per slot (the earlier 131,072 cap could silently skip expansions when branching exceeded 128; at `G=256`, this adds ~864 MiB host RAM). Production/evaluation preallocates `262,144` nodes and `8,388,608` edges per tree (sized so ~57k sims/s CUDA Graph throughput never truncates 60.0-s moves), with depth buffers of capacity 96 (traversing while `depth < 96 - 2`).
- **PUCT, FPU, virtual loss, 1-ply shortcut & degenerate roots:** Legal-move softmax supplies priors; Predictor Upper Confidence bounds for Trees (PUCT) maximizes `Q + c_puct * prior * sqrt(parent_visits + 1) / (1 + effective_visits)` (`c_puct = 1.75`). Unvisited edges use First-Play Urgency (FPU) equal to the parent's visit-weighted mean minus `fpu_red = 0.22` (or `-0.22` without visited children), floored at `-1`. Production within-tree batching (`batch = 32`) applies virtual loss during collection and removes it on sign-flipping backup. In both `mcts_selfplay.py` and `mcts_core.py`, if `check_king_immediate_status_packed` detects an immediate 1-ply win for the side to move (`not is_att and open_lanes >= 1`, or `is_att and verified_cap == 1`), that child is marked `NODE_TERMINAL` and backs up `node_term_val = 0.995` directly without GPU inference. In self-play, a zero-visit root (`tot_v <= 0`) falls back to uniform `probs = 1 / ne`, `q_root = 0.0`, and `chosen_off = 0`; otherwise `ply_frac = (pl + 1) / (n_r + 2)` over the game's `n_r` recorded moves.
- **Openings, Dirichlet noise, temperature & `< 2%` played-move mask:**
  - *50/50 openings:* Even game IDs (`gid % 2 == 0`, `ceil(n_games / 2)`) start from `INIT`; odd IDs (`gid % 2 == 1`, `floor(n_games / 2)`) sample uniform legal 2-ply starts (up to `MAX_OPEN_ATTEMPTS = 256` retries rejecting terminal/repetitive/stalemate boards, else `RuntimeError`), covering ~97.6% expected of the 550 D4-unique 2-ply states at default game count without deep random noise.
  - *Exploration & sampling:* Root priors mix 75% network prior + 25% Dirichlet noise with adaptive `alpha = 16 / n_legal`. Temperature decays with absolute game ply (including opening) as `tau(abs_ply) = 0.15 + 0.85 * 2^(-abs_ply / 12)`. Strictly when sampling the *played move*, individual actions with raw visit probability `< 0.02` are masked (a per-action threshold, not a cumulative 2% tail); remaining actions sample proportionally to `N(a)^(1 / tau)` in log space (`(1 / tau) * log(max(v / max_v, 1e-12))`, max-shifted before exp/norm), falling back deterministically to `argmax(visits)` if all actions are `< 0.02` or the sum is invalid. The policy training target keeps the top 16 actions from the unpruned root visit distribution and renormalizes them.

**Replay window, RL targets, and optimization (`mcts_trainer.py`).**
- **3-round sliding window:** The latest three round pools (giving ~33%–50% newest-round gradient share vs forgetting) are **concatenated directly** (`np.concatenate`) with **no deduplication and no 420,000-position cap** (unlike Stage 1), while all pools and checkpoints remain on disk. Running 6 epochs/round with random 8-way D4 augmentation covers ~`6/8 = 0.75` of each board's symmetry orbit on average, and `v_loss` naturally plateaus rather than approaching zero as self-play WDL targets become draw-heavy and non-stationary.
- **Expectation-preserving WDL targets & optimizer:** Here `q_att` is an attacker-perspective MCTS value. Set `q = clip(q_att, -1, 1)`, `d = min(0.14 * exp(-(q / 0.55)^2), 1 - abs(q))`, `w = (1 - d + q) / 2`, and `l = (1 - d - q) / 2` (preserving `w - l = q` identically). Blend `[w, d, l]` with the one-hot outcome and normalize using `lam = 0.0` unfinished, `0.40` draw, and `clip(0.55 + 0.30 * ply_frac, 0.55, 0.85)` decisive. Loss is `WDL_CE + 0.85 * sparse_soft_policy_CE` on top-16 targets with uniform `sw = 1.0` and zero teacher KL/anchor. Training enables `channels_last`, TF32, PyTorch AMP (`GradScaler("cuda")`), batch 512, AdamW `weight_decay = 2e-4`, grad-norm clip `2.0`, and a device-local `torch.Generator` seeded with `train_seed = seed_base * 1000 + 17 * round + 7` for permutations and D4 augmentation. Without a validation split, the **final epoch** exports atomically in FP16 after verifying all parameters and reloaded tensors are finite.

**Stage 3 replay pool archive contract (`stage3_MCTS_ResNet_pool_r{rnd:02d}.npz`).**

| Array | dtype and shape | Meaning and validation |
|---|---|---|
| `boards` | `int8`, `(N, 81)` | Flattened board in `{0..4}`; `CASTLE` (`4`) permitted only at square `40` |
| `turns` | `int8`, `(N,)` | Side to move (`1` attacker, `0` defender) |
| `pi_k` | `int16`, `(N, 16)` | Top-16 policy action indices in `0..2591`, padded with `-1` when fewer than 16 actions have positive visits |
| `pr_k` | `float32`, `(N, 16)` | Non-negative normalized top-16 visit probabilities (`0.0` wherever `pi_k == -1`; every row sum satisfies `abs(sum - 1.0) <= 1e-2`) |
| `q_att` | `float32`, `(N,)` | Finite attacker-perspective MCTS root value in `[-1.001, 1.001]` |
| `outcomes` | `int8`, `(N,)` | Final outcome in `{-1, 0, 1, 2}` |
| `ply_frac` | `float32`, `(N,)` | Finite progress fraction `(pl + 1) / (n_r + 2)` in `[0, 1]` |
| `stats_json` / `meta_json` | NumPy Unicode scalar | Round self-play statistics and provenance (`protocol`, `target_version`, `policy_encoding`, `sampler_cfg`, `cpu_weights_sha256`, `r_min`, `s_abs_min`, `round`, `n_games`, `n_sims`, `G`, `rep_mover_val`, `seed`, `weights`, `weights_sha256`, where `weights`/`weights_sha256` identify the **preceding round's source ResNet checkpoint** — or `--gen0-weights` for Round 1 — that generated the pool via its 16-hex-character SHA-256 prefix) |

**Arena selection, finals, and why `--cpu-weights` is required (`stage3_train_mcts.py`).**
- **Self-play vs evaluation guard boundary:** Self-play (`mcts_selfplay.py`) intentionally omits CPU guards (passing a zero dummy `w_f32` with `use_nnue = False` solely for bitboard rules) to avoid a "crutch effect" masking tactical blunders from ResNet outcomes, preserve clean visit targets `π`, and keep `G=256` GPU batching unblocked. By contrast, Stage 3's 120-ms arenas and 60-s 5-finalist finals run the production dual-engine player (with Stage 1 `--cpu-weights` powering the 3/4-ply guards, throughput routing, and CPU failover) so selection aligns with deployment and Stage 2 vs Stage 3 comparisons isolate ResNet gains. Fixed 120-ms arenas require GPU activation at startup (inheriting runtime failover); 60-s finals use production routing and run strictly serially on one dedicated GPU.
- **Round 0 inaugural champion, early stopping & 5-finalist finals:** Round 0 (`--inaugural-round=0`, exact `--gen0-weights`) starts as inaugural champion; every round `>= 1` challenges the current champion over 100 games at 120 ms/move using Stage 1's exact `>= 55%` promote / `[52.5%, 55%)` protect / `< 52.5%` fail rules (`cur = cand` independently of arena promotion). Early stop requires 4 accumulated failures since the last promotion at `round >= 12` (hard cap 40). Up to five finalists (final champion + top four post-champion challengers by descending `(pct, elo, round)`, backfilling by anchored cumulative Elo then round only if the ceiling stops early; Round 0 appears at most once) play 6 side-swapped `paired_2ply` pairs (12 uncapped 60.0-s games) per pairing; standings sort descending by `(pct, pts, is_arena_champ, round)` under `final_official_60s_round_robin` in `stage3_results.json`.

### Game-length and scoring conventions

Tablut has no 50-move no-capture draw rule, and natural decisive games average ~45–50 plies. Three distinct regimes match training efficiency, fast-arena safety, and official tournament rules:

| Use | Limit and unfinished-game treatment |
|---|---|
| Stage 1 self-play, Stage 2a distillation, Stage 3 self-play | 160 searched plies (~3.5× average game length, capturing >98% natural endings without stalling 256-slot batches), excluding opening prefixes; stalemate (`has_any_legal_move`) is checked strictly before truncation on ply 160; unfinished outcome `2` (Stage 2a termination code `5`) keeps the search bootstrap. |
| Stage 1 and Stage 3 fast self-anchor arenas | 120 ms per move; 600 continuation-ply infinite-loop safety fuse (~13× average length). Unfinished games count as `Tr` and are excluded from `(W + 0.5*D)/(W + D + L)`; “decided games” means `W + D + L`, including official draws. |
| Stage 1/3 official 5-finalist finals and deployed player | Official 60.0-s cumulative clock **per player** (up to 120 s total wall time per game); uncapped, with no artificial ply limit, matching `Tablut.py` verbatim. |

### Stage 4 — deployment and isolated verification

> **In plain terms:** Combine the selected GPU and CPU checkpoints into one self-contained Python player (`Team01.py`) with two adjacent weight files, then pass five isolated legality, clock, hardware-routing, and self-play verification gates.

Run `stage4_export.py` with both selected checkpoints. Convolution plus Batch Normalization folding combines the normalization layer's fixed evaluation-time scale and offset into the convolution weights and bias. This is algebraically exact in real arithmetic and avoids an extra inference operation; floating-point evaluation remains subject to rounding. At startup (`Team01.py`), hardware acceleration applies explicit capability and parity gates:
- **Precision:** `TF32` (`matmul` and `cuDNN`) is enabled for CUDA compute capability `major >= 8`. `FP16` is attempted when `major >= 7` (avoiding `bfloat16` for pre-Ampere T4 compatibility and avoiding `torch.compile()` so no Triton/C++ compiler is required on grading hosts) and falls back to `FP32` if a dummy forward pass produces any non-finite value. Two concurrent GPU `Player()` instances consume only ~49 MB peak VRAM.
- **Memory layout:** `NCHW` and `NHWC` (`channels_last`) are each warmed up for 5 passes and timed over 12 synchronized passes; `NHWC` is selected only if finite and strictly faster than `NCHW`.
- **CUDA Graph:** Collapses ~45 small `batch=32` Conv+BN-folded kernels plus post-processing (`softmax`, float casts) and pinned-memory H2D/D2H transfers into a single replay (partial batches `< 32` are zero-padded to static `B=32`, which is batch-independent after `eval() + fuse_bn_inplace()`). Captured and parity-checked at exact `B=32` only when finite and max absolute policy and value differences against eager execution are both `< 1e-4`; enabled only when end-to-end graph latency (H2D copy + replay + D2H copy + sync) is `< 0.95 ×` end-to-end eager latency over 15 timed passes, otherwise keeping the eager fused-network path.

**Tactical guards (`mate_guard_ms = 12.0`, i.e., `12 ms`).** Both guards reuse the Stage 1 CPU PVS-NNUE engine via narrow-window mate-only boolean probes (`[MATE_BOUND - 200, MATE_BOUND - 199]`) and are gated by remaining clock so they never jeopardize low-time moves:
1. **Pre-MCTS 3-ply Mate Guard:** Runs before MCTS when `enable_mate_guard` is true and `remaining_budget > 2.0s`, with a `0.45 × 12 ms = 5.4 ms` deadline (`_find_mate_in_3`); if a legal forced mate is returned, it is played immediately (skipping MCTS completely for a net clock savings).
2. **Post-MCTS 4-ply tri-state Blunder Guard:** Runs after MCTS when `enable_mate_guard` is true, `(remaining_budget - elapsed) > 2.0s`, `ne >= 2`, and `n_sims > 0`. It probes MCTS's top choice with `0.22 × 12 ms = 2.64 ms` (`_opponent_mate_in_3_state`), returning `1` (`PROVEN_MATE`), `0` (`PROVEN_SAFE`), or `-1` (`TIMEOUT_UNKNOWN`). Only if the top choice returns `1` does it scan the top 4 root moves by visit count (`np.argsort(-ns)[:4]`), giving each legal alternative `0.16 × 12 ms = 1.92 ms` (up to 3 alternatives normally, or up to 4 on visit ties if `best_move` lies outside the first 4 indices — nominal budget up to `13.8 ms`, or `15.72 ms` on ties) and switching only to the first candidate returning `0` (`PROVEN_SAFE`); `-1` (`TIMEOUT_UNKNOWN`) never triggers a switch, and if no checked alternative returns `0`, the engine retains MCTS's original top-visit move rather than switching to an unverified low-visit candidate.
3. **Special-position semantics in `_opponent_mate_in_3_state`:** Immediate wins by our candidate move, post-move repetitions, or positions leaving the opponent with zero legal replies return `0` (not a forced loss). All opponent 1-ply wins are explicitly enumerated before calling `search_root_packed`, including forced single-reply (`nm_opp == 1`) positions where a depth-2 `pvs_search_packed` follow-up handles the reply explicitly (since `search_root_packed` returns `sc = 0` for `n_moves == 1`). The probe temporarily appends `post_h` to `O64_HIST` and always restores the original history slice in a `finally` block. Because the probe uses bounded-budget selective PVS, `0` denotes a bounded-horizon safe check and timeout yields `-1`.

**Throughput routing and failover lifecycle (`throughput.py`, `Team01.py`).** Unlike Stage 3 self-play (`mcts_selfplay.py`, fixed `G=256` GPU batching), deployment/evaluation (`Team01.py` / `FullMCTSPlayer`) gates GPU activation on measured hardware speed:
- **Untimed startup benchmarks:**
  - *CPU (`_benchmark_cpu_pvs_nps`):* Runs `search_root_packed` from `INIT_ARR` (attacker) at `depth = 5`, `contempt = -30`, `0.4s` deadline, returns `cpu_pvs_nps = max(50000.0, nodes / max(1e-4, dt))`, and resets TT/killers/countermoves/history in a `finally` block.
  - *GPU (`_init_gpu_engine`):* After warming up Numba MCTS JIT and expanding `INIT_ARR`, times **12 realistic MCTS batches** (`collect_batch` + `_gpu_eval_batch` + `finish_batch`, `batch_size = 32`), computing `full_batch_s = max(0.001, dt_bench / 12)`, `init_gpu_sims_s = (12 * B) / max(1e-4, dt_bench)`, `init_r_ratio = init_gpu_sims_s / (cpu_pvs_nps / 1e6)`, and `stop_margin_s = max(0.015, 2.5 * gpu_batch_ms / 1000.0)` (`gpu_batch_ms = best_ms * (1 + throttle_mult)`).
- **Activation thresholds (`R` and `S`):** GPU activation requires both the dimensionless CPU-relative ratio `R >= R_min` (`2100.0`, adapting automatically to host CPU speed—calibrated from stepped artificial-throttling benchmarks on RTX 4090: `60.0%` at `R = 2,487` vs `32.5%` at `R = 1,738`) and absolute floor `S >= S_abs_min` (`1500.0 sims/s`).
- **Runtime hysteresis & permanent hot failover:** After each move's MCTS loop finishes, `_monitor_throughput(n_sims, search_dt)` inspects qualifying moves (`n_sims >= 64` and `search_dt >= 0.15s`; shorter moves are skipped to avoid timer-jitter false triggers). A move is slow if `R < 0.80 * R_min` (`< 1680.0`) or `S < 0.80 * S_abs_min` (`< 1200.0 sims/s`). Healthy qualifying moves reset `low_perf_streak = 0`; two consecutive slow qualifying moves call `_release_gpu()` (`use_gpu = False`), switching all **subsequent** moves permanently via inheritance (`super()._choose_move`) to the **full iterative-deepening Stage 1 CPU PVS-NNUE engine** (up to depth 18, sharing exact `game_history` and remaining clock—*not* the 3-ply sentinel).
- **Low-clock immunity, new-game reset & exception failover:** Low remaining clock (`<= 2.0s` / `<= 1.2s`) **never** triggers CPU fallback on a healthy GPU (it stays on GPU via guard skipping and emergency batches). Starting a new game resets `low_perf_streak = 0` only and does **not** re-initialize the GPU. An unexpected runtime GPU exception immediately calls `_release_gpu()`, deducts the failed attempt plus cleanup elapsed time from `remaining_budget`, and retries that same move via CPU PVS-NNUE within the remaining clock. `torch.set_num_threads(1)` keeps PyTorch helper threads off search timing.

**Tournament move choice.** Evaluation and deployment disable Dirichlet noise, temperature sampling, and the 2% mask, picking the deterministic lexicographic maximum `(visits, mean Q, prior)`, subject only to the 3-ply Mate Guard and 4-ply tri-state Blunder Guard.

**Official interface, new-game detection, clock allocation, and stopping rules (`Team01.py`, `pvs_engine.py`).**
- **Official interface & `_detect_new_game`:** Official matches pass a `9×9` nested list of strings (`'.'`, `'A'`, `'D'`, `'K'`, `'X'`) to `play_attacker(board)` / `play_defender(board)` (returning `[[r0, c0], [r1, c1]]`, zero-based) with no reset callback. `_detect_new_game` runs **before** any clock/emergency check (preventing Move 1 of Game 2 from inheriting Game 1's remaining clock) and triggers `_reset_game_state` if any of five conditions holds: (1) first move or side switch (`last_role is None or last_role != is_attacker`), (2) attacker observes exact initial-board equality (`INIT_ARR`) with `moves_played > 0` (preventing opening-move false resets), (3) king reappears on center square `40` after `last_post_board[40]` was empty `CASTLE`, (4) attacker or defender count increases vs `last_post_board`, or (5) more than two opponent-occupied squares changed vs `last_post_board`. Resetting clears `game_history` (pre-seeding the initial attacker Zobrist hash when playing defender), `moves_played = 0`, `remaining_budget = 56.5`, `last_eval = 0`, `TT_EMPTY`, killers, countermoves, history scores, and `low_perf_streak = 0`.
- **Piecewise clock allocation (`_allocate_time`):** Starts with `56.5s` internally (3.5s safety reserve against the official `60.0s` clock) and deducts elapsed wall time after every move as `max(0.0, remaining_budget - elapsed)` without replenishment. Let `rem = remaining_budget`:
  - `rem <= 1.2s`: `soft = 0.008s`, `hard = 0.015s`;
  - `1.2s < rem <= 3.5s`: `soft = max(0.035, rem / 36.0)`, `hard = min(soft * 1.5, rem * 0.10)`;
  - `3.5s < rem <= 9.0s`: `soft = rem / 25.0`, `hard = min(soft * 1.7, rem * 0.13)`;
  - `rem > 9.0s`: `est_left = max(16.0, 35.0 - 0.45 * moves_played)`, `soft = rem / est_left`, multiplied by `0.80` for `moves_played < 2` and `1.15` for `2 <= moves_played <= 22`, capped at `min(soft, rem * 0.10, 2.25)`, with `hard = min(soft * 1.95, rem * 0.17, 3.60)`.
- **GPU MCTS stopping & emergency rules (`Team01.py`):** Immediate 1-ply wins are checked first. If `rem <= 0.02s`, returns `first_legal_mv` directly with zero neural evaluations. Otherwise sets `hard_deadline = min(t0 + hard_time, t0 + max(0.0, rem - 0.005))` (`5 ms` reserve), `is_emergency = (hard_time <= stop_margin_s + 0.005) or (rem <= 1.2)`, `est_batch_s = max(full_batch_s, 1.5 * gpu_batch_ms / 1000.0, 0.001)`, and `fin_reserve_s = 0.002`. Before root inference, if `now + est_batch_s + fin_reserve_s >= hard_deadline`, returns `first_legal_mv` directly (no depth-1 CPU fallback). Inside the loop, stops early if the tree nears capacity (`node_top >= 262144 - B - 4` or `edge_top >= 8388608 - 150 * B`), in emergency mode if `now + est_batch_s + fin_reserve_s >= hard_deadline` or `(n_sims > 0 and now >= soft_deadline)`, and in normal mode at `hard_deadline - stop_margin_s`, or once `now >= soft_deadline` when `ne < 2`, `n_sims < 256`, `top1_visits >= 1.45 * top2_visits`, or `now >= t0 + 1.35 * soft_time`.
- **CPU PVS-NNUE low-clock caps & early stopping (`pvs_engine.py` / `Team01.py`):** Computes `legal_fallback_packed` (catching immediate 1-ply wins) first; returns it immediately if `rem <= 0.02s`. Above `0.02s`, caps `max_depth` at `1` (`rem <= 0.30s`), `2` (`<= 1.2s`), `6` (`<= 3.5s`), and `18` (`> 3.5s`). Breaks before `depth >= 2` if `now >= hard_deadline - 0.006`. Completed iterations stop immediately on `best_score >= MATE_BOUND` (or abort); if `depth >= 4` and score drops by `> 250 cp`, `soft_time` extends to `min(soft_time * 1.5, hard_time * 0.90)`; otherwise stops early at `depth >= 5` with unchanged best move after `0.55 * soft_time`, or `depth >= 3` after `0.72 * soft_time`. (120-ms arenas and full-clock harness configure budgets explicitly; `56.5s` is the deployment default.)

**Export contract, schema validation, and checksum conventions (`stage4_export.py`).**
- **Exact companions & atomic installation:** Both companion `.npz` archives are exact, un-nested byte-for-byte copies of `--weights` and `--cpu-weights` (verified directly against inputs without reading upstream JSON). After all five gates pass, Stage 4 atomically installs the three player/weight files plus `outputs/stage4/stage4_audit.json` (default `--out-json`) in one rollback-protected pass.
- **Strict schema loading & stem lookup:** Runtime loading enforces `allow_pickle=False` without hardcoded checkpoint hashes. ResNet archives check exact keys, finite real floating parameter/stat tensors, and integer `num_batches_tracked` of shape `()` or `(1,)` (matching both `state_dict()` and `TablutResNet.export_fp16_npz()`); PVS archives check the allowed Stage 1 key set (rejecting extra keys), valid weight/metadata dtypes, exact shapes, and finiteness. Any compatible Stage 1/3 checkpoints can be compared directly via `Player(weights_path=..., resnet_weights_path=...)` (see [Local matches and packaging](#local-matches-and-packaging)). Lookup resolves from `__file__` and filename stem, so renaming all three together (e.g., `Team05.py`, `Team05_MCTS_ResNet_weights.npz`, `Team05_PVS_NNUE_weights.npz`) works from any directory.
- **Digest lengths & ownership:** Stage 1 and Stage 3 record 16-hex-character SHA-256 prefixes for checkpoint tracking/resume (Stage 3 CPU-routing provenance records a full 64-char SHA-256); Stage 2a, Stage 2b, and Stage 4 record full 64-char SHA-256 digests. Inside `train/outputs/`, each checkpoint stays strictly under its producing stage (Stage 3 reads Stage 1 weights in place), while two-digit numbers (`gen01`, `r01`) label checkpoints and pools.

**AST pruning and five isolated verification gates (`stage4_export.py`).** The exporter parses Python's AST to strip the training-only `apply_move` helper while keeping packed search routines, then runs five isolated subprocess gates (`1800s` timeout each, zero training imports):

1. **Gate 1 — source compliance:** AST import whitelist, zero forbidden APIs or `assert` statements (all runtime/resume checks use explicit `if ...: raise` so `python -O` never strips safety validation), and isolated `-O` import.
2. **Gate 2 — artifact integrity:** standalone CPU/ResNet initialization, exact companion archive byte and full SHA-256 parity directly against the supplied `--weights` and `--cpu-weights` inputs (`allow_pickle=False`), and exact loaded CPU and ResNet tensor parity. SHA-256 digests are recorded in `outputs/stage4/stage4_audit.json`; runtime loaders validate archive readability, schema, shapes and finiteness without hardcoded checkpoint hashes.
3. **Gate 3 — GPU legality and clocks:** uncapped standard-start games at `60.0s`, `2.5s` (mathematically simulating a 24× slower host), and `0.6s` (100× slower host), requiring zero faults/overruns under external official legality and cumulative-clock checks (trapping exceptions externally since `Tablut.play()` catches exceptions silently).
4. **Gate 4 — routing and CPU fallback:** synthetic fixtures with `CPU_nps=1e6` check fast GPU routing at `S=3200` versus weak-GPU fallback at `S=32`; slow moves at `S=100` versus healthy moves at `S=4096` exercise two consecutive qualifying slow moves for hot failover and healthy-move streak reset, followed by a pure-CPU (`CUDA_VISIBLE_DEVICES=""`) uncapped `60.0s` game with zero faults/overruns.
5. **Gate 5 — GPU versus its own CPU:** two standard-start games plus eight paired two-ply-opening games at `60.0s`, uncapped, requiring zero faults and zero clock overruns; there is no fixed GPU win-rate threshold.

Successful verification writes `outputs/stage4/stage4_audit.json` with hashes and gate evidence. GPU gates require CUDA; the CPU-only path remains supported for playing matches.

### Key training and inference hyperparameters

| Component | Key settings |
|---|---|
| Stage 1 self-play & NNUE | `3,200` games/gen; Depth-8 / `280,000` nodes/depth; `160`-ply cap; `21,922` params (`96 -> 32 -> 1`, 2 buckets); `K = 520 cp`; batch `2,048`; AdamW (`wd = 7e-4` neural, `0` `tac_w`) |
| Stage 2a / 2b distillation | `16,000` Depth-8 games; `10×128` ResNet + KataGo pooling (`3.16M` params); AdamW `lr = 1.5e-3`, `wd = 2e-4`, cosine min `3e-5`, `50` epochs, batch `512`, `pol_weight = 0.65`; WDL blend (`stage2_train_resnet.py:51-55`): `0.0` unfinished, `0.35` draw, `clip(0.50 + 0.35 * ply_frac, 0.50, 0.85)` decisive |
| Stage 3 MCTS & RL | `4,096` games/round (`G = 256`), `1,024` sims/move; `c_puct = 1.75`, `fpu_red = 0.22`, `batch = 32` online; `pol_weight = 0.85`; WDL blend (`mcts_trainer.py:96`): `0.0` unfinished, `0.40` draw, `clip(0.55 + 0.30 * ply_frac, 0.55, 0.85)` decisive; cosine decay to `15%` of round LR |
| Stage 3 round LR / epochs | R1 `2.5e-4/10`; R2 `1.5e-4/8`; R3 `8e-5/6`; R4–5 `5e-5/6`; R6 `3e-5/6`; R7–8 `2e-5/6`; R9–10 `1.5e-5/6`; R11–12 `1.2e-5/6`; R13–16 `1e-5/6`; later `8e-6/6` |
| Deployment routing & guards | `R = S / (CPU_nps / 1e6)`; `R_min = 2100.0`, `S_abs_min = 1500.0 sims/s`; `80%` hysteresis (`< 1680.0` / `< 1200.0`), 2 slow moves failover; `mate_guard_ms = 12.0` (3-ply `5.4 ms`, 4-ply probe `2.64 ms`, alt `1.92 ms`); internal clock `56.5s` |


## 4. Exact official Python 3.12 environment: `jc4004_eval`

Use the organizer's UTF-16 `requirements.txt`. From the directory containing that file, create and activate the environment and install **all three** CUDA 12.1 PyTorch wheels explicitly:

```bash
conda create -n jc4004_eval python=3.12 -y
conda activate jc4004_eval
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

The following Python block has exactly three lines. It decodes the supplied file as UTF-16 and installs the other 48 pinned packages while excluding the three PyTorch entries, preserving their `+cu121` builds. Run it in the same activated environment:

```bash
python - <<'PY'
from pathlib import Path; import re, subprocess, sys
lines = Path("requirements.txt").read_text(encoding="utf-16").splitlines()
subprocess.check_call([sys.executable, "-m", "pip", "install", *[s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#") and re.split(r"[=<>!~\s]", s.strip(), maxsplit=1)[0].lower() not in {"torch", "torchvision", "torchaudio"}]])
PY
python -m pip check
```

Use this environment's Python for every training and audit command. CUDA is NVIDIA's GPU execution platform. A CUDA-capable GPU is needed for neural-network training and GPU verification. The official rules file must be inside `train/`, in its parent directory, or in its grandparent directory; the modules find the first matching location. No repository installation is necessary.

## 5. End-to-end reproduction and local matches

This runbook supports the University of Aberdeen JC4004 submission. Complete each step before starting the next. If Stage 1 is already running, monitor that process; do not launch another writer into its output directory.

### Three ways to run from this delivered repository

Because this repository already bundles the completed `outputs/stage{1,2,3,4}` artifacts from our full training run, choose the mode that matches your goal:

1. **Reuse delivered outputs (no retraining):** Inspect `outputs/stage1/stage1_results.json`, `outputs/stage2/stage2_distill_meta.json`, `outputs/stage2/stage2_MCTS_ResNet_results.json`, `outputs/stage3/stage3_results.json`, and `outputs/stage4/stage4_audit.json`, or run the [local match commands](#local-matches-and-packaging) directly against `../Team01.py`.
2. **Resume or verify in place (using `outputs/stage*`):** Running Stage 1 or Stage 3 against the existing `outputs/stage1` or `outputs/stage3` directory automatically enters the checkpoint-resume branch: it verifies **every committed checkpoint** and loads/validates the **replay pools required for resume** (Stage 1 loads the latest three committed pools; Stage 3 loads the latest two committed pools so that, together with the newly generated round pool, they form the three-round training window). On a converged run, training is skipped and the official 60.0-s 5-finalist round-robin runs immediately. Use `>>` so existing logs are preserved.
3. **True fresh run from scratch (preserving delivered artifacts):** Starting from the repository root (`Bifrost-RL/`), activate `jc4004_eval` and enter `train/` (if you are already inside `train/`, activate `jc4004_eval` and skip `cd train`). Point all four stages to a new root directory (for example `RUN_ROOT=outputs_fresh`) and a separate export path (for example `../Team01_fresh.py`) so none of the delivered checkpoints or results are overwritten or resumed:

```bash
conda activate jc4004_eval
cd train
(set -euo pipefail
RUN_ROOT=outputs_fresh
mkdir -p "$RUN_ROOT/stage1" "$RUN_ROOT/stage2" "$RUN_ROOT/stage3" "$RUN_ROOT/stage4"
CUDA_VISIBLE_DEVICES="" python -O -B -u stage1_train_pvs.py --out-dir "$RUN_ROOT/stage1" > "$RUN_ROOT/stage1/stage1.log" 2>&1
CPU=$(python -B -c 'import json, sys; print(sys.argv[1] + "/" + json.load(open(sys.argv[1] + "/stage1_results.json"))["selected_weights"])' "$RUN_ROOT/stage1")
CUDA_VISIBLE_DEVICES="" python -O -B -u stage2_distill.py --weights "$CPU" --out-dir "$RUN_ROOT/stage2" > "$RUN_ROOT/stage2/stage2_distill.log" 2>&1
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage2_train_resnet.py --data-npz "$RUN_ROOT/stage2/stage2_policy_dataset.npz" --out-dir "$RUN_ROOT/stage2" > "$RUN_ROOT/stage2/stage2_resnet.log" 2>&1
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage3_train_mcts.py --gen0-weights "$RUN_ROOT/stage2/stage2_MCTS_ResNet_weights_pretrained.npz" --cpu-weights "$CPU" --out-dir "$RUN_ROOT/stage3" > "$RUN_ROOT/stage3/stage3.log" 2>&1
RESNET=$(python -B -c 'import json, sys; print(sys.argv[1] + "/" + json.load(open(sys.argv[1] + "/stage3_results.json"))["selected_weights"])' "$RUN_ROOT/stage3")
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage4_export.py --weights "$RESNET" --cpu-weights "$CPU" --out-dir "$RUN_ROOT/stage4" --out-py ../Team01_fresh.py > "$RUN_ROOT/stage4/stage4.log" 2>&1
)
```

To play local matches with the freshly exported `../Team01_fresh.py` (which automatically loads its matching adjacent `../Team01_fresh_MCTS_ResNet_weights.npz` and `../Team01_fresh_PVS_NNUE_weights.npz` companions) rather than the repository's delivered `../Team01.py`, run from `train/`:

```bash
python -O -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))
rules = next(p for p in (Path("."), Path(".."), Path("../..")) if (p / "Tablut.py").is_file())
sys.path.insert(0, str(rules.resolve()))
from Tablut import Tablut
from Team01_fresh import Player
Tablut().play(Player(), Player(force_cpu=True))
Tablut().play(Player(force_cpu=True), Player())
PY
```

### Compact one-shot summary (empty `outputs/` only — full pipeline from scratch)

Activate `jc4004_eval`, then enter `train/`. Use this compact pipeline block **only on an empty `outputs/` tree** (or use Mode 3 above with `RUN_ROOT=outputs_fresh` to avoid touching the delivered `outputs/`). Do **not** run this full four-stage block as a generic in-place resume command: Stage 1 resume re-runs its final 60-s selection, and Stages 2a/2b unconditionally overwrite their upstream dataset and pretrained weights — if either `$CPU` or the retrained Stage 2b checkpoint bytes differ across hardware/libraries, Stage 3's strict provenance hash check will intentionally reject resuming into an existing `outputs/stage3/`. To resume an interrupted Stage 1 or Stage 3 in place, run **only that stage's individual `>>` resume command** in Section 5.1 or 5.4 while preserving its original upstream inputs; if an upstream stage is re-run, start downstream stages in a new `--out-dir`. Keep the whole `outputs/` tree when moving the folder; stage results identify checkpoints by paths relative to their own stage directory. No command uses a bundled historical model.

The compact block below uses `>` to create fresh logs on an empty `outputs/` tree; the Step-by-Step Runbook below shows explicit `>>` continuation commands for single-stage resume/restart.

```bash
(set -euo pipefail
# Run only on an empty outputs/ tree (see Mode 3 above to run cleanly alongside delivered outputs).
# Stage 1: train and select the CPU checkpoint.
mkdir -p outputs/stage1 outputs/stage2 outputs/stage3 outputs/stage4
CUDA_VISIBLE_DEVICES="" python -O -B -u stage1_train_pvs.py --out-dir outputs/stage1 > outputs/stage1/stage1.log 2>&1
CPU=$(python -B -c 'import json; print("outputs/stage1/" + json.load(open("outputs/stage1/stage1_results.json"))["selected_weights"])')

# Stage 2a: produce both the flat table and complete game archive.
CUDA_VISIBLE_DEVICES="" python -O -B -u stage2_distill.py --weights "$CPU" --out-dir outputs/stage2 > outputs/stage2/stage2_distill.log 2>&1

# Stage 2b: learn the policy and win/draw/loss network.
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage2_train_resnet.py --data-npz outputs/stage2/stage2_policy_dataset.npz --out-dir outputs/stage2 > outputs/stage2/stage2_resnet.log 2>&1

# Stage 3: round 0 is exactly the pretrained checkpoint above.
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage3_train_mcts.py --gen0-weights outputs/stage2/stage2_MCTS_ResNet_weights_pretrained.npz --cpu-weights "$CPU" --out-dir outputs/stage3 > outputs/stage3/stage3.log 2>&1
RESNET=$(python -B -c 'import json; print("outputs/stage3/" + json.load(open("outputs/stage3/stage3_results.json"))["selected_weights"])')

# Stage 4: export adjacent player/weights and run all five gates.
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage4_export.py --weights "$RESNET" --cpu-weights "$CPU" --out-dir outputs/stage4 --out-py ../Team01.py > outputs/stage4/stage4.log 2>&1
)
```

<a id="stage-contracts"></a>
### Stage resume and input/output contracts

Paths are relative to `train/`. The shell variables `$CPU` and `$RESNET` come from completed selection JSON files. Weight ownership stays with the stage that produced each checkpoint.

| Step | Hardware needed | Inputs | Outputs | Resume behavior | Handoff variable/file |
|---|---|---|---|---|---|
| Stage 1 | CPU only | Handcrafted generation 0; no prior weights | `outputs/stage1/`: results, generation checkpoints and pools | Automatic committed-generation resume; regenerate uncommitted generation | `$CPU` from `stage1_results.json` |
| Stage 2a | CPU only | `$CPU` | `outputs/stage2/`: flat dataset, CSR archive, metadata | Single pass; restart from beginning | `stage2_policy_dataset.npz` |
| Stage 2b | One CUDA GPU | Flat dataset | `outputs/stage2/`: pretrained weights and results | Single pass; restart from beginning | `stage2_MCTS_ResNet_weights_pretrained.npz` |
| Stage 3 | One CUDA GPU and CPU search | Pretrained weights and `$CPU` | `outputs/stage3/`: results, round checkpoints and pools | Automatic committed-round resume; reuse validated saved round pool | `$RESNET` from `stage3_results.json` |
| Stage 4 | One CUDA GPU and CPU verification | `$RESNET` and `$CPU` | Three adjacent deployment files and `outputs/stage4/stage4_audit.json` | Single pass; rebuild and repeat all gates | `../Team01.py` and both companion archives |

<a id="step-by-step-runbook"></a>
### Step-by-Step Runbook

**Working directory and environment — before every step.** Open a terminal at the repository root (`Bifrost-RL/`), then run:

```bash
conda activate jc4004_eval
cd train
mkdir -p outputs/stage1 outputs/stage2 outputs/stage3 outputs/stage4
```

If already inside `train/`, activate the environment and stay there instead of repeating the relative `cd`. All commands below run from this same `train/` directory. Run the monitoring command in a second terminal in that directory. `Ctrl+C` stops `tail` without stopping training. The training commands run in the foreground; wait for a successful exit. `-u` makes Python log output unbuffered.

**GPU selection.** The CPU steps explicitly hide CUDA with `CUDA_VISIBLE_DEVICES=""`. GPU steps use `CUDA_VISIBLE_DEVICES=0`: replace `0` with a free physical GPU index. The selected GPU appears as device 0 inside that process. Check the machine and the activated environment before a GPU step:

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 python -B -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

**Log rule.** `>` starts a fresh log, overwriting any previous log. Use `>>` on continuation or restart to append and preserve earlier evidence. Saved results control checkpoint resume; the log does not. Never run two instances of a stage against the same output directory.

#### 5.1. Stage 1 — CPU self-play and selection

1. **Working directory and environment:** run the shared setup above; remain in `train/`.
2. **Hardware and GPU selection:** CPU only. Optional supported flags: `--n-workers` (default 16, self-play and 120-ms arena) and `--fc-workers` (default 8, full-clock matches). Add them before the redirection if adjusting CPU concurrency.
3. **Launch command (empty `outputs/stage1` starts from scratch; delivered `outputs/stage1` enters resume — use `--out-dir outputs_fresh/stage1` for a separate clean run):**

```bash
CUDA_VISIBLE_DEVICES="" python -O -B -u stage1_train_pvs.py --out-dir outputs/stage1 > outputs/stage1/stage1.log 2>&1
```

4. **Monitor live progress:**

```bash
tail -f outputs/stage1/stage1.log
```

5. **Resume or restart after interruption:** Automatic checkpoint resume needs no `--resume` flag. Re-running the same command detects `stage1_results.json`, verifies every committed checkpoint's 16-hex-character SHA-256 prefix and provenance, skips completed generations, and continues from the last committed generation. It checks pool source-weight SHA-256 references and validates the latest three replay pools needed for training against their metadata, provenance and array contracts. These are source-weight hashes, not separate SHA-256 hashes of entire pool archives. If interrupted mid-generation, the uncommitted generation is regenerated, including self-play, training and challenge. After verifying a converged run, training is skipped and the final is run immediately. An interrupted final 5-finalist round-robin reruns cleanly rather than resuming individual games. Preserve the log with this exact append command:

```bash
CUDA_VISIBLE_DEVICES="" python -O -B -u stage1_train_pvs.py --out-dir outputs/stage1 >> outputs/stage1/stage1.log 2>&1
```

6. **Verify completion and extract the handoff:** Look for `Stage-1 PVS-NNUE FROM SCRATCH COMPLETE`. Expect `outputs/stage1/stage1_results.json`, `stage1_PVS_NNUE_weights_gen0_handcrafted.npz`, `stage1_PVS_NNUE_weights_gen{gen:02d}.npz` and `stage1_PVS_NNUE_pool_gen{gen:02d}.npz` under `outputs/stage1/`. After final selection, extract, print and check the handoff:

```bash
CPU=$(python -B -c 'import json; print("outputs/stage1/" + json.load(open("outputs/stage1/stage1_results.json"))["selected_weights"])')
printf '%s\n' "$CPU"
test -f "$CPU"
```

#### 5.2. Stage 2a — teacher dataset generation

1. **Working directory and environment:** run the shared setup above; remain in `train/`.
2. **Hardware and GPU selection:** CPU only. Optional supported `--n-workers` defaults to 16; this script has no `--fc-workers` option. In a new shell, reconstruct `$CPU` using the Stage 1 extraction block.
3. **Fresh-start command** *(for a separate clean run preserving delivered outputs, replace `outputs/stage2` with `outputs_fresh/stage2` and ensure `$CPU` points into `outputs_fresh/stage1/`)*:

```bash
CUDA_VISIBLE_DEVICES="" python -O -B -u stage2_distill.py --weights "$CPU" --out-dir outputs/stage2 > outputs/stage2/stage2_distill.log 2>&1
```

4. **Monitor live progress:**

```bash
tail -f outputs/stage2/stage2_distill.log
```

5. **Resume or restart after interruption:** Single pass: there is no mid-stage resume. Re-run the same command from the beginning. Atomic temporary-file writes provide clean replacement of completed output files. Wait for the whole stage to finish before using its outputs. Preserve the log with this exact append command:

```bash
CUDA_VISIBLE_DEVICES="" python -O -B -u stage2_distill.py --weights "$CPU" --out-dir outputs/stage2 >> outputs/stage2/stage2_distill.log 2>&1
```

6. **Verify completion and extract the handoff:** Look for `LOSSLESS ARCHIVE READY`. All three files must be produced: `outputs/stage2/stage2_policy_dataset.npz`, `outputs/stage2/stage2_policy_dataset_games_lossless.npz`, and `outputs/stage2/stage2_distill_meta.json`. The flat dataset is the Stage 2b input; retain the complete CSR archive for replay.

#### 5.3. Stage 2b — supervised ResNet pretraining

1. **Working directory and environment:** run the shared setup above; remain in `train/`.
2. **Hardware and GPU selection:** One selected CUDA GPU. Neither `--n-workers` nor `--fc-workers` is supported.
3. **Fresh-start command** *(for a separate clean run preserving delivered outputs, replace `outputs/stage2` with `outputs_fresh/stage2`)*:

```bash
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage2_train_resnet.py --data-npz outputs/stage2/stage2_policy_dataset.npz --out-dir outputs/stage2 > outputs/stage2/stage2_resnet.log 2>&1
```

4. **Monitor live progress:**

```bash
tail -f outputs/stage2/stage2_resnet.log
```

5. **Resume or restart after interruption:** Single pass: there is no mid-epoch or mid-stage resume. Re-run the same command from the beginning. Weights and results use atomic temporary-file replacement. A file left from an interrupted or earlier invocation does not by itself establish completion of this invocation. Preserve the log with this exact append command:

```bash
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage2_train_resnet.py --data-npz outputs/stage2/stage2_policy_dataset.npz --out-dir outputs/stage2 >> outputs/stage2/stage2_resnet.log 2>&1
```

6. **Verify completion and extract the handoff:** Look for the final `COMPLETE in` line containing `best=` and `sha256=`. Expect `outputs/stage2/stage2_MCTS_ResNet_weights_pretrained.npz` and `outputs/stage2/stage2_MCTS_ResNet_results.json`. The pretrained file is passed directly to Stage 3 as round 0.

#### 5.4. Stage 3 — GPU self-play and selection

1. **Working directory and environment:** run the shared setup above; remain in `train/`.
2. **Hardware and GPU selection:** One selected CUDA GPU plus CPU search. Neither `--n-workers` nor `--fc-workers` is supported. In a new shell, reconstruct `$CPU` using the Stage 1 extraction block. Stage 3 defaults `NUMBA_NUM_THREADS` to `min(8, max(1, cpu_count // 2))` to avoid OpenMP barrier contention on shared multi-core hosts without TBB; override it via the `NUMBA_NUM_THREADS` environment variable within the host CPU count.
3. **Launch command (empty `outputs/stage3` starts from scratch; delivered `outputs/stage3` enters resume — for a separate clean run preserving delivered outputs, replace `outputs/stage2` and `outputs/stage3` with `outputs_fresh/stage2` and `outputs_fresh/stage3` and use `$CPU` from `outputs_fresh/stage1/`):**

```bash
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage3_train_mcts.py --gen0-weights outputs/stage2/stage2_MCTS_ResNet_weights_pretrained.npz --cpu-weights "$CPU" --out-dir outputs/stage3 > outputs/stage3/stage3.log 2>&1
```

4. **Monitor live progress:**

```bash
tail -f outputs/stage3/stage3.log
```

5. **Resume or restart after interruption:** Automatic checkpoint resume needs no `--resume` flag. Re-running the same command detects `stage3_results.json`, verifies every committed checkpoint and pretrained input using 16-hex-character SHA-256 prefixes, and CPU routing provenance using a full 64-character SHA-256, skips completed rounds, and continues. Required replay pools are validated against metadata, source-weight SHA-256 references and array contracts; the script does not compute separate whole-pool archive hashes. If interrupted mid-round, it reuses a validated saved round pool if already written; otherwise self-play runs again. Training and any uncommitted challenge rerun from the preceding committed checkpoint. After verifying a converged run, training is skipped and the final is run immediately. An interrupted final 5-finalist round-robin reruns cleanly. Preserve the log with this exact append command:

```bash
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage3_train_mcts.py --gen0-weights outputs/stage2/stage2_MCTS_ResNet_weights_pretrained.npz --cpu-weights "$CPU" --out-dir outputs/stage3 >> outputs/stage3/stage3.log 2>&1
```

6. **Verify completion and extract the handoff:** Look for `ARENA COMPLETE` with `CHAMPION=`. Expect `outputs/stage3/stage3_results.json`, `stage3_MCTS_ResNet_weights_r{rnd:02d}.npz` and `stage3_MCTS_ResNet_pool_r{rnd:02d}.npz` under `outputs/stage3/`. After final selection, extract, print and check the handoff:

```bash
RESNET=$(python -B -c 'import json; print("outputs/stage3/" + json.load(open("outputs/stage3/stage3_results.json"))["selected_weights"])')
printf '%s\n' "$RESNET"
test -f "$RESNET"
```

#### 5.5. Stage 4 — export and five verification gates

1. **Working directory and environment:** run the shared setup above; remain in `train/`.
2. **Hardware and GPU selection:** One selected CUDA GPU for GPU gates, plus CPU verification. Neither `--n-workers` nor `--fc-workers` is supported. In a new shell, reconstruct both `$CPU` and `$RESNET` using the extraction blocks above.
3. **Fresh-start command** *(for a separate clean run preserving delivered outputs, replace `outputs/stage4` with `outputs_fresh/stage4`, pass `--out-py ../Team01_fresh.py`, and ensure `$CPU`/`$RESNET` come from `outputs_fresh/`)*:

```bash
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage4_export.py --weights "$RESNET" --cpu-weights "$CPU" --out-dir outputs/stage4 --out-py ../Team01.py > outputs/stage4/stage4.log 2>&1
```

4. **Monitor live progress:**

```bash
tail -f outputs/stage4/stage4.log
```

5. **Resume or restart after interruption:** Single pass: there is no mid-gate resume. Re-run the same command from the beginning to rebuild all three deployment files and repeat all gates. Temporary-file staging and fsync prepare all four outputs before a single installation pass atomically replaces each file, with rollback on catchable replacement exceptions. If hard-killed mid-update, rerunning cleanly repairs the three exported files and audit report. Wait for the new successful audit before delivery. Preserve the log with this exact append command:

```bash
CUDA_VISIBLE_DEVICES=0 python -O -B -u stage4_export.py --weights "$RESNET" --cpu-weights "$CPU" --out-dir outputs/stage4 --out-py ../Team01.py >> outputs/stage4/stage4.log 2>&1
```

6. **Verify completion and extract the handoff:** The required success line is `ALL 5 GATES PASSED: ../Team01.py`. Expect `../Team01.py`, `../Team01_MCTS_ResNet_weights.npz`, `../Team01_PVS_NNUE_weights.npz`, and `outputs/stage4/stage4_audit.json`. Keep the three deployment files adjacent; the audit supplies hashes and gate evidence.

#### Complete CLI flags, defaults, ranges and resume contracts

Every supported CLI flag across the five stage entrypoints is listed below. When `--out-dir` is supplied, stage scripts automatically derive default output file paths inside `--out-dir` unless the corresponding explicit output flag (`--out-npz`, `--out-meta`, `--out-json`) is also passed on the command line (explicit flags take precedence).

| Script | Flag | Default | Valid range / notes and resume contract |
|---|---|---|---|
| `stage1_train_pvs.py` | `--out-dir` | `outputs/stage1` | Output directory for checkpoints, pools and `stage1_results.json`. |
| `stage1_train_pvs.py` | `--n-workers` | `16` | `>= 1`; CPU worker processes for self-play and 120-ms arena. |
| `stage1_train_pvs.py` | `--fc-workers` | `8` | `>= 1`; CPU worker processes for official 60.0-s finals (capped at `min(fc_workers, 6)` per pairing). |
| `stage2_distill.py` | `--weights` | *(required)* | Stage 1 selected CPU `.npz` teacher checkpoint. |
| `stage2_distill.py` | `--out-dir` | *(none)* | Sets default `--out-npz` (`stage2_policy_dataset.npz`) and `--out-meta` (`stage2_distill_meta.json`) when not explicitly overridden. |
| `stage2_distill.py` | `--n-games` | `16000` | `> 0`; total teacher distillation games. |
| `stage2_distill.py` | `--n-workers` | `16` | `> 0`; CPU worker processes. |
| `stage2_distill.py` | `--chunks` | `128` | `> 0`; parallel work chunks. |
| `stage2_distill.py` | `--max-depth` | `8` | Range `[2, 20]`; deterministic teacher search depth. |
| `stage2_distill.py` | `--node-cap` | `280000` | `>= 0`; per-depth node cap (`0` = unlimited; `depth = 1` always uncapped). |
| `stage2_distill.py` | `--uho-window-cp` | `300.0` | Finite and `> 0`; Depth-2 attacker-perspective balanced-opening window in cp. |
| `stage2_distill.py` | `--seed-base` | `810000` | `>= 0`; base RNG seed for openings and chunks. |
| `stage2_distill.py` | `--out-npz` | `outputs/stage2/stage2_policy_dataset.npz` | Must end with `.npz`; distinct from `--out-archive`, `--out-meta`, and `--weights` (overrides `--out-dir`). |
| `stage2_distill.py` | `--out-archive` | `""` (`<out-npz>_games_lossless.npz`) | Must end with `.npz`; distinct from `--out-npz`, `--out-meta`, and `--weights`. |
| `stage2_distill.py` | `--out-meta` | `outputs/stage2/stage2_distill_meta.json` | Distinct from `--out-npz`, `--out-archive`, and `--weights` (overrides `--out-dir`). |
| `stage2_train_resnet.py` | `--data-npz` | `outputs/stage2/stage2_policy_dataset.npz` | Input flat teacher dataset `.npz`; must be distinct from `--out-npz` and `--out-json`. |
| `stage2_train_resnet.py` | `--out-dir` | *(none)* | Sets default `--out-npz` (`stage2_MCTS_ResNet_weights_pretrained.npz`) and `--out-json` (`stage2_MCTS_ResNet_results.json`) when not overridden. |
| `stage2_train_resnet.py` | `--out-npz` | `outputs/stage2/stage2_MCTS_ResNet_weights_pretrained.npz` | Must end with `.npz`; distinct from `--data-npz` and `--out-json` (overrides `--out-dir`). |
| `stage2_train_resnet.py` | `--out-json` | `outputs/stage2/stage2_MCTS_ResNet_results.json` | Distinct from `--data-npz` and `--out-npz` (overrides `--out-dir`). |
| `stage2_train_resnet.py` | `--epochs` | `50` | `> 0`; supervised training epochs. |
| `stage2_train_resnet.py` | `--seed` | `42` | `>= 0`; model initialization and training RNG seed. |
| `stage2_train_resnet.py` | `--split-seed` | `2026` | `>= 0`; D4-grouped 90/10 train/val split RNG seed. |
| `stage3_train_mcts.py` | `--gen0-weights` | *(required)* | Stage 2 pretrained ResNet `.npz` (used directly as Round 0). Must match on resume. |
| `stage3_train_mcts.py` | `--cpu-weights` | *(required)* | Stage 1 selected CPU `.npz` for guards/routing. Full SHA-256 must match on resume. |
| `stage3_train_mcts.py` | `--out-dir` | *(required)* | Output directory for round checkpoints, pools and `stage3_results.json`. |
| `stage3_train_mcts.py` | `--tag-prefix` | `stage3_MCTS_ResNet` | Run label for logs and provenance. Must match on resume. |
| `stage3_train_mcts.py` | `--seed-base` | `3200000` | Base RNG seed for self-play and device-local training. Must match on resume. |
| `stage3_train_mcts.py` | `--inaugural-round` | `0` | Range `[0, max_rounds]`; initial arena champion round (`0` = `--gen0-weights`). Must match on resume. |
| `stage3_train_mcts.py` | `--min-stop-round` | `12` | Range `[inaugural_round, max_rounds]`; earliest round allowed to trigger early stop. Must match saved `arena_rule` on resume. |
| `stage3_train_mcts.py` | `--max-rounds` | `40` | Range `[1, 40]`; hard safety ceiling on total rounds. Must match saved `arena_rule` on resume. |
| `stage3_train_mcts.py` | `--r-min` | `2100.0` | Minimum relative GPU/CPU throughput ratio `R` for routing. Must match on resume. |
| `stage3_train_mcts.py` | `--s-abs-min` | `1500.0` | Minimum absolute GPU `sims/s` floor `S` for routing. Must match on resume. |
| `stage3_train_mcts.py` | `--n-games` | `4096` | `>= 1`; self-play games per round. Must match on resume. |
| `stage3_train_mcts.py` | `--n-sims` | `1024` | `1 <= n_sims <= 1279` (`MAX_N_SP - 1`); simulations per self-play move. Must match on resume. |
| `stage3_train_mcts.py` | `--G` | `256` | `>= 1`; concurrent self-play game slots / GPU batch size. Must match on resume. |
| `stage4_export.py` | `--weights` | *(required)* | Stage 3 selected ResNet `.npz` checkpoint. |
| `stage4_export.py` | `--cpu-weights` | *(required)* | Stage 1 selected CPU `.npz` checkpoint. |
| `stage4_export.py` | `--out-py` | `../Team01.py` | Target standalone player `.py` path (companion `.npz` files are placed beside it using the same stem). |
| `stage4_export.py` | `--out-dir` | *(none)* | Sets default `--out-json` (`<out-dir>/stage4_audit.json`) when `--out-json` is not explicitly passed. |
| `stage4_export.py` | `--out-json` | `outputs/stage4/stage4_audit.json` | Explicit audit report `.json` path (overrides `--out-dir`). |
| `stage4_export.py` | `--r-min` | `2100.0` | Finite, `>= 0`; baked startup/failover relative throughput threshold `MCTS_R_MIN`. |
| `stage4_export.py` | `--s-abs-min` | `1500.0` | Finite, `>= 0`; baked startup/failover absolute simulation-rate floor `MCTS_S_ABS_MIN`. |

#### Relocate or rename the submission and resume

Stop the running process before moving files. Move or rename the **entire `Bifrost-RL/` folder together**, preserving `train/outputs/` and every stage's results, checkpoints and replay pools. Keep all relative paths intact, including references to adjacent stages. At the destination, ensure the official `Tablut.py` remains in one of the three supported locations. Activate `jc4004_eval`, enter the relocated submission's `train/`, reconstruct `$CPU` (and `$RESNET` when required) with the extraction blocks, then re-run the appropriate command with `>>`. Saved artifact paths resolve relative to their results directory, so the enclosing folder's new name or absolute path does not invalidate checkpoint hashes. Retain the same inputs and training settings. Do not move only one stage folder or discard older pools.

<a id="local-matches-and-packaging"></a>
### Local matches and packaging

Local matches below invoke the unmodified official `Tablut` class directly; its demonstration main block hardcodes example players, so running that file alone would not select the exported player. These zero-edit commands find the official rules in any of the three supported locations. Run from `train/` after export. Each runs two games with sides exchanged. Initialization happens before `play`, matching the untimed initialization requirement.

GPU-visible mode uses automatic throughput routing; a sufficiently fast visible GPU activates ResNet-MCTS:

```bash
python -O -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))
rules = next(p for p in (Path("."), Path(".."), Path("../..")) if (p / "Tablut.py").is_file())
sys.path.insert(0, str(rules.resolve()))
from Tablut import Tablut
from Team01 import Player
Tablut().play(Player(), Player(force_cpu=True))
Tablut().play(Player(force_cpu=True), Player())
PY
```

Pure CPU mode hides CUDA, so zero-argument `Player()` automatically selects PVS-NNUE. You can also pass `Player(force_cpu=True)` explicitly:

```bash
CUDA_VISIBLE_DEVICES="" python -O -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))
rules = next(p for p in (Path("."), Path(".."), Path("../..")) if (p / "Tablut.py").is_file())
sys.path.insert(0, str(rules.resolve()))
from Tablut import Tablut
from Team01 import Player
Tablut().play(Player(), Player())
Tablut().play(Player(), Player())
PY
```

To compare any two compatible historical checkpoints directly with `Team01.Player` (without re-exporting), pass `weights_path` for the CPU PVS-NNUE archive and `resnet_weights_path` for the ResNet archive. For example, to play two side-swapped official-rule games comparing delivered Stage 3 `r10` versus `r11` sharing Stage 1 `gen13` CPU weights, run from `train/`:

```bash
python -O -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))
rules = next(p for p in (Path("."), Path(".."), Path("../..")) if (p / "Tablut.py").is_file())
sys.path.insert(0, str(rules.resolve()))
from Tablut import Tablut
from Team01 import Player
cpu = "outputs/stage1/stage1_PVS_NNUE_weights_gen13.npz"
a = Player(weights_path=cpu, resnet_weights_path="outputs/stage3/stage3_MCTS_ResNet_weights_r10.npz")
b = Player(weights_path=cpu, resnet_weights_path="outputs/stage3/stage3_MCTS_ResNet_weights_r11.npz")
Tablut().play(a, b)
Tablut().play(b, a)
PY
```

For an optional interactive human-vs-AI match against `Team00`, also place the organizer's `Team00.py` in `train/`, its parent (`..`), or its grandparent (`../..`), and keep terminal stdin open:
`PYTHONPATH=.:..:../.. python -O -B -c 'from Tablut import Tablut; from Team01 import Player; from Team00 import Player as Human; Tablut().play(Player(), Human())'`


To package the training directory, run the exact zip command from a parent directory that contains `train/`. From the current `train/` directory, the subshell below creates a temporary staging parent inside the submission directory, places the zip at `train.zip`, and removes the staging copy:

```bash
(
    set -euo pipefail
    cd ..
    trap 'rm -rf .train_package' EXIT
    rm -rf train.zip .train_package
    mkdir -p .train_package
    cp -a train .train_package/train
    if (cd .train_package && zip -r ../train.zip train/) && unzip -tq train.zip; then
        :
    else
        status=$?
        rm -f train.zip
        exit "$status"
    fi
)
```

Removing any previous `train.zip` and `.train_package` first prevents retaining deleted files or nesting a second `train/` directory after an interrupted run. The core packaging command is `zip -r ../train.zip train/`. Include the training sources and desired reproduction artifacts; prepare the final report with the actual completed experiment and audit results before uploading.


## 6. Troubleshooting and common pitfalls

| Symptom or pitfall | Concrete remedy |
|---|---|
| Slow Stage 3 self-play with high CPU and low GPU utilization after overriding `NUMBA_NUM_THREADS` too high on a shared host without TBB | Unset it to use the built-in `min(8, max(1, cpu_count // 2))` default, or set it within free physical cores and <= host CPU count; fixed-`n_sims` self-play results are mathematically unchanged. |
| Timed CPU/GPU evaluation distortion under shared-host load or high `--n-workers` / `--fc-workers` | Fixed-node/fixed-sim training data (`Stage 1/2a/3`) is mathematically invariant to host load, but timed matches (`120 ms` / `60.0 s` / Gate 5) are distorted by GPU sharing or CPU core oversubscription. Keep `--n-workers` and `--fc-workers` within physical core counts on smaller machines (lowering workers only slows Stage 1 wall time, not training quality), reuse initialized/warmed `Player` instances per worker, and run timed GPU benchmarks on an uncontended GPU. |
| `Tablut.py` not found or `from Tablut import Tablut` fails | Keep the unmodified official file in `train/`, its parent, or its grandparent. Run stage commands from `train/`. For the ten-line replay snippet, use `PYTHONPATH=.:..:../..` to import the rules automatically from all three supported locations (`train/`, `..`, and `../..`). The local match blocks discover all three supported locations. |
| UTF-16 `requirements.txt` decoding error | Use Section 4's exact UTF-16 decoding/install block from the directory containing the organizer's file. Activate `jc4004_eval` and retain the three explicit CUDA PyTorch wheel pins. |
| CUDA not visible or GPU index 0 busy | Run `nvidia-smi`, select a free physical index, and replace `CUDA_VISIBLE_DEVICES=0` accordingly. Run the PyTorch visibility check in the activated environment. Empty visibility intentionally hides CUDA for Stages 1 and 2a; Stages 2b, 3 and full Stage 4 verification need CUDA. |
| Resuming with `>` erases earlier log output | Use `>>`, as in each continuation command. Logs append; saved JSON and artifacts determine resume behavior. |
| Resume fails after moving only one stage folder | Restore the entire enclosing submission and `outputs/` tree, including adjacent-stage inputs, JSON, checkpoints and pools. Follow the relocation instructions and reconstruct shell variables at the new path. |
| Renamed `Team01.py` cannot find companion weights | Rename both companion `.npz` files to the same new player stem and keep all three adjacent; use the `Team05` example in Section 3. Lookup follows `__file__`, not the shell working directory. |
| `Team01.pdf` versus `Report01.pdf` upload naming | They refer to the same final report. Use the name required by the specific submission destination; the upload instructions and PDF specification differ. Check that destination before upload. |
| A weight file exists but no completion marker appears | Check the process exit status and the stage-specific success line above. A checkpoint or older export alone does not establish completed selection or verification. Continue Stages 1/3, or restart the single-pass step as documented. |
