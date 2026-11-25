[policy] BennuFork: add RoboDojo adapter

## Policy
- Name / paper / upstream repo: BennuFork (team Roboscience) — an agent over a library of closed-loop manipulation
  programs produced by a recursive self-improvement loop. Paper: released within 3 days of the leaderboard listing;
  code is this directory.
- Supported: bench_name=RoboDojo, env_cfg_type=arx_x5, action_type=ee (all 54 task variants: 42 base + 12 `_random`)
- Training support: eval-only (the skill library is code, no network is trained for the policy). The
  self-improvement harness, prompts and iteration logs are released within 3 days of the leaderboard listing.

How it works: one fixed agent for every task. At the first observation of an episode it scores the instruction against
the object/action cues of each capability in `configs/capability_memory.json` (plus a clean/cluttered workspace test on
the head image when two programs perform the same activity under different scene conditions), selects one program,
and keeps it until reset. `task_name`, `seed` and other benchmark identifiers are removed from the configuration before
the agent sees it. Programs perceive only the official observation (3 RGB cameras, robot state, instruction) plus local
models: a fine-tuned multi-view metric depth model (rd_depth ft7) and SAM 2.1 / SAM 3;
no external API or remote model is called at inference time.

Perception data: programs observe only the official camera images and robot state. They use no official object mesh,
layout file, asset metadata or instance list at run time (static import closure of every entry module plus strace audits
of the released package); the garment-folding programs locate the garment with SAM 3 text prompts and model-depth
geometry only. Offline development and asset-export code is not part of the release.

## Components
- [x] install.sh (pinned requirements per interpreter; RoboDojo env from RoboDojo's own installer)
- [x] model.py (+ __init__.py)
- [x] images: model.py never decodes; remaining grep hits judged in the policy README (vendored process_data.py, SAM /
      depth service payloads, debug frame writes)
- [x] deploy.yml (standard key set, protocol: ws, policy_name: BennuFork)
- [x] deploy.py aligned with demo_policy (unchanged)
- [x] eval.sh + setup_eval_policy_server.sh + setup_eval_env_client.sh (demo_policy versions)
- [ ] process_data.sh / train.sh — eval-only, declared above
- [x] policy README with install / data / train / eval commands

## Testing
- [x] bash -n + py_compile pass
- [x] decode/encode grep: judged in README (no XPolicyLab trajectory data is decoded by the policy)
- [x] EVAL_ENV_TYPE=debug closed loop passes, plain and with DEBUG_OBS_ENCODED=1 (log tail below; the debug
      instruction matches no capability, so the agent holds still and logs `no_skill_hold`)
- [x] Simulator eval (arx_x5, ft7 model depth, official `eval.sh` entry, released package):
  - **Self-test on the public seed-2 layouts, official protocol: Avg SR 80.97% / Avg Score 86.35** (Agent-track average
    without Open: SR 80.40% / score 85.96) — first 50 layouts of every standalone task, first 25 standard + 25 `_random`
    layouts of every generalization task (2100 episodes, one episode per layout), aggregated with
    `scripts/internal/summarize_result.py`; layouts abandoned by the PhysX monitor replaced by the next ones in order, as
    the seed manager does; no external API.
    | group | SR | Score |
    | --- | ---: | ---: |
    | Generalization | 71.17 | 75.87 |
    | Precision | 89.75 | 91.21 |
    | Long-Horizon | 68.00 | 83.21 |
    | Memory | 92.67 | 93.57 |
    | Open | 83.25 | 87.88 |
  - Seed-2 public layouts were also seen during development of some programs, so this is not a held-out number;
    per-task results are in the policy README ("Results").

<details>
<summary>Complete <code>summarize_result.py</code> output (seed 2)</summary>

# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BennuFork | 33.3% † (42/126) | 71.17 ±0.00 | 75.87 ±0.00 | 89.75 ±0.00 | 91.21 ±0.00 | 68.00 ±0.00 | 83.21 ±0.00 | 92.67 ±0.00 | 93.57 ±0.00 | 83.25 ±0.00 | 87.88 ±0.00 | 80.97 ±0.00 | 86.35 ±0.00 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BennuFork | 74.00 ±0.00 | 78.43 ±0.00 | 68.33 ±0.00 | 73.30 ±0.00 | -5.67 | -5.13 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### BennuFork

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> |  |  |  |  | 96 | 96.60 |  |  |
| <nobr>stack_bowls_random</nobr> |  |  |  |  | 92 | 92.60 |  |  |
| <nobr>push_T</nobr> |  |  |  |  | 96 | 96.00 |  |  |
| <nobr>push_T_random</nobr> |  |  |  |  | 84 | 84.00 |  |  |
| <nobr>pack_objects_into_box</nobr> |  |  |  |  | 44 | 64.40 |  |  |
| <nobr>pack_objects_into_box_random</nobr> |  |  |  |  | 48 | 65.20 |  |  |
| <nobr>fold_clothes</nobr> |  |  |  |  | 84 | 87.20 |  |  |
| <nobr>fold_clothes_random</nobr> |  |  |  |  | 88 | 89.60 |  |  |
| <nobr>hang_mugs</nobr> |  |  |  |  | 48 | 63.20 |  |  |
| <nobr>hang_mugs_random</nobr> |  |  |  |  | 32 | 50.00 |  |  |
| <nobr>sweep_blocks</nobr> |  |  |  |  | 20 | 20.00 |  |  |
| <nobr>sweep_blocks_random</nobr> |  |  |  |  | 8 | 8.00 |  |  |
| <nobr>pour_liquid_into_cup</nobr> |  |  |  |  | 92 | 92.00 |  |  |
| <nobr>pour_liquid_into_cup_random</nobr> |  |  |  |  | 88 | 88.00 |  |  |
| <nobr>make_toast</nobr> |  |  |  |  | 72 | 76.00 |  |  |
| <nobr>make_toast_random</nobr> |  |  |  |  | 80 | 84.00 |  |  |
| <nobr>arrange_largest_number</nobr> |  |  |  |  | 96 | 97.60 |  |  |
| <nobr>arrange_largest_number_random</nobr> |  |  |  |  | 76 | 85.00 |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> |  |  |  |  | 80 | 80.00 |  |  |
| <nobr>sort_nesting_dolls_by_size_random</nobr> |  |  |  |  | 68 | 68.00 |  |  |
| <nobr>store_laptop_and_headphones</nobr> |  |  |  |  | 72 | 78.40 |  |  |
| <nobr>store_laptop_and_headphones_random</nobr> |  |  |  |  | 64 | 72.00 |  |  |
| <nobr>stack_blocks</nobr> |  |  |  |  | 88 | 89.80 |  |  |
| <nobr>stack_blocks_random</nobr> |  |  |  |  | 92 | 93.20 |  |  |
| **Avg Standard** |  |  |  |  | 74.0 | 78.43 | 74 ±0 | 78.43 ±0.00 |
| **Avg Random** |  |  |  |  | 68.3 | 73.30 | 68 ±0 | 73.30 ±0.00 |

## BennuFork

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> |  |  |  |  | 98 | 98.00 |  |  |
| <nobr>arrange_largest_number</nobr> |  |  |  |  | 86 | 91.30 |  |  |
| <nobr>build_tower</nobr> |  |  |  |  | 80 | 83.60 |  |  |
| <nobr>classify_objects</nobr> |  |  |  |  | 90 | 93.50 |  |  |
| <nobr>classify_objects_by_language</nobr> |  |  |  |  | 80 | 85.60 |  |  |
| <nobr>cover_blocks</nobr> |  |  |  |  | 100 | 100.00 |  |  |
| <nobr>deposit_coin</nobr> |  |  |  |  | 88 | 88.80 |  |  |
| <nobr>fasten_screws</nobr> |  |  |  |  | 98 | 99.00 |  |  |
| <nobr>fill_egg_holder</nobr> |  |  |  |  | 40 | 61.30 |  |  |
| <nobr>fill_pen_holder</nobr> |  |  |  |  | 44 | 64.80 |  |  |
| <nobr>fold_clothes</nobr> |  |  |  |  | 86 | 88.40 |  |  |
| <nobr>general_pickup</nobr> |  |  |  |  | 78 | 78.00 |  |  |
| <nobr>hang_mugs</nobr> |  |  |  |  | 40 | 56.60 |  |  |
| <nobr>imitate_sorting_sequence</nobr> |  |  |  |  | 76 | 81.40 |  |  |
| <nobr>insert_key</nobr> |  |  |  |  | 82 | 84.70 |  |  |
| <nobr>insert_tubes</nobr> |  |  |  |  | 90 | 93.60 |  |  |
| <nobr>make_kong</nobr> |  |  |  |  | 100 | 100.00 |  |  |
| <nobr>make_toast</nobr> |  |  |  |  | 76 | 80.00 |  |  |
| <nobr>match_and_pick_from_conveyor</nobr> |  |  |  |  | 90 | 90.00 |  |  |
| <nobr>organize_table</nobr> |  |  |  |  | 30 | 76.50 |  |  |
| <nobr>pack_objects_into_box</nobr> |  |  |  |  | 46 | 64.80 |  |  |
| <nobr>pick_from_conveyor_by_image</nobr> |  |  |  |  | 70 | 70.00 |  |  |
| <nobr>play_Xylophone</nobr> |  |  |  |  | 96 | 96.00 |  |  |
| <nobr>play_stacking_toy</nobr> |  |  |  |  | 72 | 85.80 |  |  |
| <nobr>play_tic_tac_toe</nobr> |  |  |  |  | 88 | 97.00 |  |  |
| <nobr>plug_in_charger</nobr> |  |  |  |  | 94 | 94.00 |  |  |
| <nobr>pour_balls_into_vase</nobr> |  |  |  |  | 90 | 90.00 |  |  |
| <nobr>pour_by_language</nobr> |  |  |  |  | 100 | 100.00 |  |  |
| <nobr>pour_liquid_into_cup</nobr> |  |  |  |  | 90 | 90.00 |  |  |
| <nobr>press_by_number</nobr> |  |  |  |  | 100 | 100.00 |  |  |
| <nobr>push_T</nobr> |  |  |  |  | 90 | 90.00 |  |  |
| <nobr>put_bottles_into_dustbin</nobr> |  |  |  |  | 80 | 86.80 |  |  |
| <nobr>solve_equation</nobr> |  |  |  |  | 86 | 86.00 |  |  |
| <nobr>sort_nesting_dolls_by_size</nobr> |  |  |  |  | 74 | 74.00 |  |  |
| <nobr>stack_blocks</nobr> |  |  |  |  | 90 | 91.50 |  |  |
| <nobr>stack_blocks_by_language</nobr> |  |  |  |  | 98 | 98.40 |  |  |
| <nobr>stack_bowls</nobr> |  |  |  |  | 94 | 94.60 |  |  |
| <nobr>store_laptop_and_headphones</nobr> |  |  |  |  | 68 | 75.20 |  |  |
| <nobr>store_tools_in_toolbox</nobr> |  |  |  |  | 56 | 87.00 |  |  |
| <nobr>swap_T</nobr> |  |  |  |  | 92 | 92.00 |  |  |
| <nobr>swap_blocks</nobr> |  |  |  |  | 98 | 98.00 |  |  |
| <nobr>sweep_blocks</nobr> |  |  |  |  | 14 | 14.00 |  |  |
| **Avg (per seed)** |  |  |  |  | 79.5 | 85.00 | 79 ±0 | 85.00 ±0.00 |

</details>
  - Release smoke test: all 54 variants run to completion through the released package (1 episode each).
- [x] Clean-machine install: fresh Linux user without access to development storage, from this commit:
      `install.sh` (all 7 interpreters) + `download_assets.py` (every weight from its public source, sha256-verified),
      debug loop (plain + encoded), then simulator episodes end to end (stack_bowls 1/1, swap_T 1/1, insert_tubes 1/1).

```text
[TestEnv] Action Step: 19 / 20 (step_limit)
[TestEnv] Check Episode End: True
[TestEnv] Check Episode End: True
[TestEnv] Episode finished
[MAIN] eval finished
[MAIN] kill server 3047075
```

## Checkpoint (required for leaderboard evaluation)
No policy checkpoint (programs are code). Perception weights are fetched and sha256-verified by
`policy/BennuFork/download_assets.py`:
- rd_depth ft7 (5.4 GB, sha256 3d9b442e…): https://modelscope.cn/models/zzyroboscience/bennufork-rd-depth-ft7 (CC BY-NC 4.0)
- SAM 2.1 small / base+: dl.fbaipublicfiles.com (Apache-2.0)
- SAM 3: ModelScope facebook/sam3 (SAM License)

```bash
cd XPolicyLab/policy/BennuFork
bash install.sh
python3 download_assets.py
bash eval.sh RoboDojo stack_bowls bennufork_v1 arx_x5 ee 0 0 0 $PWD/envs/policy RoboDojo
```

## Limitations / notes
- Non-commercial: the depth weights are a derivative of Depth Anything 3 Giant (CC BY-NC 4.0); SAM 3 under the SAM License.
- Programs are specialized to their activity (as in PhysicalRSI). Some development steps used privileged simulator
  state offline (reference runs to calibrate constants); the release contains no privileged code path (README, Notes).
- Peak GPU memory of the policy side ≈ 27 GB per server (worst case), plus ≈ 10–12 GB for the Isaac client.
- One environment per server (`eval_batch: false`).
