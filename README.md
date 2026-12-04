<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bennufork_logo_dark.png">
    <img src="assets/bennufork_logo.png" alt="BennuFork" width="560">
  </picture>
</p>

<h3 align="center">Scaling Agent Forks at Development Time for LLM-Free Robot Policies</h3>

<p align="center">
  <a href="https://embodion.github.io/BennuFork/"><img src="https://img.shields.io/badge/Project-Page-2A78D6?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv (coming soon)">
  <img src="https://img.shields.io/badge/RoboDojo-86.4%20%2F%2081.0%25-1BAF7A?style=for-the-badge" alt="RoboDojo 86.4 / 81.0%">
  <img src="https://img.shields.io/badge/LLM%20calls%20at%20inference-0-EB6834?style=for-the-badge" alt="0 LLM calls at inference">
</p>

<p align="center">
  Zheng Sun<sup>*</sup> &nbsp; Ge Wang<sup>*</sup> &nbsp; Mingkai Jia<sup>*</sup> &nbsp; Ziyue Zhu<sup>*†</sup> &nbsp;
  Rui Zhang &nbsp; Qiang He &nbsp; Zhiqi Xiao &nbsp; Yi Zhong &nbsp; Quanxing Pan &nbsp; Ye Tian &nbsp; Lin Shao<sup>‡</sup>
  <br>
  <sub><sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Project leader &nbsp; <sup>‡</sup>Corresponding author</sub>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roboscience_dark.png">
    <img src="assets/roboscience.png" alt="RoboScience" width="170">
  </picture>
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="Sprout-and-Graft in four panels" width="100%">
</p>

**BennuFork** spends compute at development time instead of at inference. Coding agents write the robot controllers,
and we scale the effort on each task by **forking** parallel agent sessions; a fork is grafted back only if it clears a
paired gate fixed before the round begins. What ships is plain code: a robot policy that makes **no LLM or VLM call at
inference** and covers all 54 RoboDojo task variants. This repository contains the released policy as an
[XPolicyLab](https://github.com/RoboDojo) adapter.

## Highlights

- **Zero LLM / VLM calls at inference.** Every episode runs frozen closed-loop programs that read only the official
  observation (three RGB cameras, robot state, instruction), plus local perception models.
- **Sprout-and-Graft.** When a task line stalls, fresh agent sessions (*sprouts*) are forked from its frozen code with
  different briefs and told to treat the old conclusions as hypotheses. Over twelve rounds, 147 sprouts ran and 31 were
  grafted.
- **Strong RoboDojo results.** On the public seed-2 layouts under the official protocol, BennuFork reaches a score of
  **86.4** and a success rate of **81.0%** across 54 task variants, above the best official leaderboard entry (74.2 / 68.9%).
- **Real2Sim2Real.** The same loop transfers to a physical dual-arm robot: agents iterate in a simulator rebuilt from one
  demonstration of the real scene, and the frozen controllers run on the real arms.

## Method

<p align="center">
  <img src="assets/method.jpg" alt="Sprout-and-Graft on a RoboDojo task" width="100%">
</p>

Each task is owned by a long-running **trunk** session that takes it from the success check to a frozen,
observation-only controller. When the trunk stalls, a coordinator **sprouts** fresh sessions on copies of the frozen code.
Each sprout freezes one candidate, which is **grafted** back only if it beats the trunk on reserved layouts it never saw,
under a rule written before the round began, without breaking a layout that used to work.

<p align="center">
  <img src="assets/r2s.jpg" alt="Real2Sim2Real" width="100%">
</p>

**Real2Sim2Real.** One hand-guided demonstration on the real rig is rebuilt into a checked simulation world; agents
iterate under the real robot's limits and are adopted only on perturbed held-out layouts; the frozen controller runs on
the real arms, and real failures become new simulator conditions.

## Results

| | Generalization | Precision | Long-horizon | Memory | Open | **Score** | **SR (%)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q0-Preview (best official entry) | 64.0 | 65.3 | 69.8 | 93.7 | 78.2 | 74.2 | 68.9 |
| GO-3 Nano Preview | 36.5 | 78.7 | 68.2 | 64.5 | 61.7 | 61.9 | 56.4 |
| PyRUA-Lean | 48.3 | 44.8 | 54.3 | 68.4 | 60.6 | 55.3 | 50.4 |
| **BennuFork (ours)**<sup>†</sup> | **75.9** | **91.2** | **83.2** | 93.6 | **87.9** | **86.4** | **81.0** |

<sub>Score per capability group; official entries retrieved 2026-11-03. <sup>†</sup>Self-test on the public seed-2 layouts with
the official protocol (2,100 episodes), not an official evaluation. Every other entry runs a large model at test time;
BennuFork does not.</sub>

<p align="center">
  <img src="assets/glance.jpg" alt="BennuFork at a glance" width="100%">
</p>

## Real robot

<p align="center">
  <a href="https://embodion.github.io/BennuFork/#real"><img src="assets/real_robot.jpg" alt="Real-robot rollouts" width="100%"></a>
</p>

Frozen controllers on an ARX dual-arm robot. Videos of all tasks, real and simulated, are on the
[project page](https://embodion.github.io/BennuFork/).

## Getting started

BennuFork is a single fixed agent over a library of closed-loop manipulation programs ("skills") written and refined by a
recursive self-improvement loop: coding agents iterated on the programs with simulator feedback during development; they
are frozen here. At the first observation of every episode the agent reads the instruction and the head RGB image,
selects one capability from its capability memory, and runs that program until reset. The programs perceive the scene
only through the official `arx_x5` observation (three RGB cameras, robot state, instruction) plus local perception models
(a fine-tuned multi-view metric depth model, SAM 2.1, SAM 3). No external API or remote model is called at inference time.
Eval-only (no trained policy network). Supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5`,
`action_type=ee`, all 54 task variants (42 base + 12 `_random`).

The released policy is a single XPolicyLab adapter, [`policy/BennuFork/`](policy/BennuFork/). Its
[README](policy/BennuFork/README.md) covers installation, model assets, evaluation and configuration; the submission
description with test evidence is [`policy/BennuFork/SUBMISSION.md`](policy/BennuFork/SUBMISSION.md).
Eval-only (no trained policy network). Supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=ee`, all 54
task variants (42 base + 12 `_random`).

### Quick start for evaluators

Requirements: a RoboDojo workspace installed with RoboDojo's `scripts/install.sh` (conda env `RoboDojo`, `conda` on
`PATH`), RoboDojo assets current (`scripts/init_assets.sh`; some seed-2 layouts use objects added after the first asset
release, and `Eval_Layout/.../2` must be present), NVIDIA driver >= 580, network access to PyPI, download.pytorch.org, ModelScope and dl.fbaipublicfiles.com. Per evaluation running at the
same time: about 27 GB GPU memory on the policy side (worst case; typically 17-24 GB) plus 10-12 GB for the Isaac Sim client.
Give each evaluation a GPU with that much memory reserved for it: if other jobs fill the card mid-episode, a program can
fail to start its perception workers (CUDA out of memory) and score 0 on that episode.

```bash
# 1. put the adapter into the workspace
cp -r policy/BennuFork <RoboDojo>/XPolicyLab/policy/BennuFork
cd <RoboDojo>/XPolicyLab/policy/BennuFork

# 2. interpreters (~25 GB, pinned requirements) and perception weights (~9.4 GB, sha256-verified)
bash install.sh
python3 download_assets.py
envs/policy/bin/python tools_check_install.py --assets

# 3. evaluation shell: the client reads deploy.yml with the RoboDojo interpreter, and Isaac Sim must not stop at its
#    EULA prompt in a non-interactive run
conda activate RoboDojo
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y

# 4. one task
bash eval.sh RoboDojo stack_bowls bennufork_v1 arx_x5 ee 2 0 0 $PWD/envs/policy RoboDojo
```

Full leaderboard run, per task and seed with the standard RoboDojo entry, then the official summary:

```bash
cd <RoboDojo>
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/BennuFork --task <task> --ckpt bennufork_v1 \
  --policy-env $PWD/XPolicyLab/policy/BennuFork/envs/policy --seed <seed> --policy-gpu <id> --env-gpu <id> --eval-env RoboDojo
bash scripts/robodojo.sh summarize
```

Every policy server serves one environment (`eval_batch: false`) and
starts its own perception services on free local ports, so several tasks can be evaluated on one machine in parallel
(one evaluation per GPU in our runs). An episode takes about 3-17 min depending on the task.

### Notes

- Assets: some seed-2 layouts use objects added to the RoboDojo assets after their first release; the local `Assets/`
  must match the current RoboDojo asset repository (`scripts/init_assets.sh`), otherwise those scenes fail at creation.
- `install.sh` builds `envs/sam2_probe` as a venv over the RoboDojo env; pip may report a `portalocker` version
  mismatch with `isaacsim-core` there. It is harmless: that venv runs only SAM 2.1 workers.
- Links in `policy/BennuFork/README.md` to `../../README.md` point to XPolicyLab's root README once the adapter sits in
  `XPolicyLab/policy/` (they do not resolve inside this repository).
- Episodes the PhysX monitor marks unstable are not counted by the official client (they appear as `Unstable nums`).
- Weights: rd_depth ft7 (ModelScope `zzyroboscience/bennufork-rd-depth-ft7`, CC BY-NC 4.0), SAM 2.1
  (dl.fbaipublicfiles.com, Apache-2.0), SAM 3 (ModelScope `facebook/sam3`, SAM License). Non-commercial use.

### Full results (self-test, seed-2 public layouts)

Official protocol: the first 50 layouts of every standalone task and the first 25 standard + 25 `_random` layouts of every
generalization task (2100 episodes, one episode per layout) through the standard `eval.sh`, aggregated with RoboDojo's
`scripts/internal/summarize_result.py` (the script behind `bash scripts/robodojo.sh summarize`). Layouts abandoned by the
PhysX monitor were replaced by the next layouts in order, as the official seed manager does. No external API is used.

| | Avg | Generalization | Precision | Long-Horizon | Memory | Open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SR (%) | **80.97** | 71.17 | 89.75 | 68.00 | 92.67 | 83.25 |
| Score | **86.35** | 75.87 | 91.21 | 83.21 | 93.57 | 87.88 |

Agent-track average (Generalization, Precision, Long-Horizon, Memory; Open not included): SR 80.40 %, score 85.96.

<details>
<summary>Per task (SR % / score)</summary>

| dimension | task | SR (%) | score |
| --- | --- | ---: | ---: |
| Generalization | stack_bowls | 94 | 94.60 |
| Generalization | push_T | 90 | 90.00 |
| Generalization | pack_objects_into_box | 46 | 64.80 |
| Generalization | fold_clothes | 86 | 88.40 |
| Generalization | hang_mugs | 40 | 56.60 |
| Generalization | sweep_blocks | 14 | 14.00 |
| Generalization | pour_liquid_into_cup | 90 | 90.00 |
| Generalization | make_toast | 76 | 80.00 |
| Generalization | arrange_largest_number | 86 | 91.30 |
| Generalization | sort_nesting_dolls_by_size | 74 | 74.00 |
| Generalization | store_laptop_and_headphones | 68 | 75.20 |
| Generalization | stack_blocks | 90 | 91.50 |
| Precision | fasten_screws | 98 | 99.00 |
| Precision | plug_in_charger | 94 | 94.00 |
| Precision | insert_tubes | 90 | 93.60 |
| Precision | pour_balls_into_vase | 90 | 90.00 |
| Precision | play_Xylophone | 96 | 96.00 |
| Precision | deposit_coin | 88 | 88.80 |
| Precision | insert_key | 82 | 84.70 |
| Precision | build_tower | 80 | 83.60 |
| Long-Horizon | fill_pen_holder | 44 | 64.80 |
| Long-Horizon | classify_objects | 90 | 93.50 |
| Long-Horizon | put_bottles_into_dustbin | 80 | 86.80 |
| Long-Horizon | play_tic_tac_toe | 88 | 97.00 |
| Long-Horizon | fill_egg_holder | 40 | 61.30 |
| Long-Horizon | organize_table | 30 | 76.50 |
| Long-Horizon | make_kong | 100 | 100.00 |
| Long-Horizon | play_stacking_toy | 72 | 85.80 |
| Memory | cover_blocks | 100 | 100.00 |
| Memory | match_and_pick_from_conveyor | 90 | 90.00 |
| Memory | swap_blocks | 98 | 98.00 |
| Memory | swap_T | 92 | 92.00 |
| Memory | press_by_number | 100 | 100.00 |
| Memory | imitate_sorting_sequence | 76 | 81.40 |
| Open | align_blocks | 98 | 98.00 |
| Open | general_pickup | 78 | 78.00 |
| Open | solve_equation | 86 | 86.00 |
| Open | stack_blocks_by_language | 98 | 98.40 |
| Open | classify_objects_by_language | 80 | 85.60 |
| Open | pick_from_conveyor_by_image | 70 | 70.00 |
| Open | store_tools_in_toolbox | 56 | 87.00 |
| Open | pour_by_language | 100 | 100.00 |

</details>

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

## Repository layout

```text
README.md                        this page
assets/                          figures and logos used by this page
policy/BennuFork/                the XPolicyLab adapter (copy into XPolicyLab/policy/)
  README.md                      install / model assets / evaluation / configuration / notes
  SUBMISSION.md                  submission description and test evidence
  model.py selector.py services.py skill_proc.py    the agent
  configs/                       capability memory, perception services
  skills/                        the program library (one directory per capability)
  services_pinned/ vendor/       perception services, vendored model code
  install.sh download_assets.py  environments and weights
  eval.sh deploy.py deploy.yml setup_eval_*.sh       standard XPolicyLab entry points
```

## Citation

```bibtex
@techreport{bennufork2026,
  title       = {BennuFork: Scaling Agent Forks at Development Time for LLM-Free Robot Policies},
  author      = {Sun, Zheng and Wang, Ge and Jia, Mingkai and Zhu, Ziyue and Zhang, Rui and He, Qiang and
                 Xiao, Zhiqi and Zhong, Yi and Pan, Quanxing and Tian, Ye and Shao, Lin},
  institution = {RoboScience},
  year        = {2026}
}
```

The arXiv version is coming soon; this entry will be updated with the arXiv identifier.
