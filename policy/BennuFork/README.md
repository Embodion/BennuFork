# BennuFork

**Contributor:** Roboscience | **Paper:** released within 3 days of the leaderboard listing | **arXiv:** TBD | **Original code:** this directory

BennuFork is a single fixed agent over a library of closed-loop manipulation programs ("skills"). The programs were
written and refined by a recursive self-improvement loop: coding agents iterated on them with simulator feedback
during development; they are frozen here. At the first observation of every episode the agent reads the
natural-language instruction and the head RGB image, selects one capability from its capability memory
(`configs/capability_memory.json`, `selector.py`), and keeps that program until reset. The programs perceive the scene
only through the official `arx_x5` observation (three RGB cameras, robot state, instruction) and three local perception
models: a fine-tuned multi-view metric depth model (rd_depth ft7, code vendored in `vendor/rd_depth`), SAM 2.1 and
SAM 3. The agent makes no call to any external API or remote model at inference time. Supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=ee`,
all 54 task variants (42 base + 12 `_random`).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Requires the RoboDojo workspace installed by RoboDojo's `scripts/install.sh` (conda env `RoboDojo`; set
`ROBODOJO_ENV`, or `ROBODOJO_ENV_PREFIX` to its path, if yours differs), an NVIDIA driver >= 580, and network access to
a PyPI index (`PIP_INDEX_URL` is honoured), download.pytorch.org, ModelScope and dl.fbaipublicfiles.com. The SAM 3
source (`vendor/sam3`, facebookresearch/sam3 @ 0570b3a5) and the rd_depth / Depth Anything 3 code (`vendor/rd_depth`)
are vendored.

```bash
cd XPolicyLab/policy/BennuFork
bash install.sh                 # interpreters under envs/ (pinned: requirements/*.txt), ~25 GB; envs/ may be a symlink
python3 download_assets.py      # model weights under assets/ (sha256-verified), ~9.4 GB; assets/ may be a symlink
envs/policy/bin/python tools_check_install.py --assets
```

`install.sh` creates one interpreter per runtime the programs were developed and evaluated with (the agent never
imports program code; each program runs in its own process):

| env | python | used by |
| --- | --- | --- |
| `envs/policy` | 3.11 (numpy, opencv, msgpack, websockets; no torch) | the policy server (pass it as `<policy_env>`) and most single-task programs |
| `envs/skill311` | 3.11 | board, button and block programs |
| `envs/sim` | symlink to the RoboDojo conda env (torch 2.7, cuRobo) | multi-step object programs, SAM 2.1 service |
| `envs/sam2_probe` | venv over `envs/sim` + iopath, portalocker | SAM 2.1 workers of four programs |
| `envs/sam3` | 3.12, torch 2.10 cu126, `sam3` @ 0570b3a5 | SAM 3 workers |
| `envs/depth` | venv over `envs/sam3` + Depth Anything 3 dependencies | rd_depth ft7 service |
| `envs/sam3_service` | 3.12, torch 2.7.1 cu126 | SAM 3 HTTP service |

The digit templates of the stacking programs need the system font DejaVuSans (`apt-get install fonts-dejavu-core`).

## Data Processing

Not applicable: eval-only submission. The skills are programs; the only learned components are the perception models
listed under Model Assets.

## Training

Not supported (`process_data.sh` / `train.sh` omitted, eval-only). The program library is the output of the
self-improvement loop; the loop itself (development harness, coding-agent prompts, iteration logs) is released within
3 days of the leaderboard listing, together with the paper. The depth fine-tune is released as a model asset.

## Evaluation

```bash
cd XPolicyLab/policy/BennuFork
bash eval.sh RoboDojo <task_name> bennufork_v1 arx_x5 ee <seed> <policy_gpu_id> <env_gpu_id> \
  $PWD/envs/policy <eval_env_conda_env>

# Example
bash eval.sh RoboDojo stack_bowls bennufork_v1 arx_x5 ee 0 0 0 $PWD/envs/policy RoboDojo
# Offline wiring check (no simulator)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls bennufork_v1 arx_x5 ee 0 0 0 $PWD/envs/policy RoboDojo
```

Run the evaluation from a shell with the RoboDojo env activated (`conda activate RoboDojo`: the client reads
`deploy.yml` with that interpreter) and, for non-interactive runs, `OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
PRIVACY_CONSENT=Y` so Isaac Sim does not wait at its EULA prompt.

`deploy.py` is the demo_policy loop unchanged. `task_name`, `seed` and the other benchmark identifiers are passed by the
standard scripts but are removed from the configuration before the agent sees it (`model.BENCHMARK_KEYS`): selection
uses the instruction and the head image only, and each program receives the fixed configuration of its capability
record.

Resources: one episode at a time per server (`eval_batch: false`). Before the first episode the agent starts its own
three perception services on the policy GPU, each on a free local port (rd_depth ft7, SAM 2.1 HTTP, SAM 3 HTTP), so
several evaluations can run on one machine without sharing anything; they are stopped with the server. Each episode
runs its program in a fresh process. Start-up of the first episode includes loading the models (about 1 min).
Measured peak GPU memory of the policy side (L20Z, 54-task smoke run + 8-job parallel verification): **about 27 GB**
per server in the worst case (depth 12.1 GB, SAM 3 service 4.1–6.6 GB, SAM 2.1 service 1.2–1.9 GB, plus up to 9.7 GB
for a program's own SAM workers), typically 17–24 GB; the Isaac Sim client adds about 10–12 GB on the env GPU.

## Results (self-test, seed 2 public layouts)

Official protocol on the public seed-2 layouts: the first 50 layouts of every standalone task and the first 25 standard + 25
`_random` layouts of every generalization task (2100 episodes, one episode per layout, standard `eval.sh`), aggregated with
RoboDojo's `scripts/internal/summarize_result.py`. Layouts the PhysX monitor abandoned were replaced by the next layouts in
order, as the official seed manager does. No external API is used.

| | Avg | Generalization | Precision | Long-Horizon | Memory | Open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SR (%) | **80.97** | 71.17 | 89.75 | 68.00 | 92.67 | 83.25 |
| Score | **86.35** | 75.87 | 91.21 | 83.21 | 93.57 | 87.88 |

Agent-track average (Generalization, Precision, Long-Horizon, Memory; Open not included): SR 80.40 %, score 85.96.

<details><summary>Per task (SR % / score)</summary>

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
## Model Assets

There is no policy checkpoint (`ckpt_name` is a label). `download_assets.py` fetches:

| asset | sha256 | source | license |
| --- | --- | --- | --- |
| `assets/rd_depth/ft7_full.pt` (5.4 GB) | `3d9b442e…` | ModelScope [`zzyroboscience/bennufork-rd-depth-ft7`](https://modelscope.cn/models/zzyroboscience/bennufork-rd-depth-ft7) | CC BY-NC 4.0 |
| `assets/sam2/sam2.1_hiera_small.pt` | `6d1aa6f3…` | dl.fbaipublicfiles.com (Meta) | Apache-2.0 |
| `assets/sam2/sam2.1_hiera_base_plus.pt` | `a2345aed…` | dl.fbaipublicfiles.com (Meta) | Apache-2.0 |
| `assets/sam3/sam3.pt` (3.4 GB) | `9999e234…` | ModelScope `facebook/sam3` (or HF `facebook/sam3`, gated: `--sam3-source hf` with `HF_TOKEN`) | SAM License |

rd_depth ft7 is a fine-tune of the multi-view (any-view) Giant branch of Depth Anything 3
(`depth-anything/DA3NESTED-GIANT-LARGE-1.1`, CC BY-NC 4.0) on RoboDojo simulator RGB-D frames (seed 0 layouts and
seed 1 layouts 0–7 of all task variants, plus targeted task frames); it predicts metric depth for the three cameras from
their RGB images and the two end-effector poses (camera matrices are computed from the public camera mounts), and reads
no simulator depth, camera matrices or assets. Its weights, and therefore this system, are for **non-commercial use**.
SAM 3 is used under the SAM License. The Depth Anything 3 code in `vendor/rd_depth/third_party` is Apache-2.0.

## Configuration

- `configs/capability_memory.json`: one record per capability — neutral id, description, object / action cues,
  optional scene condition (clean / cluttered workspace), and the program runtime (interpreter, import path, entry
  `Model`, fixed configuration incl. `program_mode` for programs that serve several related capabilities).
- `configs/services.json`: the shared perception services.
- `RELEASE_SHA256SUMS`: sha256 of every file of the package. The multi-step object programs
  (`skills/*/candidate/CANDIDATE.json`) and the depth adapters (`*_depth_adapter/adapter.json`) verify their own files
  against these records when an episode starts.
- Environment (all optional): `RSI_RUN_DIR` (agent / program logs, default `/tmp/rsi_skill_agent/<stamp>`),
  `RSI_SERVICE_GPU` (default: the first visible GPU), `RSI_DEPTH_PORT` / `RSI_SAM2_PORT` / `RSI_SAM3_PORT` (use an
  already running service on that port instead of starting one; it is verified, never stopped), `RSI_<NAME>_PYTHON`
  and `RSI_ROBODOJO_ROOT` (override the interpreter / workspace locations of `release_env.py`). All other locations
  are relative to this directory.

## Notes

- **Agent nature.** One fixed agent for every task: the same capability memory, selection rule, perception services
  and program library. Selection is a deterministic score of the instruction against each capability's object and
  action cues (plus a clean / cluttered workspace test from the head image when two programs perform the same activity
  under different scene conditions); an instruction that no capability covers makes the agent hold still. The programs
  themselves are specialized to their activity (as in PhysicalRSI, "programs remain task-specialized").
- **Provenance.** The programs were developed by the team's self-improvement loop on public layouts with simulator
  feedback. Some development steps used privileged simulator state **offline** (reference runs with ground-truth
  object poses to calibrate constants and to debug motion code). At evaluation time every program is driven only by
  the official observation and the local perception models; development tools, logs, tests and data are not part of
  this package. The semantic-agent interface of the multi-step object programs (`agraph/agent_bridge.py`) has no
  service to talk to: it raises at once and the program keeps its local decision.
- **Image handling (CONTRIBUTING grep).** `model.py` never decodes: observations arrive as RGB arrays and are passed to
  programs as such. Hits of the decode grep are judged as follows: `cv2.imdecode` occurs only in a vendored copy of
  XPolicyLab `utils/process_data.py` (the owning file); `np.frombuffer` / `Image.open` decode segmentation masks and
  PNG payloads exchanged with the local SAM / depth services and debug frames, never XPolicyLab trajectory data;
  `COLOR_RGB2BGR` occurs right before `cv2.imwrite` of debug frames, and `COLOR_RGB2HSV`-style conversions on RGB arrays.
  No training or data-conversion code is shipped.
