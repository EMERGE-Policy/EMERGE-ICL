# EMERGE-ICL

EMERGE-ICL extends [EMERGE-Policy](https://github.com/EMERGE-Policy/EMERGE-Policy) with a supervised control-context workflow for bimanual robotic manipulation on RoboDojo. It combines online interaction history with VLA candidate preparation, robot-kinematic geometric preview, and an independent pre-execution review turn. Agent and VLA parameters remain fixed during evaluation.

```text
Observation → Proposal → Preview → Review + Decision → Execution
     ↑                                                    │
     └────────── Measured observation and feedback ────────┘
```

The Agent prepares a candidate without moving the robot. A subsequent model turn reviews the candidate preview and selects a bounded VLA action prefix or local geometric correction. The controller executes the bounded commands and returns the measured outcome as context for the next decision.

- Architecture and method-to-code map: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Experiment reports and control-cycle storage: [docs/STORAGE.md](docs/STORAGE.md)

## 1. Clone the Repository

```bash
git clone https://github.com/EMERGE-Policy/EMERGE-ICL.git
cd EMERGE-ICL

GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/RoboDojo
GIT_LFS_SKIP_SMUDGE=1 git -C third_party/RoboDojo submodule update --init \
  XPolicyLab third_party/IsaacLab third_party/curobo
git -C third_party/RoboDojo/XPolicyLab fetch origin bb9a0b5f5136a74503b679af830bfd0a3a837d5c
git -C third_party/RoboDojo/XPolicyLab checkout --detach bb9a0b5f5136a74503b679af830bfd0a3a837d5c
```

`third_party/RoboDojo` is pinned to `ee67a1468510da7624a089164402359f2afc72c8`, matching the official checkpoint runtime.

## 2. Install Environments and Prepare Assets

Use separate Python environments for the Agent, the RoboDojo Isaac Sim simulator, and the OpenPI policy service.

### Agent Environment

```bash
conda create -n EmergeICL python=3.12 -y
conda activate EmergeICL
python -m pip install --upgrade pip wheel "setuptools<82"
python -m pip install -e .
```

### RoboDojo Simulator, Assets, and Policy Service

Follow the [upstream RoboDojo setup instructions](https://github.com/RoboDojo-Benchmark/RoboDojo) to install Isaac Sim, the RoboDojo simulator environment, the `Assets/` directory, and the `XPolicyLab/policy/Pi_05` OpenPI environment with the ARX X5 joint-action checkpoint `RoboDojo-sim-arx_x5-joint-0`.

## 3. Configure Runtime Paths and API Credentials

Copy the local runtime template and set absolute paths to your environments:

```bash
cp -n runtime.local.env.example runtime.local.env
```

Edit `runtime.local.env`:

```bash
EMERGE_ICL_AGENT_ENV=/path/to/EmergeICL
ROBODOJO_ROOT=/path/to/prepared/RoboDojo
ROBODOJO_PYTHON=/path/to/robodojo-sim-env/bin/python
CONDA_BASE=/path/to/conda
# Optional: override the default ~/.Emerge/config.json path.
# GATEWAY_CONFIG=/path/to/private/agent-config.json
```

Copy the provider credentials template outside version control (default path `~/.Emerge/config.json`, or override with `GATEWAY_CONFIG`):

```bash
mkdir -p ~/.Emerge
cp -n configs/robodojo/agent.example.json ~/.Emerge/config.json
```

Set `providers.custom.apiBase` and `providers.custom.apiKey` in your private config file. The RoboDojo profile (`configs/robodojo/agent.json`) uses `providers.custom` with `apiMode: "responses"` and merges credentials from `~/.Emerge/config.json` (or `GATEWAY_CONFIG`). Keep credentials outside version control.

## 4. Run Evaluation

### Minimal 1-Case Smoke Evaluation

```bash
SIM_GPUS=0 bash run-panel50.sh artifacts/robodojo-smoke \
  --cases scripts/RoboDojo_eval/cases_panel50.json --limit 1
```

You can also target a single case by ID:

```bash
SIM_GPUS=0 bash run-panel50.sh artifacts/robodojo-one \
  --only fold_clothes__random__g0__l3
```

### Full 50-Case RoboDojo Evaluation

```bash
SIM_GPUS=0 bash run-panel50.sh artifacts/robodojo-full \
  --cases scripts/RoboDojo_eval/cases_panel50.json
```

Pass comma-separated GPU IDs (for example `SIM_GPUS=0,1`) to run one concurrent episode per GPU. The default profile uses `gpt-6-astra` with `xhigh` reasoning (override with `--model` and `--reasoning-effort`). Ordinary VLA actions execute 1–15 control steps; geometric corrections and adjusted VLA actions execute 1–5 steps. Candidate preparation consumes zero physical control steps.

The launcher starts a fresh π₀.₅ policy service per episode, runs the Agent and simulator in their configured interpreters, saves native results and model interaction records under the output directory, and resumes completed cases from `results.jsonl`.

## 5. Inspect Results and Control Cycles

```bash
python scripts/report_experiment.py \
  --run artifacts/robodojo-full \
  --output artifacts/robodojo-full/report

python scripts/inspect_episode.py \
  --workspace /path/to/attempt/workspace \
  --step 241 \
  --output tmp/inspect/cycle-241.json
```

Reports include coverage, native success rate, partial-credit score, per-case outcomes, and attempt-level token and timing accounting. See [docs/STORAGE.md](docs/STORAGE.md) for the exact output schema.

## 6. Run Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Unit tests run offline using synthetic or recorded observations without calling an LLM API or Isaac Sim. Native URDF tests are skipped automatically when RoboDojo assets are not present.

## Code Structure

| Directory | Purpose |
|---|---|
| `emerge_icl/context/` | Online control-context assembly, bounded history, and model input archiving |
| `emerge_icl/review/` | Candidate review schema validation and prepare/execute turn boundary |
| `emerge_icl/control/` | RoboDojo candidate preparation and bounded VLA/geometric action execution |
| `emerge_icl/preview/` | ARX X5 forward kinematics and head-camera trajectory overlays |
| `emerge_icl/policies/` | RoboDojo π₀.₅ chunk inference and prefix execution |
| `emerge_icl/records/` | Observation, decision, execution, and control-cycle storage/export |
| `emerge_icl/evaluation/` | First-valid native scoring, provenance manifests, and resource accounting |
| `emerge_icl/backends/robodojo/` | RoboDojo Isaac Sim environment and Emerge driver adapter |
| `emerge_icl/profiles/`, `emerge_icl/skills/` | RoboDojo embodiment specification and supervision/correction skills |
| `Emerge/`, `robot/`, `external_model_server/` | Agent loop, controller, drivers, and model servers inherited from EMERGE-Policy |
| `configs/robodojo/` | Public Agent and driver profiles plus credentials template |
| `scripts/RoboDojo_eval/` | RoboDojo panel manifest, evaluation launcher, smoke scripts, and unit tests |
| `tests/` | Experiment reporting, phase metrics, resume plan, and cycle export tests |

## License

This project is released under the [MIT License](LICENSE).
