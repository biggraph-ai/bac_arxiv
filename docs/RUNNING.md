# Running the experiments on your machine

The API key stays on your machine, in an environment variable. Never put it in a file in this repository, a chat or a commit.

## 1. Set up (no cost)

```bash
git clone https://github.com/biggraph-ai/bac && cd bac && git checkout compiler-frontend
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]" tiktoken          # tiktoken makes admission bounds exact for OpenAI models
pytest                                     # about 150 tests, under a minute
python -m bac.experiments.run --model scripted --seeds 1 --out runs/scripted   # pipeline check, free
```

### On Windows (PowerShell)

```powershell
cd C:\Dev\bac\bac
git pull
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,openai]"
pytest
python -m bac.experiments.run --model scripted --seeds 1 --out runs\scripted
```

Set the key for the current window only with `$env:OPENAI_API_KEY = "sk-..."`, or for your user account with `setx OPENAI_API_KEY "sk-..."` (takes effect in new windows). Git must be on PATH; the scorer uses it.

## 2. Protect your spend

Set a monthly budget limit on the OpenAI project that owns the key (platform settings → Limits) before the first real run. The runner also caps every run by its own token budget, but a project limit protects against configuration mistakes.

## 3. A first real call (a few cents)

```bash
export OPENAI_API_KEY=sk-...               # in this terminal only
python -m bac.experiments.run --model gpt-5.4 --tasks slugify --seeds 1 --p 0 --budgets 4 \
       --systems bac --no-fork --out runs/first
python -m bac.experiments.report runs/first
```

**Output floor.** BAC admits a model call only if the prompt's exact token count plus an output cap fits the remaining budget, and it never lowers that cap below an output floor. In the full run the floor is calibrated per task from the B1 calibration runs (`--output-floor calibrated`, the default): 1.25 times the largest output seen, plus 32 tokens. A run without calibration, like the one above, uses 256, so tiny budgets end in `BUDGET_STOP`. `--output-floor 256` reproduces the December pilots. Each call is also capped at `--call-ceiling` (default 2) times the calibrated floor, so one runaway reply cannot spend the whole budget; `--call-ceiling 0` reproduces the 3 December development runs.

## 4. Pilot on BAC-Build-mini (about 200 tokens per call: well under $1 per model)

```bash
python -m bac.experiments.run --model gpt-5.4-2026-03-05 --seeds 3 --out runs/dev-5.4
python -m bac.experiments.run --model gpt-5.2-2025-12-11 --seeds 3 --out runs/dev-5.2
python -m bac.experiments.report runs/dev-5.4
python -m bac.experiments.report runs/dev-5.2
```

The estimate assumes about 2,000 tokens per model call and 8 tasks × 3 seeds × 3 fault rates × 4 budgets (1x, 2x, 4x, 8x) × 5 systems (BAC, B3m, B1a, B1, B2). B1a is B1 with BAC's admission rule and nothing else; it never crosses a cap, so BAC minus B1a is the cost of reconciliation and recovery at an enforced cap. These mini tasks are development data: they tune the harness and are not paper results. Reasoning tokens count as output; `--reasoning-effort` (default `low`) controls them. Every call is recorded under `runs/<name>/cache`, so rerunning a command replays it for free.

**Model IDs:** pin the snapshots `gpt-5.4-2026-03-05` (reported by the first real call) and `gpt-5.2-2025-12-11`, and record them in the paper.

## 5. BAC-Build-local: planning, localization, several files (no Docker)

Sixteen four-module packages (`benchmarks/bacbuild/tasks.py`): two buggy modules and two correct ones each, and some bugs show up only in another module's tests. The workflow plans first, then edits; a coder the plan skips costs nothing. Six tasks are `dev` (tune the harness), ten are `heldout` (run once, for results). Write the protocol down before the held-out run.

```bash
# development: tune and check the harness
python -m bac.experiments.run --model gpt-5.4-2026-03-05 --suite build --split dev --seeds 3 --out runs/build-dev-5.4
# held-out: run once per model, after the protocol is fixed
python -m bac.experiments.run --model gpt-5.4-2026-03-05 --suite build --split heldout --seeds 3 --out runs/build-heldout-5.4
python -m bac.experiments.run --model gpt-5.2-2025-12-11 --suite build --split heldout --seeds 3 --out runs/build-heldout-5.2
```

Torn writes (a write fault that leaves a half-written file, which BAC halts on by design) are off in the main grid. The torn-write condition is a separate run with `--torn-writes on`, reported in its own row:

```bash
python -m bac.experiments.run --model gpt-5.4-2026-03-05 --suite build --split heldout --seeds 3 --p 0.15,0.3 --torn-writes on --out runs/build-heldout-torn-5.4
```

Each run makes several times the calls of a mini run: every task has a planning call and two to four coder calls per attempt.

## 6. Check a run (safe while it is still going)

```powershell
python -m bac.experiments.check runs\heldout-5.4 runs\heldout-torn-5.4
```

It fails (exit code 1) on a duplicate write by BAC or B3m, a budget overrun by BAC, B3m or B1a, a patch mismatch, or a harness error, and warns when the forked-pair sample is short or a baseline without reconciliation never duplicates under faults.

## 7. Send back

`runs/<name>/rows.jsonl`, `config.json` and `report.md`. The paper's tables are generated from these logs only.

## What is not covered yet

- **SWE-bench Verified** needs each task's container image, both while the agent runs (its guards run the tests) and for final scoring. Options: a rented Linux VM with Docker, which runs everything; or Modal, which the official harness supports with `--modal true`. sb-cli scores final patches in the cloud, but its quota for the Verified test split is small.
- **The H5 forced-replay ablation** in the runtime.

## Interrupted or failed runs

If a run stops (Ctrl+C, a crash, a closed terminal), rerun the same command with `--resume`. It keeps the rows already in `--out`, skips every calibration, grid cell and fork already recorded, and reuses the cache. The other settings must match the original run; `--resume` refuses otherwise.

A failure inside the harness, rather than in the system being measured (for example Windows antivirus briefly locking a file in the scorer's temporary git folder), no longer stops the run. The cell is logged as `harness_error`, the run goes on, and `report.md` counts these cells. Rerun with `--resume` to fill them. The scorer also retries git commands that fail with transient lock errors ("Permission denied", "unable to write", `index.lock`).
