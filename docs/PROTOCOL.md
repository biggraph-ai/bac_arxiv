# Frozen protocol for the BAC-Build-local held-out run

Fixed on 3 December 2026, after the development runs (BAC-Build-mini with GPT-5.4 and GPT-5.2;
BAC-Build-local dev tasks with GPT-5.4) and before any held-out run. Code: commit
`512436c` on branch `compiler-frontend` (tag it `protocol-2026-12-03`). Nothing below changes after the held-out run starts. Any deviation is
reported as a deviation, with its reason.

## Tasks

The ten `heldout` tasks of `benchmarks/bacbuild/tasks.py`: grades, cart, climate, library, matrix,
router, jobs, passwords, survey, shipping. None was run before this protocol was fixed. They share
no bug with the six `dev` tasks. The dev tasks and BAC-Build-mini are development data and are
not reported as results.

## Models and settings

| Setting | Value |
|---|---|
| Models | `gpt-5.4-2026-03-05`, `gpt-5.2-2025-12-11` (OpenAI Responses API, `store: false`) |
| Reasoning effort | low |
| Seeds | 0, 1, 2 |
| Fault rates p | 0, 0.15, 0.30 per call; fault draws seeded by (task, seed) |
| Main grid fault types | timeout before, timeout after (lost acknowledgment), malformed output, transient error |
| Torn-write condition | separate run, p = 0.15 and 0.30, torn writes on (`--torn-writes on`), own row |
| Budgets | 1x, 2x, 4x, 8x of B1's median unconstrained usage per task (tokens and tool calls) |
| Systems | BAC, B3m, B1a, B1, B2 |
| R_max, k_retry | 3, 3 |
| Output cap | at most 4,000 tokens; floor = 1.25 x largest calibration output + 32, within [32, 4000]; ceiling = 2 x floor |
| Injected LLM fault | charges the prompt's input tokens in every system |
| Forks (H2) | one per task and seed; shared failure injected: the first output of one buggy module's coder (chosen by seed) is its original source; no faults after the fork |

Commands (PowerShell, from the repository root, `OPENAI_API_KEY` set):

```powershell
python -m bac.experiments.run --model gpt-5.4-2026-03-05 --suite build --split heldout --seeds 3 --out runs\heldout-5.4
python -m bac.experiments.run --model gpt-5.2-2025-12-11 --suite build --split heldout --seeds 3 --out runs\heldout-5.2
python -m bac.experiments.run --model gpt-5.4-2026-03-05 --suite build --split heldout --seeds 3 --p 0.15,0.3 --torn-writes on --no-fork --out runs\heldout-torn-5.4
python -m bac.experiments.run --model gpt-5.2-2025-12-11 --suite build --split heldout --seeds 3 --p 0.15,0.3 --torn-writes on --no-fork --out runs\heldout-torn-5.2
```

A run interrupted, or a cell that fails in the harness (`harness_error`), is completed with
`--resume`; no cell is rerun once recorded.

## Hypotheses and decision rules

Confidence intervals are 95% bootstrap intervals over tasks (4,000 resamples, seed 0); paired
differences are matched on (task, seed, p, budget) or, for H2, on (task, seed).

- **H1 (budget).** BAC, B3m and B1a have zero additive budget violations at every budget; one
  violation refutes it. Reported, not tested: BAC minus B1a pass rate at each budget with its CI,
  and how often B1 and B2 cross the cap.
- **H2 (recovery, matched).** On the forked failure states, the mean paired difference in recovery
  tokens (BAC minus B3m) has a CI upper bound below 0, and BAC's pass rate is non-inferior: the
  lower bound of BAC minus B3m is above -2 percentage points. Secondary: median token difference,
  mean node-execution difference, totals, and the counts of pairs with fewer, equal and more
  tokens. (The statistic was the median until this protocol: the dev run showed that one repair
  usually suffices, so most pairs tie and the median is 0 even when the total saving is not.)
- **H3 (review halts).** BAC minus B3m review-halt rate has a CI upper bound below 2 percentage
  points, in the main grid and in the torn-write condition.
- **H4 (side effects).** Under faults (p > 0), BAC has zero duplicate logical operations, and every
  baseline without reconciliation (B1, B1a, B2) has at least one.
- **H5 (attribution).** Not run in this round.

Everything in `report.md` is reported, whichever way it comes out.
