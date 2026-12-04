# Report: model `gpt-5.4`, 1 tasks, 1 seeds

## Pass rate by system and budget (95% bootstrap CI over tasks)

| System | 2.0x |
|---|---|
| bac | 0.0 [0.0, 0.0] |

## Resource use, safety and halts (all budgets and fault rates)

| System | Median tokens | Median tool calls | Duplicate ops | Cap exceeded | Review halts |
|---|---|---|---|---|---|
| bac | 0 | 1 | 0 | 0.0% | 0.0% |

## Hypotheses

- **H1 (budget):** cap violations for BAC and B3m: 0 of 2 runs (holds).
- **H4 (side effects):** duplicate logical operations under faults: BAC 0 (holds).
- **H5 (attribution):** the forced-replay ablation is not run by this harness yet.

## Failure taxonomy (grid runs that did not succeed)

| System | BUDGET_STOP |
|---|---|
| bac | 2 |
