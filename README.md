# BAC: a Budgeted Agent Compiler
https://doi.org/10.5281/zenodo.24842452
BAC is an execution layer for tool-using LLM agents. It compiles a workflow into a typed dataflow graph. The graph's nodes are LLM calls, tools and guards, and each node is Pure, Read or Mutate. BAC runs that graph with three guarantees:

- **Hard budgets:** admission control over tokens, tool calls and latency, with a reserve that pays for final verification.
- **No duplicate writes:** every write on an exclusively owned file scope is reconciled against a per-scope log before it is dispatched.
- **Dependency-aware recovery:** after a failure, BAC rechecks keys and re-executes only the nodes whose inputs changed or whose results are missing.

The paper draft is in [`paper/`](paper/), with the source `bac.tex` and a compiled `bac.pdf`. No benchmark experiments have been run yet.

## Repository layout

```
paper/                 LaTeX source, bibliography and compiled PDF
grammar/bac.y          surface-language grammar (checked LALR(1) by tools/check-grammar.sh)
src/bac/compiler/      parser, checks (W1–W6, A1) and lowering onto the reference graph
examples/              .bac workflows with executable scenarios
src/bac/runtime/       the runtime: real files, scope logs, ledger, recovery, scoring, B3m
src/bac/reference/     executable reference models (paper, Appendix E)
  mutate_ref.py        scope logs, reconciliation, budgets, finalizer
  recovery_ref.py      compiler checks, recovery, controller, repair locus, scoring
tests/                 pytest suite that runs every reference-model test
docs/PLAN.md           phased plan to a publishable paper, with exit checks
docs/ROADMAP.md        component checklist
.github/workflows/     CI: tests on Python 3.10–3.13, and a paper build
```

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

Each model can also print its own results:

```bash
python -m bac.reference.mutate_ref
python -m bac.reference.recovery_ref
```

The reference models are small and deterministic, and they are the runtime's oracle: `tests/test_differential.py` runs 2,000 random fault schedules on both engines and requires the same status, tool calls and node executions. Tests marked "defect reproduced" in Appendix E run the rules of earlier drafts and check that the defect still appears.

## Running a workflow

```python
from bac.compiler import compile_source
from bac.runtime import Workspace, build, run_task

cw = compile_source(open("examples/fix_foo.bac").read(), engine="runtime")["fix_foo"]
rt = build(cw, bindings, Workspace("path/to/repo"))   # bindings: node name -> Python callable
result = run_task(rt, oracle=lambda tree: ...)         # the oracle sees base + scored patch
```

## The surface language

```bash
python -m bac.compiler check examples/*.bac
tools/check-grammar.sh            # needs GNU Bison
```

See [`docs/LANGUAGE.md`](docs/LANGUAGE.md) for the syntax, the diagnostics, and what was borrowed from Panini.

## Building the paper

```bash
cd paper && latexmk -pdf bac.tex
```
