"""BAC surface language: parser, checks and lowering onto the reference graph.

    from bac.compiler import compile_source, run_scenarios
    flows = compile_source(open("examples/fix_foo.bac").read())
    results = run_scenarios(flows["fix_foo"], bindings)

`python -m bac.compiler check FILE.bac` checks a file without running it.
"""
from .compile import (BacCompileError, CompiledWorkflow, Diagnostic, ScenarioResult,
                      compile_source, run_scenario, run_scenarios)
from .syntax import BacSyntaxError, parse

__all__ = ["BacCompileError", "BacSyntaxError", "CompiledWorkflow", "Diagnostic", "ScenarioResult",
           "compile_source", "parse", "run_scenario", "run_scenarios"]
