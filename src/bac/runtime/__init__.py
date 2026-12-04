"""The BAC runtime: compiled .bac workflows executed on a real directory.

    from bac.compiler import compile_source
    from bac.runtime import Workspace, build, run_task
    cw = compile_source(src, engine="runtime")["fix_foo"]
    rt = build(cw, bindings, Workspace(repo_dir))
    result = run_task(rt, r_max=3, oracle=lambda tree_dir: ...)
"""
from .engine import Costed, Runtime, run_task
from .errors import BudgetStop, Halt, Rejected, ToolFailed, Unrepairable
from .faults import FaultPlan
from .ledger import Cost, FakeClock, Ledger, RealClock
from .loader import build
from .workspace import Workspace

__all__ = ["BudgetStop", "Cost", "Costed", "FakeClock", "FaultPlan", "Halt", "Ledger", "RealClock",
           "Rejected", "Runtime", "ToolFailed", "Unrepairable", "Workspace", "build", "run_task"]
