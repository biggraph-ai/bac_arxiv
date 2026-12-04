"""Reference models for the BAC paper.

mutate_ref    scope logs, write reconciliation, budgets and the finalizer
recovery_ref  graph compilation (W1-W6), dependency-aware recovery, the outer
              controller, repair-locus selection and patch scoring

Each module exposes TESTS, a list of (name, test_fn) pairs; tests/ runs them
under pytest, and `python -m bac.reference.<module>` prints them.
"""
