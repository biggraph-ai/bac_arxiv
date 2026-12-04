"""Runs every reference-model test listed in the paper's Appendix E."""
import pytest

from bac.reference import mutate_ref, recovery_ref


@pytest.mark.parametrize("name,fn", mutate_ref.TESTS, ids=[n for n, _ in mutate_ref.TESTS])
def test_mutate_ref(name, fn):
    fn()


def test_mutate_ref_random_traces():
    halts = mutate_ref.test_random()
    assert halts > 0          # ambiguity halts; duplicates are asserted to be zero inside


@pytest.mark.parametrize("name,fn", recovery_ref.TESTS, ids=[n for n, _ in recovery_ref.TESTS])
def test_recovery_ref(name, fn):
    fn()
