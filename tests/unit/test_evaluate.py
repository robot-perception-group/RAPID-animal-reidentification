"""
Unit tests for ``rapid.modules.evaluate.evaluate_acc`` (Rank-K accuracy and
reciprocal rank bookkeeping).
"""

import pandas as pd
import pytest

from rapid.modules.evaluate import evaluate_acc

pytestmark = pytest.mark.unit


def ranking(*ids):
    """Helper: a top-IDs table where the given IDs are ranked 1, 2, 3, ..."""
    return pd.DataFrame({"n1_animal_id": list(ids)})


def fresh_counters():
    """Initial state: 4 rank counters at 0, then 4 empty reciprocal-rank lists."""
    return 0, 0, 0, 0, [], [], [], []


# Each case: (rank of the true ID, expected R1/R3/R5/R10 counters,
#             expected reciprocal rank for k=1/3/5/10)
@pytest.mark.parametrize(
    "rank, counters, rr",
    [
        (1, (1, 1, 1, 1), (1, 1, 1, 1)),
        (2, (0, 1, 1, 1), (0, 1 / 2, 1 / 2, 1 / 2)),
        (4, (0, 0, 1, 1), (0, 0, 1 / 4, 1 / 4)),
        (7, (0, 0, 0, 1), (0, 0, 0, 1 / 7)),
        (None, (0, 0, 0, 0), (0, 0, 0, 0)),  # true ID not in the top 10
    ],
)
def test_evaluate_acc_rank_buckets(rank, counters, rr):
    ids = [f"other{i}" for i in range(10)]
    if rank is not None:
        ids[rank - 1] = "true"

    result = evaluate_acc("true", ranking(*ids), *fresh_counters())

    r1, r3, r5, r10, rr1, rr3, rr5, rr10 = result
    assert (r1, r3, r5, r10) == counters
    # Each RR list got exactly one new value for this query.
    assert (rr1[0], rr3[0], rr5[0], rr10[0]) == pytest.approx(rr)


def test_evaluate_acc_accumulates_over_queries():
    state = fresh_counters()
    state = evaluate_acc("a", ranking("a", "b"), *state)  # rank 1
    state = evaluate_acc("b", ranking("a", "b"), *state)  # rank 2
    r1, r3, *_, rr1, _, _, _ = state
    assert (r1, r3) == (1, 2)
    assert rr1 == [1, 0]


@pytest.mark.parametrize(
    "args",
    [
        (123, ranking("a")),  # query ID not a string
        ("a", ["a"]),  # not a DataFrame
        ("a", pd.DataFrame({"x": ["a"]})),  # wrong column
    ],
)
def test_evaluate_acc_input_validation(args):
    with pytest.raises((TypeError, ValueError)):
        evaluate_acc(*args, *fresh_counters())
