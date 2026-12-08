"""The server guard (Dec 8): a run stops after fresh calls keep coming back cut off or degenerate."""
import pytest

from memrecon import llm


def feed(role, cut, text, n):
    for _ in range(n):
        llm._watch(role, cut, text, "x.json")


def test_degenerate_output_stops_after_three():
    llm._guard.clear()
    feed("a", True, "3" * 500, 2)
    with pytest.raises(llm.ServerDegenerate):
        feed("a", True, "3" * 500, 1)


def test_ordinary_cutoffs_stop_only_after_ten_in_a_row():
    llm._guard.clear()
    text = "The user said the budget for the offsite is twelve thousand dollars, and " * 5
    feed("b", True, text, 9)
    feed("b", False, "fine", 1)  # one good answer resets the count
    feed("b", True, text, 9)
    with pytest.raises(llm.ServerDegenerate):
        feed("b", True, text, 1)


def test_roles_are_counted_apart_and_short_answers_are_not_degenerate():
    llm._guard.clear()
    feed("agent", True, "3" * 500, 2)
    feed("judge", True, "3" * 500, 2)
    feed("agent", False, "No.", 5)
    assert not llm._degenerate("No.") and llm._guard["agent"]["repeat"] == 0
