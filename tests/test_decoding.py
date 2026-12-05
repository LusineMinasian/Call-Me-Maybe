"""Tests of the constrained choice of a text among candidates."""

import random
from collections.abc import Callable

import pytest

from src.decoding import (
    choose_sequence,
    choose_text,
    find_token_id,
    pick_allowed,
    tokens_inside,
)
from src.vocabulary import Vocabulary

WORDS = [
    "fn", "_", "add", "_add", "numbers", "_numbers",
    "greet", "_greet", "reverse", "_reverse", "string", "_string",
]
TEXTS: list[str | None] = (
    [chr(code) for code in range(32, 127)] + WORDS + [None]
)
VOCAB = Vocabulary(texts=TEXTS)
SIZE = len(TEXTS) + 5


def token(text: str) -> int:
    """Return the id of the token with exactly this text."""
    found = find_token_id(VOCAB, text)
    assert found is not None
    return found


def encode(text: str) -> list[int]:
    """Tokenise greedily with the longest known token (test stub)."""
    ids: list[int] = []
    while text:
        best = ""
        for candidate in TEXTS:
            if candidate and text.startswith(candidate):
                best = max(best, candidate, key=len)
        if not best:
            text = text[1:]
            continue
        ids.append(token(best))
        text = text[len(best):]
    return ids


def make_model(
    preferred: list[str], calls: list[int]
) -> Callable[[list[int]], list[float]]:
    """Build a fake model that prefers the given tokens, in this order."""
    def get_logits(ids: list[int]) -> list[float]:
        """Record the call and return the scripted preferences."""
        calls.append(len(ids))
        logits = [0.0] * SIZE
        for rank, text in enumerate(preferred):
            logits[token(text)] = 10.0 - rank
        return logits
    return get_logits


def run(candidates: list[str], preferred: list[str]) -> tuple[str, int]:
    """Choose a candidate; return it and the number of model calls."""
    calls: list[int] = []
    pieces = tokens_inside(VOCAB, candidates)
    chosen = choose_text(
        candidates, encode("Request:\n"), make_model(preferred, calls),
        encode, pieces, token('"'),
    )
    return chosen, len(calls)


NAMES = ["fn_add_numbers", "fn_greet", "fn_reverse_string"]


def test_pick_allowed_ignores_better_forbidden_tokens() -> None:
    """A forbidden token never wins, even with the highest logit."""
    assert pick_allowed([9.0, 5.0, 7.0, 1.0], [1, 3]) == 1


def test_model_choice_decides_between_names() -> None:
    """The model chooses; the common prefix costs no model call."""
    assert run(NAMES, ["greet"]) == ("fn_greet", 1)
    assert run(NAMES, ["add"]) == ("fn_add_numbers", 1)
    assert run(NAMES, ["reverse"]) == ("fn_reverse_string", 1)


def test_single_candidate_needs_no_model_call() -> None:
    """With one candidate there is nothing to decide."""
    assert run(["fn_greet"], ["add"]) == ("fn_greet", 0)


def test_name_that_is_a_prefix_of_another() -> None:
    """The model decides between ending and continuing."""
    names = ["fn_add", "fn_add_numbers"]
    assert run(names, ['"']) == ("fn_add", 1)
    assert run(names, ["_numbers"]) == ("fn_add_numbers", 1)


def test_unwanted_token_is_never_chosen() -> None:
    """A token that fits no candidate cannot be generated."""
    chosen, _ = run(["fn_add_numbers", "fn_greet"], ["reverse", "string"])
    assert chosen in ("fn_add_numbers", "fn_greet")


def test_duplicates_are_ignored() -> None:
    """The same name twice behaves like once."""
    assert run(["fn_greet", "fn_greet"], ["add"]) == ("fn_greet", 0)


def test_dead_end_raises() -> None:
    """Candidates that cannot be spelled with tokens give an error."""
    pieces = tokens_inside(VOCAB, ["xé", "xü"])
    with pytest.raises(ValueError):
        choose_text(
            ["xé", "xü"], [], make_model([], []), encode, pieces, token('"')
        )


def test_no_candidates_raises() -> None:
    """An empty candidate list is an error."""
    with pytest.raises(ValueError):
        choose_text([], [], make_model([], []), encode, {}, token('"'))


def test_result_is_always_a_candidate() -> None:
    """Whatever the model prefers, the result is one of the candidates."""
    rng = random.Random(7)
    for _ in range(200):
        names = rng.sample(
            ["fn_add", "fn_add_numbers", "fn_greet", "fn_reverse",
             "fn_reverse_string", "fn_string"],
            rng.randint(1, 5),
        )
        preferred = rng.sample(WORDS + ['"'], rng.randint(0, 6))
        chosen, _ = run(names, preferred)
        assert chosen in names


def test_choose_sequence_follows_model_at_branch() -> None:
    """Common tokens are free; the model decides where they differ."""
    sequences = {"fn_a": [1, 2], "fn_b": [1, 3]}
    calls: list[list[int]] = []

    def sequence_encode(text: str) -> list[int]:
        """Return the prepared token ids of a candidate."""
        return sequences[text]

    def get_logits(ids: list[int]) -> list[float]:
        """Record the context and prefer token 3."""
        calls.append(list(ids))
        logits = [0.0] * 10
        logits[3] = 5.0
        return logits

    result = choose_sequence(
        ["fn_a", "fn_b"], [9], get_logits, sequence_encode, 0
    )
    assert result == "fn_b"
    assert calls == [[9, 1]]


def test_choose_sequence_can_stop_on_prefix_name() -> None:
    """A name that is the start of another name can still be chosen."""
    sequences = {"a": [1], "ab": [1, 2]}

    def sequence_encode(text: str) -> list[int]:
        """Return the prepared token ids of a candidate."""
        return sequences[text]

    def get_logits(ids: list[int]) -> list[float]:
        """Prefer the end token."""
        logits = [0.0] * 10
        logits[0] = 5.0
        return logits

    result = choose_sequence(
        ["a", "ab"], [9], get_logits, sequence_encode, 0
    )
    assert result == "a"


def test_choose_sequence_single_candidate_needs_no_model() -> None:
    """With one candidate the model is never called."""
    def never_called(ids: list[int]) -> list[float]:
        """Fail the test if the model is asked."""
        raise AssertionError("the model must not be called")

    result = choose_sequence(
        ["x"], [9], never_called, lambda text: [4, 5], 0
    )
    assert result == "x"
