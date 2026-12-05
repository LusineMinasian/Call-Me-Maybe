import os
from collections.abc import Callable

import numpy as np

from .vocabulary import Vocabulary


def pick_allowed(logits: list[float], allowed: list[int]) -> int:
    scores = np.asarray(logits, dtype=np.float64)
    mask = np.full(scores.shape, -np.inf)
    mask[allowed] = 0.0
    return int(np.argmax(scores + mask))


def common_prefix(texts: list[str]) -> str:
    return os.path.commonprefix(texts)


def tokens_inside(
    vocabulary: Vocabulary, candidates: list[str]
) -> dict[int, str]:
    pieces: dict[int, str] = {}
    for token_id, text in enumerate(vocabulary.texts):
        if text and any(text in candidate for candidate in candidates):
            pieces[token_id] = text
    return pieces


def find_token_id(vocabulary: Vocabulary, text: str) -> int | None:
    for token_id, token_text in enumerate(vocabulary.texts):
        if token_text == text:
            return token_id
    return None

def choose_sequence(
    candidates: list[str],
    context: list[int],
    get_logits: Callable[[list[int]], list[float]],
    encode: Callable[[str], list[int]],
    end_id: int,
    ) -> str:
    if not candidates:
        raise ValueError("no candidates to choose from")
    sequences = {name: encode(name) for name in candidates}
    alive = list(candidates)
    ids = list(context)
    position = 0
    while True:
        finished = [n for n in alive if len(sequences[n]) == position]
        options = {
            sequences[n][position]
            for n in alive
            if len(sequences[n]) > position
        }
        if finished and not options:
            return finished[0]
        if finished:
            options.add(end_id)
        if len(options) == 1:
            chosen = next(iter(options))
        else:
            chosen = pick_allowed(get_logits(ids), list(options))
        if chosen == end_id and finished:
            return finished[0]
        alive = [
            n for n in alive
            if len(sequences[n]) > position and sequences[n][position] == chosen
        ]
        ids.append(chosen)
        position += 1

def choose_text(
    candidates: list[str],
    context: list[int],
    get_logits: Callable[[list[int]], list[float]],
    encode: Callable[[str], list[int]],
    pieces: dict[int, str],
    end_id: int,
) -> str:
    options = list(dict.fromkeys(candidates))
    if not options:
        raise ValueError("no candidate to choose from")
    typed = ""
    ids = list(context)
    while True:
        matching = [option for option in options if option.startswith(typed)]
        prefix = common_prefix(matching)
        if prefix != typed:
            ids.extend(encode(prefix[len(typed):]))
            typed = prefix
        if len(matching) == 1:
            return typed
        allowed = [
            token_id
            for token_id, text in pieces.items()
            if token_id != end_id
            and any(option.startswith(typed + text) for option in matching)
        ]
        complete = typed in matching
        if complete:
            allowed.append(end_id)
        if not allowed:
            raise ValueError(f"cannot continue the text {typed!r}")
        choice = pick_allowed(get_logits(ids), allowed)
        if complete and choice == end_id:
            return typed
        typed += pieces[choice]
        ids.append(choice)
