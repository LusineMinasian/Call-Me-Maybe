"""Generation of argument values with constrained decoding."""

import json
import re
from typing import Any, Callable

from pydantic import BaseModel

from src.decoding import choose_sequence, pick_allowed
from src.models import FunctionDefinition
from src.vocabulary import Vocabulary

GetLogits = Callable[[list[int]], list[float]]
Encode = Callable[[str], list[int]]

MAX_NUMBER_TOKENS = 20
MAX_STRING_TOKENS = 60
NUMBER_CHARS = set(" 0123456789.-")
NUMBER_PREFIX = re.compile(r" ?-?\d*(\.\d*)?")
INTEGER_PREFIX = re.compile(r" ?-?\d*")
NUMBER_DONE = re.compile(r" ?-?\d+(\.\d+)?")
INTEGER_DONE = re.compile(r" ?-?\d+")

HEADER = "Extract the arguments for the function call from the request.\n\n"
STRING_EXAMPLES = (
    "Function: fn_upper\n"
    "Description: Convert a text to upper case.\n"
    "Parameters:\n"
    "- text (string)\n"
    "Request: Convert 'abc' to upper case\n"
    "Arguments as JSON:\n"
    '{"text": "abc"}\n\n'
    "Function: fn_upper\n"
    "Description: Convert a text to upper case.\n"
    "Parameters:\n"
    "- text (string)\n"
    "Request: Convert '' to upper case\n"
    "Arguments as JSON:\n"
    '{"text": ""}\n\n'
    "Function: fn_upper\n"
    "Description: Convert a text to upper case.\n"
    "Parameters:\n"
    "- text (string)\n"
    "Request: Convert 'say \"hi\"' to upper case\n"
    "Arguments as JSON:\n"
    '{"text": "say \\"hi\\""}\n\n'
)
REGEX_EXAMPLES = (
    "Function: fn_remove_pattern\n"
    "Description: Delete everything matching a regex pattern from a text.\n"
    "Parameters:\n"
    "- text (string)\n"
    "- pattern (string)\n"
    "Request: Remove all digits from 'a1b22c'\n"
    "Arguments as JSON:\n"
    '{"text": "a1b22c", "pattern": "\\\\d+"}\n\n'
    "Function: fn_replace_pattern\n"
    "Description: Replace everything matching a regex pattern in a text.\n"
    "Parameters:\n"
    "- text (string)\n"
    "- pattern (string)\n"
    "- with (string)\n"
    "Request: Replace all spaces in 'a b c' with dashes\n"
    "Arguments as JSON:\n"
    '{"text": "a b c", "pattern": "\\\\s", "with": "-"}\n\n'
)


class TokenTables(BaseModel):
    """Token sets prepared once and reused for every value."""

    pieces: dict[int, str]
    string_ids: list[int]
    number_ids: list[int]
    number_closers: list[int]


def build_tables(vocabulary: Vocabulary) -> TokenTables:
    """Sort the vocabulary into the token sets used for values."""
    pieces: dict[int, str] = {}
    for token_id, text in enumerate(vocabulary.texts):
        if text:
            pieces[token_id] = text
    return TokenTables(
        pieces=pieces,
        string_ids=list(pieces),
        number_ids=[i for i, t in pieces.items() if set(t) <= NUMBER_CHARS],
        number_closers=[i for i, t in pieces.items() if t[0] in ",}"],
    )


def build_arguments_prompt(function: FunctionDefinition, request: str) -> str:
    """Build a short prompt about the chosen function only.

    Functions that mention a regex get examples about patterns, other
    functions with string parameters get examples about copying text
    (including an empty string and a quote), and the rest get none.

    Args:
        function: The chosen function.
        request: The natural-language request.

    Returns:
        The prompt, ending where the JSON answer starts.
    """
    lines = [
        f"Function: {function.name}",
        f"Description: {function.description}",
        "Parameters:",
    ]
    for name, parameter in function.parameters.items():
        lines.append(f"- {name} ({parameter.type})")
    lines.append(f"Request: {request}")
    lines.append("Arguments as JSON:")
    examples = ""
    if "regex" in function.description.lower():
        examples = REGEX_EXAMPLES
    elif any(p.type == "string" for p in function.parameters.values()):
        examples = STRING_EXAMPLES
    return HEADER + examples + "\n".join(lines) + "\n"


def decode_json_text(raw: str) -> str:
    """Read generated text as the inside of a JSON string if possible."""
    try:
        decoded = json.loads(f'"{raw}"')
    except ValueError:
        return raw
    return decoded if isinstance(decoded, str) else raw


def tidy_text(value: str, request: str) -> str:
    """Trim spaces the model added, unless the request has the exact text."""
    stripped = value.strip()
    if not stripped or value in request:
        return value
    return stripped


def generate_number(
    ids: list[int],
    get_logits: GetLogits,
    tables: TokenTables,
    integer: bool,
) -> str:
    """Generate the text of a number, token by token, under a grammar.

    The number may start with one space, because the natural tokens of
    a number after a colon are a space token or a space-and-minus token.

    Args:
        ids: Token ids of the text written so far.
        get_logits: Returns the next-token scores for a list of ids.
        tables: The token sets.
        integer: True if only a whole number is allowed.

    Returns:
        The number as text without spaces; "0" if it never became valid.
    """
    prefix_ok = INTEGER_PREFIX if integer else NUMBER_PREFIX
    done_ok = INTEGER_DONE if integer else NUMBER_DONE
    ids = list(ids)
    text = ""
    for _ in range(MAX_NUMBER_TOKENS):
        allowed = [
            i for i in tables.number_ids
            if prefix_ok.fullmatch(text + tables.pieces[i])
        ]
        if done_ok.fullmatch(text):
            allowed = allowed + tables.number_closers
        chosen = pick_allowed(get_logits(ids), allowed)
        if chosen in tables.number_closers:
            break
        text += tables.pieces[chosen]
        ids.append(chosen)
    return text.strip() if done_ok.fullmatch(text) else "0"


def _ends_escaped(text: str) -> bool:
    """Tell whether the next character would be escaped by a backslash."""
    return (len(text) - len(text.rstrip("\\"))) % 2 == 1


def generate_string(
    ids: list[int],
    get_logits: GetLogits,
    tables: TokenTables,
) -> str:
    """Generate the text of a string until the model closes the quote.

    A quote closes the string unless a backslash escapes it. The text is
    returned as written by the model, still in JSON escaping.

    Args:
        ids: Token ids of the text written so far.
        get_logits: Returns the next-token scores for a list of ids.
        tables: The token sets.

    Returns:
        The text between the quotes.
    """
    ids = list(ids)
    text = ""
    for _ in range(MAX_STRING_TOKENS):
        chosen = pick_allowed(get_logits(ids), tables.string_ids)
        for char in tables.pieces[chosen]:
            if char == '"' and not _ends_escaped(text):
                return text
            text += char
        ids.append(chosen)
    return text


def generate_boolean(
    ids: list[int],
    get_logits: GetLogits,
    encode: Encode,
    end_id: int,
) -> bool:
    """Let the model choose between true and false."""
    choice = choose_sequence(
        [" true", " false"], ids, get_logits, encode, end_id
    )
    return choice == " true"


def generate_arguments(
    function: FunctionDefinition,
    request: str,
    get_logits: GetLogits,
    encode: Encode,
    tables: TokenTables,
    end_id: int,
) -> dict[str, Any]:
    """Generate all argument values for the chosen function."""
    prefix = build_arguments_prompt(function, request) + "{"
    result: dict[str, Any] = {}
    for index, (name, parameter) in enumerate(function.parameters.items()):
        prefix += ("" if index == 0 else ",") + f' "{name}":'
        kind = parameter.type
        value: Any
        if kind in ("number", "integer"):
            text = generate_number(
                encode(prefix), get_logits, tables, kind == "integer"
            )
            value = int(text) if kind == "integer" else float(text)
            prefix += " " + text
        elif kind == "boolean":
            value = generate_boolean(
                encode(prefix), get_logits, encode, end_id
            )
            prefix += " true" if value else " false"
        else:
            raw = generate_string(encode(prefix + ' "'), get_logits, tables)
            value = tidy_text(decode_json_text(raw), request)
            prefix += f' "{raw}"'
        result[name] = value
    return result
