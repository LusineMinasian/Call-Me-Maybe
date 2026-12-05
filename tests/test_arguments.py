"""Tests of the generation of argument values with a scripted model."""

from collections.abc import Callable

from src.arguments import (
    MAX_NUMBER_TOKENS,
    MAX_STRING_TOKENS,
    build_arguments_prompt,
    build_tables,
    decode_json_text,
    generate_arguments,
    generate_number,
    generate_string,
    tidy_text,
)
from src.models import FunctionDefinition, ParameterType
from src.vocabulary import Vocabulary

TEXTS: list[str | None] = [
    chr(code) if code >= 32 else None for code in range(128)
] + ['",']
VOCAB = Vocabulary(texts=TEXTS)
TABLES = build_tables(VOCAB)
SIZE = len(TEXTS)
QUOTE_COMMA = SIZE - 1


def ids_of(text: str) -> list[int]:
    """Return the ids of a text: one token per character (test stub)."""
    return [ord(char) for char in text]


def scripted(script: list[int]) -> Callable[[list[int]], list[float]]:
    """Build a fake model that prefers the next token of the script.

    When the script is over, it keeps preferring the last token.
    """
    calls = [0]

    def get_logits(ids: list[int]) -> list[float]:
        """Return scores that prefer the next token of the script."""
        index = min(calls[0], len(script) - 1)
        calls[0] += 1
        logits = [0.0] * SIZE
        logits[script[index]] = 10.0
        return logits

    return get_logits


def test_tidy_text_trims_spaces_missing_from_the_request() -> None:
    """Spaces the model added around a value are removed."""
    assert tidy_text(" * ", "replace with asterisks") == "*"


def test_tidy_text_keeps_text_found_in_the_request() -> None:
    """Text that is in the request exactly is left alone."""
    assert tidy_text(" world", "say hello world") == " world"


def test_tidy_text_keeps_a_value_made_only_of_spaces() -> None:
    """A single space is a valid value."""
    assert tidy_text(" ", "replace commas with a space") == " "


def test_decode_json_text_reads_escapes() -> None:
    """A JSON-escaped backslash becomes one backslash."""
    assert decode_json_text("\\\\d+") == "\\d+"


def test_decode_json_text_keeps_invalid_json_as_is() -> None:
    """Text that is not valid inside a JSON string stays unchanged."""
    assert decode_json_text("\\d+") == "\\d+"


def test_number_stops_at_the_terminator() -> None:
    """A complete number ends when the model chooses the terminator."""
    model = scripted([ord("4"), ord("2"), ord(",")])
    assert generate_number([1], model, TABLES, integer=False) == "42"


def test_terminator_before_any_digit_gives_a_valid_number() -> None:
    """A model that only wants the terminator still yields a number."""
    model = scripted([ord(",")])
    text = generate_number([1], model, TABLES, integer=False)
    assert "," not in text
    float(text)


def test_number_can_have_decimals() -> None:
    """A dot followed by digits is allowed for numbers."""
    model = scripted([ord(c) for c in "-3.5,"])
    assert generate_number([1], model, TABLES, integer=False) == "-3.5"


def test_integer_never_gets_a_dot() -> None:
    """The dot is forbidden for integers, even when preferred."""
    model = scripted([ord(".")])
    text = generate_number([1], model, TABLES, integer=True)
    assert text.lstrip("-").isdigit()


def test_unfinished_number_falls_back_to_zero() -> None:
    """A number that never gets a digit becomes 0, not a crash."""
    model = scripted([ord("-")])
    assert generate_number([1], model, TABLES, integer=False) == "0"


def test_number_length_is_limited() -> None:
    """A model that never stops cannot make a number longer than the limit."""
    model = scripted([ord("9")])
    text = generate_number([1], model, TABLES, integer=True)
    assert text == "9" * MAX_NUMBER_TOKENS


def test_string_ends_at_a_closing_quote() -> None:
    """A lone quote closes the string and is not part of it."""
    model = scripted([ord("h"), ord("i"), ord('"')])
    assert generate_string([1], model, TABLES) == "hi"


def test_string_ends_at_a_token_that_starts_with_a_quote() -> None:
    """A merged closing token such as quote and comma also closes it."""
    model = scripted([ord("h"), ord("i"), QUOTE_COMMA])
    assert generate_string([1], model, TABLES) == "hi"


def test_string_length_is_limited() -> None:
    """A model that never closes the quote cannot loop forever."""
    model = scripted([ord("a")])
    text = generate_string([1], model, TABLES)
    assert text == "a" * MAX_STRING_TOKENS


def make_function() -> FunctionDefinition:
    """Describe a function with every kind of parameter."""
    kinds = {
        "n": "number",
        "c": "integer",
        "s": "string",
        "flag": "boolean",
        "other": "weird",
    }
    return FunctionDefinition(
        name="fn_test",
        description="A test function.",
        parameters={k: ParameterType(type=v) for k, v in kinds.items()},
        returns=ParameterType(type="string"),
    )


def test_prompt_mentions_function_and_request() -> None:
    """The arguments prompt is about the chosen function only."""
    prompt = build_arguments_prompt(make_function(), "do it")
    assert "Function: fn_test" in prompt
    assert "- n (number)" in prompt
    assert prompt.endswith("Request: do it\nArguments as JSON:\n")


def test_all_parameter_kinds_get_the_right_python_type() -> None:
    """Numbers, integers, strings, booleans and unknown types all work."""
    script = [ord(c) for c in "42,"] + [ord("7"), ord(",")]
    script += [ord("h"), ord("i"), ord('"')]
    script += [ord("t")]
    script += [ord("o"), ord("k"), ord('"')]
    result = generate_arguments(
        make_function(), "request", scripted(script), ids_of, TABLES, 0
    )
    assert result == {
        "n": 42.0, "c": 7, "s": "hi", "flag": True, "other": "ok",
    }
    assert isinstance(result["n"], float)
    assert isinstance(result["c"], int)
