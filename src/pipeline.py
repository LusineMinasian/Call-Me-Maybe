"""Pipeline that turns prompts into function calls and writes them."""

import importlib
import json
import os
import sys

from src.arguments import build_tables, generate_arguments
from src.decoding import choose_sequence, find_token_id
from src.models import FunctionCall, FunctionDefinition, PromptItem
from src.vocabulary import load_vocabulary


def build_selection_prompt(
    functions: list[FunctionDefinition], request: str
) -> str:
    """Build the prompt that asks the model to name a function."""
    listing = "\n".join(f"- {f.name}: {f.description}" for f in functions)
    return (
        "Choose the function that answers the request.\n"
        "Functions:\n"
        f"{listing}\n"
        f"Request: {request}\n"
        "Name of the function to call:\n"
    )


def write_output(calls: list[FunctionCall], path: str) -> None:
    """Write the calls as a JSON list, creating the folder if needed.

    Raises:
        ValueError: If the file cannot be written.
    """
    try:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                [call.model_dump() for call in calls],
                file,
                indent=2,
                ensure_ascii=False,
            )
            file.write("\n")
    except OSError as error:
        raise ValueError(f"cannot write {path}: {error}") from error


def run(
    functions: list[FunctionDefinition],
    prompts: list[PromptItem],
    output_path: str,
) -> int:
    """Process every prompt and write the result file.

    A prompt that fails is reported on stderr and skipped, so one bad
    prompt never stops the others.

    Returns:
        The number of calls written.

    Raises:
        ValueError: If the model cannot be loaded or the file not written.
    """
    try:
        sdk = importlib.import_module("llm_sdk")
        model = sdk.Small_LLM_Model()
        vocabulary = load_vocabulary(model.get_path_to_vocab_file())
    except Exception as error:
        raise ValueError(f"cannot load the model: {error}") from error

    end_id = find_token_id(vocabulary, "\n")
    if end_id is None:
        raise ValueError("the vocabulary has no newline token")
    tables = build_tables(vocabulary)

    def get_logits(ids: list[int]) -> list[float]:
        """Return the next-token scores of the model."""
        return list(model.get_logits_from_input_ids(ids))

    def encode(text: str) -> list[int]:
        """Return the token ids of a text as plain integers."""
        return [int(token) for token in model.encode(text)[0].tolist()]

    names = [function.name for function in functions]
    by_name = {function.name: function for function in functions}
    calls: list[FunctionCall] = []
    for index, item in enumerate(prompts, start=1):
        try:
            selection = build_selection_prompt(functions, item.prompt)
            name = choose_sequence(
                names, encode(selection), get_logits, encode, end_id
            )
            parameters = generate_arguments(
                by_name[name], item.prompt, get_logits, encode, tables, end_id
            )
            calls.append(
                FunctionCall(
                    prompt=item.prompt, name=name, parameters=parameters
                )
            )
        except Exception as error:
            print(f"Warning: skipped prompt {index}: {error}", file=sys.stderr)
    write_output(calls, output_path)
    return len(calls)
