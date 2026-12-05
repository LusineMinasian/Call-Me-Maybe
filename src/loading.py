"""Reading and validating the JSON input files."""

import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionDefinition, PromptItem

ModelT = TypeVar("ModelT", bound=BaseModel)


def read_json(path: str) -> Any:
    """Read a JSON file.

    Args:
        path: Path of the file.

    Returns:
        The decoded JSON value.

    Raises:
        ValueError: If the file cannot be read or is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8-sig") as file:
            return json.load(file)
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not a UTF-8 text file") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path} is not valid JSON "
            f"(line {error.lineno}, column {error.colno}: {error.msg})"
        ) from error


def _describe(error: ValidationError) -> str:
    """Turn a pydantic error into one short readable line."""
    problems = []
    for problem in error.errors():
        where = ".".join(str(part) for part in problem["loc"])
        problems.append(f"{where or 'value'}: {problem['msg']}")
    return "; ".join(problems)


def _parse_items(data: Any, model: type[ModelT], path: str) -> list[ModelT]:
    """Validate every element of a JSON array with a pydantic model.

    Args:
        data: The decoded JSON value, expected to be a list.
        model: The pydantic model of one element.
        path: Path of the file, used in error messages.

    Returns:
        The validated elements.

    Raises:
        ValueError: If the value is not a list or an element is invalid.
    """
    if not isinstance(data, list):
        raise ValueError(f"{path}: the top level must be a JSON array")
    items: list[ModelT] = []
    for index, raw in enumerate(data):
        try:
            items.append(model.model_validate(raw))
        except ValidationError as error:
            raise ValueError(
                f"{path}: element {index}: {_describe(error)}"
            ) from error
    return items


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load the function definitions.

    Args:
        path: Path of the functions definition file.

    Returns:
        The functions, with unique names.

    Raises:
        ValueError: If the file is invalid, empty or has duplicate names.
    """
    functions = _parse_items(read_json(path), FunctionDefinition, path)
    if not functions:
        raise ValueError(f"{path}: no function is defined")
    names = [function.name for function in functions]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"{path}: duplicate function names: {', '.join(duplicates)}"
        )
    return functions


def load_prompts(path: str) -> list[PromptItem]:
    """Load the prompts to process.

    Args:
        path: Path of the prompts file.

    Returns:
        The prompts; the list may be empty.

    Raises:
        ValueError: If the file is invalid.
    """
    return _parse_items(read_json(path), PromptItem, path)
