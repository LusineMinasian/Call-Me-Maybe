"""Command line entry point: turn prompts into function calls."""

import argparse
import sys
from typing import Sequence

from .loading import load_functions, load_prompts
from .pipeline import run

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calls.json"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line options.

    Args:
        argv: Arguments to parse; the real command line when None.

    Returns:
        The parsed options with the three file paths.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_FUNCTIONS,
        help="path to the functions definition JSON file",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="path to the JSON file with the prompts",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="path of the JSON file to write",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Load the input files, run the pipeline and write the result.

    Args:
        argv: Arguments to parse; the real command line when None.

    Returns:
        0 on success, 1 when an error was reported.
    """
    args = parse_args(argv)
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
        count = run(functions, prompts, args.output)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Error: unexpected failure: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {count} of {len(prompts)} calls to {args.output}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
