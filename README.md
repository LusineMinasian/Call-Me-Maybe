*This project has been created as part of the 42 curriculum by lminasia.*

# call me maybe

Introduction to function calling in LLMs.

## Description

Large language models answer questions in prose, but programs need
structured calls. This project translates a natural-language request such as
"What is the sum of 40 and 2?" into a function call: the name of the function
(`fn_add_numbers`) and its arguments (`{"a": 40.0, "b": 2.0}`). The function
is not executed; the goal is to produce the right name and the right typed
arguments.

The work is done by a small model, `Qwen/Qwen3-0.6B`, driven through the
provided `llm_sdk` package. A model this small cannot be trusted to write
valid JSON from a prompt alone, so the program uses constrained decoding: at
every step it looks at the logits of the model and allows only the tokens that
keep the output valid and compliant with the schema of the function.

Overview of what the program does:

- reads a list of function definitions and a list of prompts (JSON files);
- asks the model to choose one function for each prompt;
- asks the model for the value of every argument of that function, with
  the allowed tokens restricted by the type of the argument;
- writes a JSON file with one object per prompt, with exactly the keys
  `prompt`, `name` and `parameters`.

## Instructions

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/).
The first run downloads the model weights from the Hugging Face Hub.

```
make install     # uv sync: creates the virtual environment, installs everything
make run         # uv run python -m src with the default paths
make debug       # runs the program under pdb
make lint        # flake8 and mypy with the flags required by the subject
make lint-strict # flake8 and mypy --strict
make clean       # removes caches and temporary files
uv run pytest    # unit tests
```

The command line, with its defaults:

```
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

All three options are optional. The output folder is created if it does not
exist. On a problem with the input the program prints one line starting with
`Error:` on the standard error and exits with code 1; it never prints a
traceback.

### Project layout

```
src/
  __main__.py    command line, error reporting
  loading.py     reading and validating the two input files
  models.py      pydantic models (function definitions, prompts, output)
  vocabulary.py  token id to text table built from the vocabulary file
  decoding.py    logit masking and the choice of a name among candidates
  arguments.py   generation of the argument values, type by type
  pipeline.py    model loading, the loop over prompts, writing the output
tests/           pytest tests with a scripted fake model
llm_sdk/         the provided wrapper around the model
data/input/      example input files
```

## Algorithm explanation

### Constrained decoding

The model gives one score (a logit) for every token of its vocabulary
(151936 values). Normally the token with the highest score is taken. Here the
scores of all forbidden tokens are replaced with minus infinity (a numpy mask)
and the best remaining token is taken. A forbidden token can therefore never
be produced, whatever the model prefers.

### The vocabulary

The vocabulary file maps token ids to tokens, but the tokens are written in
the byte-level BPE alphabet: a space is shown as a visible symbol and a new
line as another one. `vocabulary.py` converts every token back to the real
text it stands for by reversing the byte mapping and decoding UTF-8. Tokens
that are only a fragment of a UTF-8 character, and ids without any text, get
no text and are never allowed. This table is what lets the decoder know, for
any token, what it would add to the output.

### Step 1: choosing the function

The prompt lists the functions with their descriptions and the request, and
ends just before the answer. The candidates are the function names. Each name
is turned into its natural tokens with `encode`, for example
`fn_greet` becomes `fn`, `_g`, `reet` and `fn_get_square_root` becomes
`fn`, `_get`, `_square`, `_root`. The candidates form a tree of tokens, and
the program walks it:

- where all remaining candidates continue with the same token, that token
  is added without calling the model;
- where they differ, the model is called once and the best allowed token
  decides which branches survive;
- when a name is the beginning of another name, the end of the answer is
  one of the allowed options.

The result is always one of the existing function names, and usually costs
a single model call.

### Step 2: the arguments

A second, short prompt is built about the chosen function only: its name,
description, parameters with their types and the request. The JSON text of
the answer is then written by the program itself, name by name
(`{"a": ` ...), and the model is called only to produce each value:

- number and integer: the allowed tokens are the digits, the minus sign and,
  for numbers only, the dot, and only those that keep the text a valid
  beginning of a number (checked with a regular expression). The terminator
  (a comma or a closing brace) becomes allowed only after the number is
  complete. The text is converted to `float` or `int`.
- string: every token with a text is allowed. A token that contains a double
  quote ends the string (the part before the quote is kept), which also covers
  merged tokens such as a quote followed by a comma. The text is read as the
  inside of a JSON string, so an escaped backslash becomes one backslash,
  and the file is written with `json.dump`, which does the escaping.
- boolean: a choice between ` true` and ` false`, with the same token tree
  as for function names.
- unknown type: treated as a string, so the program does not fail.

Before each value the whole text written so far is encoded again, instead of
gluing token pieces, so the model always sees the tokenization it was trained
on. Every loop has a length limit (20 tokens for numbers, 60 for strings) so a
model that never stops cannot block the program.

### Output

The calls are collected as pydantic objects (`FunctionCall`, which forbids
extra fields) and written with `json.dump`. Because the values are built from
typed Python objects, the file is always valid JSON, and the types follow the
function definitions.

## Design decisions

- The structure is written by the program and the model is called only where
  there is a real choice. The SDK has no cache, so every call runs the whole
  sequence again; fewer calls means less time. This keeps all prompts well
  inside the 5-minute limit.
- Function names are compared as natural token sequences, not as arbitrary
  pieces. Early versions cut the names into pieces found in the vocabulary
  and gave wrong choices (see Challenges).
- The argument prompt covers only the chosen function. It is shorter, and
  therefore faster, than the selection prompt.
- For functions whose description mentions a regex, the prompt includes three
  short examples written for invented functions and data. A 0.6B model
  copied text from the request instead of writing a pattern without them.
  They are added only for these functions because they make the prompt longer.
- Spaces at the ends of a generated string are trimmed unless the exact
  text, spaces included, appears in the request. The model sometimes adds
  them (for example `" * "` for "asterisks"). A value made only of spaces is
  kept.
- The type of a parameter is kept as a string in the models and checked when
  values are generated, so an unknown type does not break loading.
- Input rules: extra fields in the input files are allowed; an empty list of
  functions and duplicate function names are errors; an empty list of
  prompts, or an empty prompt, is allowed. The first invalid entry stops the
  loading with a message that points to it.
- Failure handling: a prompt that fails is reported on the standard error and
  skipped, and the others are still processed. The program defines no
  exception classes of its own; it raises `ValueError` and `OSError`.
- All classes use pydantic. Every function and class has a docstring and type
  hints, and the code passes flake8 and mypy.

Known limitations:

- A string value that must contain a double quote cannot be generated.
- A value that starts or ends with a space and is not in the request exactly
  loses those spaces.
- There is no "no function" option: the model always picks the closest function,
  even for a request that fits none of them.
- Numbers longer than 20 tokens and strings longer than 60 tokens are cut.
- The quality of regex patterns is limited by the size of the model.

## Performance analysis

Measured on the development machine (CPU only) with the provided example
files, 11 prompts and 5 functions:

- Function selection: 11 of 11 correct.
- Arguments: 11 of 11 correct, with the right types (numbers as floats).
- Speed: about one minute for all 11 prompts, including loading the model.
  Prompts with numbers or short strings take 1 to 4 seconds; prompts with
  three string arguments, such as the regex function, take 10 to 15 seconds.
  The time is almost entirely one forward pass per generated token.
- Reliability: the output is built from Python objects, so it is always valid
  JSON. The generation is deterministic (the best allowed token is always
  taken), so two runs give the same file.

## Challenges faced

- Wrong function choices. At first the names were cut into arbitrary vocabulary
  pieces. The model was asked to choose between pieces such as `g` and `get`
  that it would never produce itself, and it chose `fn_get_square_root` for
  "Greet john". Printing how the tokenizer encodes the names showed
  `_g`, `reet` against `_get`. Using the natural tokenization fixed all the
  wrong choices.
- Prompt wording did not help. Rules written in words made regexes worse
  (`aeiou`, `****`); examples in the prompt worked, but made every prompt
  slower, so they are used only where needed.
- Speed. With no cache in the SDK, each generated token costs a full pass.
  The fixes were to write the fixed structure ourselves, to call the model
  only at branch points and to keep the prompt for the arguments short.
- Characters of the byte-level alphabet. Tokens are stored with visible
  symbols for spaces and new lines; the vocabulary table reverses this and
  was checked against the real tokenizer without differences.
- Backslashes in regex patterns. The model writes JSON, so it may produce
  `\\d+`; the text is read as the inside of a JSON string, which gives `\d+`.
- Environment problems: lack of disk space while installing the model
  dependencies, and mypy errors about the provided package, solved with the
  mypy configuration in `pyproject.toml` and by importing the SDK module
  dynamically.

## Testing strategy

- Unit tests with pytest and a scripted fake model that returns chosen logits.
  They cover the masking function, the choice among candidates (common prefix
  costs no call, a name that starts another name, a forbidden token is never
  chosen, no candidates, always a valid candidate on random input), the number
  grammar (terminator only after a complete number, no dot for integers,
  fallback to 0, length limit), strings (closing quote, merged closing token,
  length limit), trimming and JSON reading of generated text, and a function
  with every parameter type.
- Runs on the real model with the example files, checking the names, the
  types and the values by hand.
- Error cases from the command line: a missing input file, invalid JSON, a
  wrong structure, an empty list of functions.
- Edge cases: an empty prompt, an empty string argument, large numbers,
  decimal and negative numbers, names with a hyphen or an apostrophe,
  quotes and backslashes, non-ASCII text, an ambiguous prompt.
- `make lint` after every change.

## Example usage

Default paths:

```
uv run python -m src
```

Custom paths:

```
uv run python -m src --input my_prompts.json --output results/out.json
```

An input prompt file:

```
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Reverse the string 'hello'"},
  {"prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"}
]
```

and the output file:

```
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  },
  {
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Hello 34 I'm 233 years old",
      "regex": "\\d+",
      "replacement": "NUMBERS"
    }
  }
]
```

Error example:

```
$ uv run python -m src --input missing.json
Error: cannot read missing.json: ...
```

## Resources

- Qwen team, "Qwen3 Technical Report", arXiv:2505.09388.
- B. Willard and R. Louf, "Efficient Guided Generation for Large Language
  Models", arXiv:2307.09702 (background reading on constrained decoding).
- R. Sennrich, B. Haddow and A. Birch, "Neural Machine Translation of Rare
  Words with Subword Units", arXiv:1508.07909 (byte pair encoding).
- pydantic documentation: https://docs.pydantic.dev
- uv documentation: https://docs.astral.sh/uv/
- PEP 257, docstring conventions: https://peps.python.org/pep-0257/
- flake8: https://flake8.pycqa.org and mypy: https://mypy.readthedocs.io

### Use of AI

Claude (Anthropic) was used as a tutor and pair programmer throughout the
project:

- to explain the theory (constrained decoding, byte-level BPE, how logits
  work) and to plan the steps;
- to draft the code and the tests of `vocabulary.py`, `decoding.py`,
  `arguments.py`, `pipeline.py` and the entry point, which were then read,
  run, questioned and changed during the work;
- to help read error messages and test results and to find the cause of the
  wrong function choices;
- to draft this README, which was then checked against the code.
