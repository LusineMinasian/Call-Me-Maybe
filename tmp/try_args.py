import time

from llm_sdk import Small_LLM_Model
from src.arguments import build_tables, generate_arguments
from src.decoding import choose_sequence, find_token_id
from src.loading import load_functions, load_prompts
from src.vocabulary import load_vocabulary

model = Small_LLM_Model()
vocab = load_vocabulary(model.get_path_to_vocab_file())
functions = load_functions("data/input/functions_definition.json")
prompts = load_prompts("data/input/function_calling_tests.json")
tables = build_tables(vocab)
end_id = find_token_id(vocab, "\n")
if end_id is None:
    raise SystemExit("no token for a newline")


def get_logits(ids: list[int]) -> list[float]:
    return model.get_logits_from_input_ids(ids)


def encode(text: str) -> list[int]:
    return model.encode(text)[0].tolist()


names = [f.name for f in functions]
by_name = {f.name: f for f in functions}
listing = "\n".join(f"- {f.name}: {f.description}" for f in functions)

for item in prompts:
    start = time.perf_counter()
    text = (
        "Choose the function that answers the request.\n"
        "Functions:\n"
        f"{listing}\n"
        f"Request: {item.prompt}\n"
        "Name of the function to call:\n"
    )
    name = choose_sequence(names, encode(text), get_logits, encode, end_id)
    arguments = generate_arguments(
        by_name[name], item.prompt, get_logits, encode, tables, end_id
    )
    elapsed = time.perf_counter() - start
    print(f"{elapsed:5.1f}s {item.prompt!r}")
    print(f"       -> {name} {arguments}")
