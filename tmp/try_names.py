import time

from llm_sdk import Small_LLM_Model
from src.decoding import choose_text, find_token_id, tokens_inside, choose_sequence
from src.loading import load_functions, load_prompts
from src.vocabulary import load_vocabulary

model = Small_LLM_Model()
vocab = load_vocabulary(model.get_path_to_vocab_file())
functions = load_functions("data/input/functions_definition.json")
prompts = load_prompts("data/input/function_calling_tests.json")

names = [function.name for function in functions]
pieces = tokens_inside(vocab, names)
end_id = find_token_id(vocab, "\n")
if end_id is None:
    raise SystemExit("no token for a newline")
print("candidate tokens:", len(pieces), "| newline token id:", end_id)

counter = [0]


def get_logits(ids: list[int]) -> list[float]:
    counter[0] += 1
    return model.get_logits_from_input_ids(ids)


def encode(text: str) -> list[int]:
    return model.encode(text)[0].tolist()


listing = "\n".join(f"- {f.name}: {f.description}" for f in functions)
for item in prompts:
    text = (
        "Choose the function that answers the request.\n"
        "Functions:\n"
        f"{listing}\n"
        f"Request: {item.prompt}\n"
        "Name of the function to call:\n"
    )
    counter[0] = 0
    start = time.perf_counter()
    name = choose_sequence(names, encode(text), get_logits, encode, end_id)
    elapsed = time.perf_counter() - start
    print(f"{elapsed:5.1f}s {counter[0]} calls  {item.prompt!r} -> {name}")