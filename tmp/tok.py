from llm_sdk import Small_LLM_Model
from src.loading import load_functions
from src.vocabulary import load_vocabulary

model = Small_LLM_Model()
vocab = load_vocabulary(model.get_path_to_vocab_file())
functions = load_functions("data/input/functions_definition.json")
for f in functions:
    ids = model.encode(f.name)[0].tolist()
    print(f.name, [vocab.text(i) for i in ids])
