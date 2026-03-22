from transformers import AutoTokenizer

tokenizer = None
MAX_TOKENS = 800

def get_tokenizer():
    global tokenizer
    if tokenizer is None:
        print("[INFO] Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    return tokenizer


def token_prune(chunks):
    selected = []
    total = 0
    
    tok = get_tokenizer()

    for c in chunks:
        tokens = len(tok.encode(c["text"]))

        if total + tokens > MAX_TOKENS:
            break

        selected.append(c)
        total += tokens

    return selected