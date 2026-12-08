import torch
import torch.nn.functional as F

import config as C
from tokenizer import Vocab, tokenize
from model import MiniTransformer


def load_model(device="cpu"):
    ckpt = torch.load(C.CKPT_PATH, map_location=device)
    vocab = Vocab(ckpt["word2id"])
    model = MiniTransformer(**ckpt["model_args"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab


def _prompt_ids(vocab, prompt):
    """Keep known words only; return (ids, unknown_words)."""
    tokens = tokenize(prompt)
    known = [t for t in tokens if t in vocab.word2id]
    unknown = [t for t in tokens if t not in vocab.word2id]
    if not known:
        known = ["the"]                      # fallback start word
    return [vocab.word2id[t] for t in known], unknown


def predict_next(model, vocab, prompt, k=5):
    """Top-k most probable next words with probabilities."""
    device = next(model.parameters()).device
    ids, _ = _prompt_ids(vocab, prompt)
    x = torch.tensor([ids[-model.block_size:]], device=device)
    with torch.no_grad():
        logits, _ = model(x)
    probs = F.softmax(logits[0, -1], dim=-1)
    top = torch.topk(probs, k)
    return [(vocab.id2word[i.item()], p.item()) for p, i in zip(top.values, top.indices)]


def complete_sentence(model, vocab, prompt, max_words=30, temperature=0.7, top_k=8):
    """Continue the prompt until the model produces . ! or ?"""
    device = next(model.parameters()).device
    ids, unknown = _prompt_ids(vocab, prompt)
    stop = {vocab.word2id[p] for p in ".!?" if p in vocab.word2id}
    x = torch.tensor([ids], device=device)
    out = model.generate(x, max_words, temperature, top_k, stop_ids=stop)
    return vocab.decode(out[0].tolist()), unknown


def generate_text(model, vocab, prompt, num_words=100, temperature=0.8, top_k=10):
    """About num_words words, finished at the next sentence end."""
    device = next(model.parameters()).device
    ids, unknown = _prompt_ids(vocab, prompt)
    stop = {vocab.word2id[p] for p in ".!?" if p in vocab.word2id}
    x = torch.tensor([ids], device=device)
    out = model.generate(x, num_words, temperature, top_k)                   # main part
    out = model.generate(out, 25, temperature, top_k, stop_ids=stop)         # finish the sentence
    return vocab.decode(out[0].tolist()), unknown