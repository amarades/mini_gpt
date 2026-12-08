import re
import json

PAD, UNK = "<pad>", "<unk>"


def clean_text(text):
    """Lowercase and remove unusual characters."""
    text = text.lower()
    return re.sub(r"[^a-z0-9'.,!?\s]", " ", text)


def tokenize(text):
    """'The cat sat.' -> ['the', 'cat', 'sat', '.']"""
    return re.findall(r"[a-z0-9']+|[.,!?]", clean_text(text))


class Vocab:
    def __init__(self, word2id):
        self.word2id = word2id
        self.id2word = {i: w for w, i in word2id.items()}

    @classmethod
    def build(cls, text, min_freq=1):
        counts = {}
        for tok in tokenize(text):
            counts[tok] = counts.get(tok, 0) + 1
        word2id = {PAD: 0, UNK: 1}
        for word, c in sorted(counts.items()):
            if c >= min_freq:
                word2id[word] = len(word2id)
        return cls(word2id)

    def __len__(self):
        return len(self.word2id)

    def encode(self, text):
        unk = self.word2id[UNK]
        return [self.word2id.get(t, unk) for t in tokenize(text)]

    def decode(self, ids):
        words = [self.id2word[i] for i in ids if self.id2word[i] not in (PAD, UNK)]
        s = " ".join(words)
        s = re.sub(r"\s+([.,!?])", r"\1", s)                       # no space before punctuation
        s = re.sub(r"(^|[.!?]\s+)([a-z])",
                   lambda m: m.group(1) + m.group(2).upper(), s)   # capitalise sentence starts
        return s

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word2id, f, indent=2)