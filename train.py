import random
import torch
from torch.utils.data import DataLoader

import config as C
from tokenizer import Vocab
from dataset import TextDataset
from model import MiniTransformer


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        _, loss = model(x.to(device), y.to(device))
        total += loss.item()
        n += 1
    return total / max(n, 1)


def main():
    random.seed(C.SEED)
    torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = C.DATA_PATH.read_text(encoding="utf-8")
    vocab = Vocab.build(text, C.MIN_FREQ)
    ids = vocab.encode(text)
    print(f"Tokens: {len(ids)} | Vocabulary size: {len(vocab)} | Device: {device}")

    split = int(len(ids) * (1 - C.VAL_SPLIT))
    train_ds = TextDataset(ids[:split], C.BLOCK_SIZE)
    val_ds = TextDataset(ids[split:], C.BLOCK_SIZE)
    if len(val_ds) == 0:                       # dataset too small for a separate val set
        val_ds = train_ds
    train_loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=C.BATCH_SIZE)

    model_args = dict(
        vocab_size=len(vocab), block_size=C.BLOCK_SIZE, d_model=C.D_MODEL,
        n_heads=C.N_HEADS, n_layers=C.N_LAYERS, d_ff=C.D_FF, dropout=C.DROPOUT,
    )
    model = MiniTransformer(**model_args).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR)
    C.CKPT_DIR.mkdir(exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, C.EPOCHS + 1):
        model.train()
        running, steps = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()
            steps += 1

        train_loss = running / steps
        val_loss = evaluate(model, val_loader, device)
        flag = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state": model.state_dict(),
                        "model_args": model_args,
                        "word2id": vocab.word2id}, C.CKPT_PATH)
            flag = "  <- saved"
        print(f"Epoch {epoch:03d}/{C.EPOCHS} | train {train_loss:.3f} | val {val_loss:.3f}{flag}")

    print(f"Done. Best validation loss: {best_val:.3f}. Model saved to {C.CKPT_PATH}")


if __name__ == "__main__":
    main()