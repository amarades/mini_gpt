import torch
import config as C
from generate import load_model, predict_next, complete_sentence, generate_text

HELP = """
Type a prompt and press Enter  -> generates ~100 words
/next <text>                   -> top 5 next-word predictions
/complete <text>               -> finish the sentence
/words <n>                     -> change generated length (default 100)
/temp <t>                      -> creativity, 0.3 (safe) to 1.2 (wild)
/help, /quit
"""


def main():
    if not C.CKPT_PATH.exists():
        print("No trained model found. Run:  python train.py")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = load_model(device)
    num_words, temp = 100, 0.8
    print("Mini Transformer ready." + HELP)

    while True:
        try:
            line = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "quit", "exit"):
            break
        if line == "/help":
            print(HELP); continue
        if line.startswith("/words"):
            try:
                num_words = int(line.split()[1]); print(f"Length set to {num_words} words.")
            except (IndexError, ValueError):
                print("Usage: /words 100")
            continue
        if line.startswith("/temp"):
            try:
                temp = float(line.split()[1]); print(f"Temperature set to {temp}.")
            except (IndexError, ValueError):
                print("Usage: /temp 0.8")
            continue

        unknown = []
        if line.startswith("/next"):
            for word, p in predict_next(model, vocab, line[5:]):
                print(f"  {word:<12} {p:.1%}")
        elif line.startswith("/complete"):
            text, unknown = complete_sentence(model, vocab, line[9:], temperature=temp)
            print("AI  >", text)
        else:
            text, unknown = generate_text(model, vocab, line, num_words, temp)
            print("AI  >", text)
        if unknown:
            print(f"(Ignored words not in the dataset: {', '.join(unknown)})")


if __name__ == "__main__":
    main()