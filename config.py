from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "corpus.txt"
CKPT_DIR = BASE_DIR / "checkpoints"
CKPT_PATH = CKPT_DIR / "mini_transformer.pt"

# Model
BLOCK_SIZE = 24      # max words the model sees at once (context window)
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
D_FF = 256        # hidden size inside the feed-forward network
DROPOUT = 0.1

# Training
BATCH_SIZE = 64
LR = 2e-3
VAL_SPLIT = 0.1
MIN_FREQ = 1         # keep every word that appears at least this many times
SEED = 42   
EPOCHS = 20