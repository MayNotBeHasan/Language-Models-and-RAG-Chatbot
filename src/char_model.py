"""A character bigram language model implemented with PyTorch."""
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

UNK = "<UNK>"

def make_vocab(text):
    return [UNK] + sorted(set(text))

def encode(text, vocab):
    lookup = {char: i for i, char in enumerate(vocab)}
    return torch.tensor([lookup.get(char, 0) for char in text], dtype=torch.long)

def decode(ids, vocab):
    return "".join(vocab[int(i)] if int(i) else "�" for i in ids)

class BigramModel(nn.Module):
    """Each character predicts the distribution of the next character."""
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, x, targets=None):
        logits = self.table(x)
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, start, vocab, count=80, temperature=1.0, seed=0):
        if not start or temperature <= 0 or count < 0:
            raise ValueError("Provide a starter, a positive temperature and a nonnegative count.")
        ids = encode(start, vocab)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(count):
            logits, _ = self(ids[-1:])
            probabilities = torch.softmax(logits[0] / temperature, dim=-1)
            probabilities[0] = 0  # Do not generate the unknown token.
            next_id = torch.multinomial(probabilities, 1, generator=generator)
            ids = torch.cat((ids, next_id))
        return decode(ids.tolist(), vocab)

def train_model(train_text, validation_text, steps=800, seed=42):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    vocab = make_vocab(train_text)
    train = encode(train_text, vocab)
    val = encode(validation_text, vocab)
    if min(len(train), len(val)) < 2:
        raise ValueError("Both splits need at least two characters.")
    model = BigramModel(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    def full_loss(data):
        with torch.no_grad():
            return model(data[:-1], data[1:])[1].item()
    history = [{"step": 0, "train_loss": full_loss(train), "validation_loss": full_loss(val)}]
    before = model.generate("The ", vocab, seed=123)
    for step in range(1, steps + 1):
        positions = torch.randint(len(train) - 1, (128,))
        _, loss = model(train[positions], train[positions + 1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps:
            history.append({"step": step, "train_loss": full_loss(train),
                            "validation_loss": full_loss(val)})
    return model, vocab, history, before

def save_model(model, vocab, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "bigram.pt")
    (directory / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

def load_model(directory):
    directory = Path(directory)
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    model = BigramModel(len(vocab))
    model.load_state_dict(torch.load(directory / "bigram.pt", map_location="cpu", weights_only=True))
    return model.eval(), vocab
