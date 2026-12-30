"""Legacy GRU model; imported only for authenticated legacy operations."""
import os
from pathlib import Path
from typing import Optional

import torch
from torch import nn

DEVICE = torch.device("cpu")
# The deployed instance has a fraction of one CPU. Avoid oversubscription.
torch.set_num_threads(1)

class TinyLanguageNet(nn.Module):
    """Small character-level GRU. All weights are initialized from scratch."""
    def __init__(self, vocab_size: int, embedding_dim: int = 48, hidden_size: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(embedding_dim, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        out, _ = self.gru(embedded)
        return self.output(out)

class Synth:
    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint
        self.model: Optional[TinyLanguageNet] = None
        self.optimizer = None
        self.vocab = []
        self.stoi = {}
        self.itos = {}
        self.steps = 0
        self.loss = None
        self.checkpoint_error = False
        self.load_checkpoint()

    def prepare(self, text: str):
        chars = sorted(set(text))
        if len(chars) < 2:
            raise ValueError("Training text must contain at least two distinct characters.")
        self.vocab = chars
        self.stoi = {c:i for i,c in enumerate(chars)}
        self.itos = {i:c for c,i in self.stoi.items()}
        self.model = TinyLanguageNet(len(chars)).to(DEVICE)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.003)
        self.steps = 0
        self.loss = None

    def load_checkpoint(self):
        if not self.checkpoint.exists():
            return
        try:
            ckpt = torch.load(self.checkpoint, map_location=DEVICE, weights_only=False)
            self.vocab = ckpt["vocab"]
            self.stoi = {c:i for i,c in enumerate(self.vocab)}
            self.itos = {i:c for c,i in self.stoi.items()}
            self.model = TinyLanguageNet(len(self.vocab)).to(DEVICE)
            self.model.load_state_dict(ckpt["model"])
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.003)
            if ckpt.get("optimizer"):
                self.optimizer.load_state_dict(ckpt["optimizer"])
            self.steps = ckpt.get("steps", 0)
            self.loss = ckpt.get("loss")
        except Exception as exc:
            self.checkpoint_error = True
            self.model = None
            self.optimizer = None
            print("Checkpoint load failed:", exc)

    def save(self):
        if self.model is None:
            return
        torch.save({
            "vocab": self.vocab,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "loss": self.loss
        }, self.checkpoint.with_suffix(".tmp"))
        os.replace(self.checkpoint.with_suffix(".tmp"), self.checkpoint)

    def train(self, text: str, steps: int = 100, seq_len: int = 64, batch_size: int = 16):
        if self.checkpoint_error:
            raise ValueError("Legacy checkpoint failed to load. Restore a verified backup before training.")
        if len(text) <= seq_len + 1:
            raise ValueError(f"Training corpus needs more than {seq_len+1} characters.")
        if self.model is None:
            self.prepare(text)
        elif not set(text).issubset(self.stoi):
            raise ValueError("New characters would reset the legacy model. Existing weights preserved; use compatible text.")
        encoded = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        if len(encoded) <= seq_len + 1:
            raise ValueError(f"Training corpus needs more than {seq_len+1} characters.")
        self.model.train()
        for _ in range(steps):
            starts = torch.randint(0, len(encoded)-seq_len-1, (batch_size,))
            x = torch.stack([encoded[i:i+seq_len] for i in starts])
            y = torch.stack([encoded[i+1:i+seq_len+1] for i in starts])
            logits = self.model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, len(self.vocab)), y.reshape(-1))
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.steps += 1
            self.loss = float(loss.item())
        self.save()
        return self.loss

    @torch.no_grad()
    def generate(self, prompt: str, max_chars: int = 300, temperature: float = 0.8):
        if self.model is None:
            raise ValueError("SYNTH has not been trained yet.")
        self.model.eval()
        prompt = "".join(c for c in prompt if c in self.stoi)
        if not prompt:
            prompt = self.vocab[0]
        ids = torch.tensor([[self.stoi[c] for c in prompt]], dtype=torch.long)
        result = list(prompt)
        for _ in range(max_chars):
            logits = self.model(ids[:, -128:])[:, -1, :]
            logits = logits / max(temperature, 0.05)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            result.append(self.itos[next_id])
            ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
        return "".join(result)
