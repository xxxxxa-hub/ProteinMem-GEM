import torch
import torch.nn as nn
from typing import Iterable, List

"""
Reward MLP utilities — self‑contained, no Lightning,  FP16‑ready.
This file lets you
    1. *encode* an amino‑acid sequence (or batch) into the flattened one‑hot
       tensor shape that the original RLXF network expects;
    2. *instantiate* the network architecture (two‑layer MLP with dropout) that
       was used in your previous repo so a checkpoint can be loaded directly;
    3. *run* the network on CUDA / CPU exactly like any nn.Module.
"""

__all__ = [
    "AA_VOCAB",
    "one_hot_encode",
    "batch_encode",
    "RewardMLP",
    "load_reward_mlp",
]

# ---------------------------------------------------------------------------
# 1  Fixed 20‑letter amino‑acid alphabet (no gap) + gap index 20
# ---------------------------------------------------------------------------
AA_VOCAB: str = "ACDEFGHIKLMNPQRSTVWY"  # 20 canonical residues, fixed order
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_VOCAB)}
GAP_IDX   = 20  # used for unknown / padding residues

# ---------------------------------------------------------------------------
# 2  Encoding helpers
# ---------------------------------------------------------------------------

def _encode_single(seq: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """One‑hot encode a *single* sequence → (L, 21) float tensor."""
    L = len(seq)
    out = torch.zeros((L, 21), dtype=dtype)
    for i, aa in enumerate(seq):
        out[i, AA_TO_IDX.get(aa, GAP_IDX)] = 1.0
    return out


def one_hot_encode(seq: str, flatten: bool = True, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Encode one sequence.  If *flatten* is True, return shape (L×21,)."""
    t = _encode_single(seq, dtype)
    return t.flatten() if flatten else t


def batch_encode(seqs: List[str], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Encode a *batch* of sequences (all same length) → (B, L×21)."""
    assert len({len(s) for s in seqs}) == 1, "All sequences must be same length"
    flat = [one_hot_encode(s, flatten=True, dtype=dtype) for s in seqs]
    return torch.stack(flat, 0)

# ---------------------------------------------------------------------------
# 3  Network architecture (matches RLXF MLP but without Lightning)
# ---------------------------------------------------------------------------

class RewardMLP(nn.Module):
    """Two‑layer perceptron with dropout, matches RLXF checkpoint."""

    def __init__(self, seq_len: int, hidden: int = 400, p_dropout: float = 0.1):
        super().__init__()
        self.seq_len = seq_len
        self.lin1 = nn.Linear(seq_len * 21, hidden)
        self.dropout = nn.Dropout(p=p_dropout)
        self.lin2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (B, seq_len×21) **flattened one‑hot**  (float32 / fp16)
        Returns shape (B, 1).
        """
        x = self.lin1(x)
        x = self.dropout(x)
        x = torch.relu(x)
        x = self.lin2(x)
        return x

# ---------------------------------------------------------------------------
# 4  Checkpoint helper
# ---------------------------------------------------------------------------

def _remap_state_dict(sd):
    fixed = {}
    for k, v in sd.items():
        k = k.removeprefix("model.")
        if k.startswith("linear_1."):
            fixed["lin1." + k[9:]] = v          # <- 9 not 8
        elif k.startswith("linear_2."):
            fixed["lin2." + k[9:]] = v
    return fixed

def load_reward_mlp(ckpt_path: str | None,
                    seq_len: int,
                    device="cpu",
                    dtype=torch.float32) -> RewardMLP:         # CPU ⇒ fp32
    model = RewardMLP(seq_len)

    if ckpt_path is not None:
        raw   = torch.load(ckpt_path, map_location="cpu", weights_only=True)   # ← silences warning:contentReference[oaicite:0]{index=0}
        sd    = raw["state_dict"] if "state_dict" in raw else raw
        sd    = _remap_state_dict(sd)                                           # ← **USE THE REMAP**
        # allow embed.* to be dropped
        missing, unexpected = model.load_state_dict(sd, strict=False)           # strict=False is the PyTorch idiom:contentReference[oaicite:1]{index=1}
        if unexpected:
            print("⚠️  skipped tensors:", unexpected)                            # (just embed.*)

    return model.to(device=device, dtype=dtype).eval()

