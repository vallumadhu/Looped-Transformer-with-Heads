import torch
from torch import nn
import torch.nn.functional as F

class RotaryPositionalEmbeddings(nn.Module):

    def __init__(self, dim, max_seq_len, base=10000):

        super().__init__()

        freq = 1 / (base ** (torch.arange(0, dim, 2).float() / dim))

        positions = torch.arange(max_seq_len).float()

        angles = torch.outer(positions, freq)

        self.register_buffer(
            "cos", angles.cos()[:, None, :], persistent=False
        )

        self.register_buffer(
            "sin", angles.sin()[:, None, :], persistent=False
        )

    def forward(self, x):

        # x: [B, T, H, D]

        T = x.size(1)

        cos = self.cos[:T]
        sin = self.sin[:T]

        x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)

        out = torch.stack(
            (
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos
            ),
            dim=-1
        )

        return out.flatten(-2).to(x.dtype)

class SwiGLU(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.gate_proj = nn.Linear(embedding_dim, hidden_dim)
        self.up_proj = nn.Linear(embedding_dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)

        x = self.down_proj(gate * up)
        return self.dropout(x)

class CausalSelfAttention(nn.Module):

    def __init__(self, embedding_dim, heads, dropout=0.1, context_window=1024):

        super().__init__()

        assert embedding_dim % heads == 0

        self.heads = heads
        self.head_dim = embedding_dim // heads
        self.dropout = dropout

        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        self.rope = RotaryPositionalEmbeddings(
            dim=self.head_dim,
            max_seq_len=context_window,
            base=10000
        )

    def forward(self, x):

        B, T, D = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.reshape(B, T, self.heads, self.head_dim)
        k = k.reshape(B, T, self.heads, self.head_dim)
        v = v.reshape(B, T, self.heads, self.head_dim)

        # Rotary positional embeddings
        q = self.rope(q)
        k = self.rope(k)

        # [B, T, H, D] -> [B, H, T, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )

        out = out.transpose(1, 2).contiguous().view(B, T, D)

        return self.out_proj(out)

class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, heads, ffn_multiplier=8/3, dropout=0.1, context_window=1024):

        super().__init__()

        self.attention = CausalSelfAttention(
            embedding_dim,
            heads,
            dropout,
            context_window
        )

        self.norm1 = nn.RMSNorm(embedding_dim)
        self.norm2 = nn.RMSNorm(embedding_dim)

        hidden_dim = int(ffn_multiplier * embedding_dim)

        self.feed_forward = SwiGLU(
            embedding_dim,
            hidden_dim,
            dropout
        )

    def forward(self, x):

        x = x + self.attention(self.norm1(x))

        x = x + self.feed_forward(self.norm2(x))

        return x

class LoopHead(nn.Module):

    def __init__(self, embedding_dim, rank, dropout):

        super().__init__()

        self.adapter = nn.Sequential(
            nn.RMSNorm(embedding_dim),
            SwiGLU(
                embedding_dim=embedding_dim,
                hidden_dim=rank,
                dropout=dropout
                )
            )

        self.gate = nn.Parameter(torch.ones(1))

        nn.init.zeros_(self.adapter[1].down_proj.weight)
        nn.init.zeros_(self.adapter[1].down_proj.bias)

    def forward(self, x, transformed):

        h = transformed + self.adapter(transformed)
        return x + self.gate * (h - x)
