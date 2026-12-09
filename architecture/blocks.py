from torch import nn

class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, heads, ffn_multiplier=4, dropout=0.1):

        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(
                embedding_dim,
                ffn_multiplier * embedding_dim
            ),
            nn.GELU(),
            nn.Linear(
                ffn_multiplier * embedding_dim,
                embedding_dim
            ),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask):

        h = self.norm1(x)

        attention_out, _ = self.attention(
            h, h, h,
            attn_mask=mask,
            need_weights=False
        )

        x = x + attention_out

        x = x + self.feed_forward(self.norm2(x))

        return x