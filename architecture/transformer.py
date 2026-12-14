import torch
from torch import nn
from config import ModelConfig,TrainingConfig
from architecture.blocks import TransformerBlock

class LoopHead(nn.Module):

    def __init__(self, embedding_dim, rank, dropout):

        super().__init__()

        self.adapter = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, rank),
            nn.GELU(),
            nn.Linear(rank, embedding_dim),
            nn.Dropout(dropout)
        )

        self.gate = nn.Parameter(torch.ones(1))

        nn.init.zeros_(self.adapter[3].weight)
        nn.init.zeros_(self.adapter[3].bias)

    def forward(self, x, transformed):

        h = transformed + self.adapter(transformed)
        return x + self.gate * (h - x)


class LoopedTransformer(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config
        self.num_loops = config.num_loops

        self.embedding_layer = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=config.pad_idx
        )

        self.position_embedding = nn.Embedding(
            config.context_window,
            config.embedding_dim
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        self.first_transformer_block = self.create_block()
        self.shared_block = self.create_block()
        self.last_transformer_block = self.create_block()

        self.loop_heads = nn.ModuleList([
            LoopHead(
                config.embedding_dim,
                config.adapter_rank,
                config.dropout
            )
            for _ in range(config.num_loops)
        ])

        self.final_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.fc = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Causal attention mask
        mask = torch.triu(
            torch.ones(
                config.context_window,
                config.context_window,
                dtype=torch.bool
            ),
            diagonal=1
        )

        self.register_buffer(
            "causal_mask",
            mask,
            persistent=False
        )

        nn.init.normal_(
            self.embedding_layer.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.normal_(
            self.position_embedding.weight,
            mean=0.0,
            std=0.02
        )

    def create_block(self):

        return TransformerBlock(
            embedding_dim=self.config.embedding_dim,
            heads=self.config.attention_heads,
            ffn_multiplier=self.config.ffn_multiplier,
            dropout=self.config.dropout
        )

    def forward(self, x):

        batch_size, seq_len = x.shape

        if seq_len > self.config.context_window:
            raise ValueError("Context window exceeded")

        positions = torch.arange(
            seq_len,
            device=x.device
        ).unsqueeze(0)

        mask = self.causal_mask[:seq_len, :seq_len]

        x = (
            self.embedding_layer(x)
            + self.position_embedding(positions)
        )

        x = self.embedding_dropout(x)

        x = self.first_transformer_block(x, mask)

        for i in range(self.num_loops):

            transformed = self.shared_block(x, mask)

            x = self.loop_heads[i](x, transformed)

        x = self.last_transformer_block(x, mask)

        x = self.final_norm(x)

        return self.fc(x)

class LoopedTransformer_no_heads(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config
        self.num_loops = config.num_loops

        self.embedding_layer = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=config.pad_idx
        )

        self.position_embedding = nn.Embedding(
            config.context_window,
            config.embedding_dim
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        self.first_transformer_block = self.create_block()
        self.shared_block = self.create_block()
        self.last_transformer_block = self.create_block()

        self.final_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.fc = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Causal attention mask
        mask = torch.triu(
            torch.ones(
                config.context_window,
                config.context_window,
                dtype=torch.bool
            ),
            diagonal=1
        )

        self.register_buffer(
            "causal_mask",
            mask,
            persistent=False
        )

        nn.init.normal_(
            self.embedding_layer.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.normal_(
            self.position_embedding.weight,
            mean=0.0,
            std=0.02
        )

    def create_block(self):

        return TransformerBlock(
            embedding_dim=self.config.embedding_dim,
            heads=self.config.attention_heads,
            ffn_multiplier=self.config.ffn_multiplier,
            dropout=self.config.dropout
        )

    def forward(self, x):

        batch_size, seq_len = x.shape

        if seq_len > self.config.context_window:
            raise ValueError("Context window exceeded")

        positions = torch.arange(
            seq_len,
            device=x.device
        ).unsqueeze(0)

        mask = self.causal_mask[:seq_len, :seq_len]

        x = (
            self.embedding_layer(x)
            + self.position_embedding(positions)
        )

        x = self.embedding_dropout(x)

        x = self.first_transformer_block(x, mask)

        for _ in range(self.num_loops):

            x = self.shared_block(x, mask)

        x = self.last_transformer_block(x, mask)

        x = self.final_norm(x)

        return self.fc(x)


MODEL = LoopedTransformer(ModelConfig())
