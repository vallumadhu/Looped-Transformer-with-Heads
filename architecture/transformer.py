import torch
import random
from torch import nn
from config import ModelConfig
from architecture.blocks import TransformerBlock, LoopHead
from torchinfo import summary


class LoopedTransformer(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config
        self.max_loops = config.max_loops
        self.num_loop_blocks = config.num_loop_blocks
        self.context_window = config.context_window

        self.embedding_layer = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=config.pad_idx
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        # Entry transformer block
        self.first_transformer_block = self.create_block()

        # Shared recurrent transformer blocks
        self.shared_blocks = nn.ModuleList([
            self.create_block()
            for _ in range(config.num_loop_blocks)
        ])

        # Exit transformer block
        self.last_transformer_block = self.create_block()

        # Independent adapter for each block in each iteration
        self.loop_heads = nn.ModuleList([
            nn.ModuleList([
                LoopHead(
                    config.embedding_dim,
                    config.adapter_rank,
                    config.dropout
                )
                for _ in range(config.num_loop_blocks)
            ])
            for _ in range(config.max_loops)
        ])

        self.final_norm = nn.RMSNorm(config.embedding_dim)

        self.fc = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Initialize token embeddings
        nn.init.normal_(
            self.embedding_layer.weight,
            mean=0.0,
            std=0.02
        )

        with torch.no_grad():
            self.embedding_layer.weight[config.pad_idx].zero_()

    def create_block(self):

        return TransformerBlock(
            embedding_dim=self.config.embedding_dim,
            heads=self.config.attention_heads,
            ffn_multiplier=self.config.ffn_multiplier,
            dropout=self.config.dropout,
            context_window=self.context_window
        )

    def get_num_loops(self, num_loops=None):

        # Explicit override
        if num_loops is not None:

            if (type(num_loops) is not int or not 1 <= num_loops <= self.max_loops):

                raise ValueError(f"num_loops must be between 1 and {self.max_loops}")

            return num_loops

        # Random depth during training
        if self.training:
            return random.choice(self.config.train_loops)

        # Default depth during inference
        return self.config.default_loops

    def forward(self, x, num_loops=None):

        _, seq_len = x.shape

        if seq_len > self.context_window:
            raise ValueError("Context window exceeded")

        num_loops = self.get_num_loops(num_loops)

        # Token embeddings
        x = self.embedding_dropout(self.embedding_layer(x))

        # Entry block
        x = self.first_transformer_block(x)

        # Dynamic recurrent computation ABC ABC ABC ...
        for i in range(num_loops):
            for j in range(self.num_loop_blocks):

                transformed = self.shared_blocks[j](x)

                x = self.loop_heads[i][j](x, transformed)

        # Exit block
        x = self.last_transformer_block(x)

        x = self.final_norm(x)

        return self.fc(x)


MODEL = LoopedTransformer(ModelConfig())

dummy_input = torch.randint(0, ModelConfig.vocab_size,(1, ModelConfig.context_window),dtype=torch.long)
summary(MODEL, input_data=dummy_input)