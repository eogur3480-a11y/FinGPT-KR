
import math

import torch
import torch.nn as nn

from model.attention import (
    MultiHeadAttention,
    create_padding_mask
)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding

    토큰의 순서 정보를 임베딩 벡터에 추가한다.
    """

    def __init__(self, d_model, max_length=256):
        super().__init__()

        position = torch.arange(
            max_length,
            dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_length, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)

        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """

        seq_len = x.size(1)

        if seq_len > self.pe.size(1):
            raise ValueError(
                "Input sequence exceeds maximum positional encoding length."
            )

        return x + self.pe[:, :seq_len, :]


class FeedForward(nn.Module):
    """
    Position-wise Feed Forward Network
    """

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.network(x)


class EncoderLayer(nn.Module):
    """
    Transformer Encoder Layer
    """

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        dropout
    ):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # 1. Multi-Head Self-Attention
        attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            mask=src_mask
        )

        # 2. Residual Connection + Layer Normalization
        x = self.norm1(
            x + self.dropout1(attention_output)
        )

        # 3. Feed Forward Network
        ff_output = self.feed_forward(x)

        # 4. Residual Connection + Layer Normalization
        x = self.norm2(
            x + self.dropout2(ff_output)
        )

        return x


class Encoder(nn.Module):
    """
    Transformer Encoder

    입력 뉴스 토큰을 문맥 정보가 포함된
    벡터 표현으로 변환한다.
    """

    def __init__(self, config):
        super().__init__()

        self.d_model = config.d_model
        self.pad_id = config.pad_id

        # Token Embedding
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=config.pad_id
        )

        # Positional Encoding
        self.position_encoding = PositionalEncoding(
            d_model=config.d_model,
            max_length=config.max_source_length
        )

        self.dropout = nn.Dropout(config.dropout)

        # Stack Encoder Layers
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                dropout=config.dropout
            )
            for _ in range(config.num_encoder_layers)
        ])

    def forward(self, src, src_mask=None):
        """
        src: (batch, source_seq_len)

        Returns:
            encoder_output:
                (batch, source_seq_len, d_model)
        """

        # 1. Create padding mask
        if src_mask is None:
            src_mask = create_padding_mask(
                src,
                self.pad_id
            )

        # 2. Token Embedding
        x = self.embedding(src)

        # Scale embeddings
        x = x * math.sqrt(self.d_model)

        # 3. Add Positional Encoding
        x = self.position_encoding(x)

        x = self.dropout(x)

        # 4. Pass through Encoder Layers
        for layer in self.layers:
            x = layer(x, src_mask)

        return x
