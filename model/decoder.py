
import math

import torch
import torch.nn as nn

from model.attention import (
    MultiHeadAttention,
    create_padding_mask,
    create_causal_mask
)

from model.encoder import (
    PositionalEncoding,
    FeedForward
)


class DecoderLayer(nn.Module):
    """
    Transformer Decoder Layer

    1. Masked Self-Attention
    2. Cross-Attention
    3. Feed Forward Network
    """

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        dropout
    ):
        super().__init__()

        # 1. Masked Self-Attention
        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        # 2. Cross-Attention
        self.cross_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        # 3. Feed Forward
        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x,
        encoder_output,
        tgt_mask=None,
        src_mask=None
    ):
        # 1. Masked Self-Attention
        attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            mask=tgt_mask
        )

        x = self.norm1(
            x + self.dropout1(attention_output)
        )

        # 2. Cross-Attention
        # Query: Decoder
        # Key, Value: Encoder
        cross_output, _ = self.cross_attention(
            query=x,
            key=encoder_output,
            value=encoder_output,
            mask=src_mask
        )

        x = self.norm2(
            x + self.dropout2(cross_output)
        )

        # 3. Feed Forward
        ff_output = self.feed_forward(x)

        x = self.norm3(
            x + self.dropout3(ff_output)
        )

        return x


class Decoder(nn.Module):
    """
    Transformer Decoder

    이전에 생성한 요약 토큰과 Encoder 출력을 이용해
    다음 토큰의 문맥 표현을 계산한다.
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
            max_length=config.max_target_length
        )

        self.dropout = nn.Dropout(config.dropout)

        # Stack Decoder Layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                dropout=config.dropout
            )
            for _ in range(config.num_decoder_layers)
        ])

    def forward(
        self,
        tgt,
        encoder_output,
        src_mask=None,
        tgt_mask=None
    ):
        """
        tgt:
            (batch, target_seq_len)

        encoder_output:
            (batch, source_seq_len, d_model)

        Returns:
            decoder_output:
                (batch, target_seq_len, d_model)
        """

        batch_size, target_len = tgt.shape

        # 1. Create source padding mask
        if src_mask is None:
            raise ValueError(
                "src_mask must be provided to Decoder."
            )

        # 2. Create target padding mask
        tgt_padding_mask = create_padding_mask(
            tgt,
            self.pad_id
        )

        # 3. Create causal mask
        causal_mask = create_causal_mask(
            target_len,
            tgt.device
        )

        # 4. Combine target padding mask and causal mask
        if tgt_mask is None:
            tgt_mask = (
                tgt_padding_mask & causal_mask
            )

        # 5. Token Embedding
        x = self.embedding(tgt)

        x = x * math.sqrt(self.d_model)

        # 6. Positional Encoding
        x = self.position_encoding(x)

        x = self.dropout(x)

        # 7. Pass through Decoder Layers
        for layer in self.layers:
            x = layer(
                x,
                encoder_output,
                tgt_mask,
                src_mask
            )

        return x
