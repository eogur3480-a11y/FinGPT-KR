
import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Query, Key, Value projections
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        # Final output projection
        self.out_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        """
        (batch, seq_len, d_model)
        ->
        (batch, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.size()

        x = x.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def forward(
        self,
        query,
        key,
        value,
        mask=None
    ):
        """
        query: (batch, query_len, d_model)
        key:   (batch, key_len, d_model)
        value: (batch, key_len, d_model)

        mask:
            True  = attention allowed
            False = attention blocked
        """

        batch_size = query.size(0)

        # 1. Linear projections
        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)

        # 2. Split into multiple heads
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # 3. Scaled dot-product attention
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scores = scores / math.sqrt(self.head_dim)

        # 4. Apply attention mask
        if mask is not None:
            scores = scores.masked_fill(
                ~mask.bool(),
                torch.finfo(scores.dtype).min
            )

        # 5. Softmax
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        attention_weights = self.dropout(
            attention_weights
        )

        # 6. Weighted sum of values
        context = torch.matmul(
            attention_weights,
            V
        )

        # 7. Combine attention heads
        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size,
            -1,
            self.d_model
        )

        # 8. Final projection
        output = self.out_linear(context)

        return output, attention_weights


def create_padding_mask(sequence, pad_id=3):
    """
    sequence: (batch, seq_len)

    True  = valid token
    False = padding token
    """

    return (sequence != pad_id).unsqueeze(1).unsqueeze(2)


def create_causal_mask(seq_len, device):
    """
    Prevents decoder positions from attending to future tokens.

    Returns:
        (1, 1, seq_len, seq_len)
    """

    mask = torch.tril(
        torch.ones(
            seq_len,
            seq_len,
            device=device,
            dtype=torch.bool
        )
    )

    return mask.unsqueeze(0).unsqueeze(0)
