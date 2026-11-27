
import torch
import torch.nn as nn

from model.encoder import Encoder
from model.decoder import Decoder
from model.attention import create_padding_mask


class FinGPTTransformer(nn.Module):
    """
    FinGPT-KR Encoder-Decoder Transformer

    Input:
        src: 경제 뉴스 원문 토큰

        tgt: 요약문 입력 토큰

    Output:
        logits: 다음 토큰 예측 점수
    """

    def __init__(self, config):
        super().__init__()

        self.config = config

        # 1. Encoder
        self.encoder = Encoder(config)

        # 2. Decoder
        self.decoder = Decoder(config)

        # 3. Output Projection
        self.output_projection = nn.Linear(
            config.d_model,
            config.vocab_size
        )

    def forward(self, src, tgt):
        """
        src:
            (batch, source_seq_len)

        tgt:
            (batch, target_seq_len)

        Returns:
            logits:
                (batch, target_seq_len, vocab_size)
        """

        # 1. Create source padding mask
        src_mask = create_padding_mask(
            src,
            self.config.pad_id
        )

        # 2. Encoder
        encoder_output = self.encoder(
            src,
            src_mask
        )

        # 3. Decoder
        decoder_output = self.decoder(
            tgt,
            encoder_output,
            src_mask=src_mask
        )

        # 4. Predict vocabulary scores
        logits = self.output_projection(
            decoder_output
        )

        return logits

    def count_parameters(self):
        """
        전체 학습 가능한 파라미터 수 반환
        """

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )


if __name__ == "__main__":
    from model.config import DEFAULT_CONFIG

    config = DEFAULT_CONFIG

    model = FinGPTTransformer(config)

    # Dummy input
    src = torch.randint(
        4,
        config.vocab_size,
        (2, 20)
    )

    tgt = torch.randint(
        4,
        config.vocab_size,
        (2, 10)
    )

    # Forward test
    model.eval()

    with torch.no_grad():
        output = model(src, tgt)

    print("===== FinGPT-KR Model Test =====")
    print("Source shape:", src.shape)
    print("Target shape:", tgt.shape)
    print("Output shape:", output.shape)
    print("Parameters:", f"{model.count_parameters():,}")
    print("Output finite:", torch.isfinite(output).all().item())
