
from dataclasses import dataclass


@dataclass
class ModelConfig:
    # Tokenizer
    vocab_size: int = 8000

    # Transformer architecture
    d_model: int = 128
    num_heads: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    d_ff: int = 512

    # Sequence length
    max_source_length: int = 768
    max_target_length: int = 128

    # Training
    dropout: float = 0.1

    # Special token IDs
    pad_id: int = 3
    bos_id: int = 1
    eos_id: int = 2

    def validate(self):
        assert self.d_model % self.num_heads == 0, (
            "d_model must be divisible by num_heads"
        )

        assert self.vocab_size > 0
        assert self.num_encoder_layers > 0
        assert self.num_decoder_layers > 0
        assert self.max_source_length > 0
        assert self.max_target_length > 0
        assert 0.0 <= self.dropout < 1.0

        assert 0 <= self.pad_id < self.vocab_size
        assert 0 <= self.bos_id < self.vocab_size
        assert 0 <= self.eos_id < self.vocab_size

        return True


# Default model configuration
DEFAULT_CONFIG = ModelConfig()
