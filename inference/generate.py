
from pathlib import Path

import torch
import sentencepiece as spm

from model.config import DEFAULT_CONFIG, ModelConfig
from model.transformer import FinGPTTransformer


# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "checkpoints" / "subset_best_model_resume.pth"

TOKENIZER_PATH = (
    PROJECT_ROOT / "tokenizer" / "fin_tokenizer.model"
)

DEVICE = torch.device("cpu")


# ==========================================
# 2. Load Model
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    # Load checkpoint
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    # Load model configuration saved during training
    if "config" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain model configuration."
        )

    config = ModelConfig(**checkpoint["config"])

    # Load tokenizer
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(TOKENIZER_PATH)
    )

    # Verify vocabulary size
    tokenizer_vocab_size = tokenizer.get_piece_size()

    if tokenizer_vocab_size != config.vocab_size:
        raise ValueError(
            f"Vocabulary size mismatch: "
            f"Model={config.vocab_size}, "
            f"Tokenizer={tokenizer_vocab_size}"
        )

    # Verify special token IDs
    if tokenizer.bos_id() != config.bos_id:
        raise ValueError("BOS token ID mismatch.")

    if tokenizer.eos_id() != config.eos_id:
        raise ValueError("EOS token ID mismatch.")

    if tokenizer.pad_id() != config.pad_id:
        raise ValueError("PAD token ID mismatch.")

    # Initialize model using checkpoint configuration
    model = FinGPTTransformer(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["valid_loss"])
    print("Vocabulary size:", config.vocab_size)
    print("Model parameters:", f"{model.count_parameters():,}")

    return model, tokenizer, config


# ==========================================
# 3. Encode Input News
# ==========================================

def encode_article(article, tokenizer, config):

    token_ids = tokenizer.encode(
        article,
        out_type=int
    )

    token_ids = token_ids[
        :config.max_source_length - 2
    ]

    token_ids = (
        [config.bos_id]
        + token_ids
        + [config.eos_id]
    )

    return torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE
    )


# ==========================================
# 4. Greedy Decoding
# ==========================================

def generate_summary(
    model,
    tokenizer,
    article,
    config
):

    src = encode_article(
        article,
        tokenizer,
        config
    )

    # Start with BOS token
    generated = torch.tensor(
        [[config.bos_id]],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():

        for _ in range(
            config.max_target_length - 1
        ):

            # Forward pass
            logits = model(
                src,
                generated
            )

            # Get next token scores
            next_token_logits = logits[:, -1, :].clone()

            # Prevent generating BOS and PAD
            next_token_logits[
                :, config.bos_id
            ] = float("-inf")

            next_token_logits[
                :, config.pad_id
            ] = float("-inf")

            # No-repeat 3-gram blocking
            generated_tokens = generated[0].tolist()

            if len(generated_tokens) >= 2:
                prefix = generated_tokens[-2:]
                banned_tokens = set()

                for i in range(len(generated_tokens) - 2):
                    if generated_tokens[i:i + 2] == prefix:
                        banned_tokens.add(generated_tokens[i + 2])

                for token_id in banned_tokens:
                    next_token_logits[:, token_id] = float("-inf")

            # Fallback if all tokens are blocked
            if not torch.isfinite(next_token_logits).any():
                next_token_logits = logits[:, -1, :].clone()
                next_token_logits[:, config.bos_id] = float("-inf")
                next_token_logits[:, config.pad_id] = float("-inf")

            # Greedy decoding
            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            # Append generated token
            generated = torch.cat(
                [generated, next_token],
                dim=1
            )

            # Stop when EOS is generated
            if next_token.item() == config.eos_id:
                break

    # Convert generated IDs to text
    output_ids = generated[0].tolist()

    output_ids = [
        token_id
        for token_id in output_ids
        if token_id not in (
            config.bos_id,
            config.eos_id,
            config.pad_id
        )
    ]

    summary = tokenizer.decode(output_ids)

    return summary


# ==========================================
# 5. Main
# ==========================================

def main():

    print("===== FinGPT-KR Inference =====")

    model, tokenizer, config = load_model()

    print("경제 뉴스 원문을 입력해 주세요.")
    print("종료하려면 exit를 입력하세요.")

    while True:

        print("\n" + "=" * 50)

        article = input("\n뉴스 원문: ").strip()

        if article.lower() == "exit":
            print("FinGPT-KR??醫낅즺?⑸땲??")
            break

        if not article:
            print("?댁뒪 ?먮Ц???낅젰??二쇱꽭??")
            continue

        summary = generate_summary(
            model,
            tokenizer,
            article,
            config
        )

        print("\n[FinGPT-KR ?붿빟 寃곌낵]")
        print(summary)


if __name__ == "__main__":
    main()


