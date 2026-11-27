
import pandas as pd
import sentencepiece as spm

from pathlib import Path


# =====================================
# 1. 경로 및 설정
# =====================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_economic_analysis_v2.csv"
)

TOKENIZER_DIR = ROOT / "tokenizer"

CORPUS_PATH = TOKENIZER_DIR / "tokenizer_corpus.txt"
MODEL_PREFIX = TOKENIZER_DIR / "fin_tokenizer"

VOCAB_SIZE = 8000
CHUNK_SIZE = 5000

TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. 데이터 파일 확인
# =====================================

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Training data not found: {TRAIN_PATH}"
    )

print("===== Tokenizer Training =====")
print("Training data:", TRAIN_PATH)


# =====================================
# 3. 전체 학습 데이터에서 텍스트 추출
# =====================================

total_articles = 0
total_summaries = 0

with open(CORPUS_PATH, "w", encoding="utf-8") as corpus:

    for chunk in pd.read_csv(
        TRAIN_PATH,
        usecols=["article", "summary"],
        chunksize=CHUNK_SIZE
    ):

        for article, summary in chunk[
            ["article", "summary"]
        ].itertuples(index=False, name=None):

            if pd.notna(article):
                article = str(article).strip()

                if article:
                    article = article.replace("\n", " ")
                    article = article.replace("\r", " ")

                    corpus.write(article + "\n")
                    total_articles += 1

            if pd.notna(summary):
                summary = str(summary).strip()

                if summary:
                    summary = summary.replace("\n", " ")
                    summary = summary.replace("\r", " ")

                    corpus.write(summary + "\n")
                    total_summaries += 1


total_texts = total_articles + total_summaries

print("\n===== Corpus Statistics =====")
print("Articles:", total_articles)
print("Summaries:", total_summaries)
print("Total texts:", total_texts)
print("Corpus size:", f"{CORPUS_PATH.stat().st_size:,}", "bytes")

if total_texts == 0:
    raise ValueError("No training text found.")


# =====================================
# 4. SentencePiece BPE 학습
# =====================================

print("\n===== SentencePiece Training =====")

spm.SentencePieceTrainer.train(

    input=str(CORPUS_PATH),

    model_prefix=str(MODEL_PREFIX),

    model_type="bpe",

    vocab_size=VOCAB_SIZE,

    byte_fallback=True,

    character_coverage=0.9995,

    unk_id=0,
    bos_id=1,
    eos_id=2,
    pad_id=3,

    unk_piece="<unk>",
    bos_piece="<s>",
    eos_piece="</s>",
    pad_piece="<pad>",

    hard_vocab_limit=False,

    max_sentence_length=8192,

    shuffle_input_sentence=False,

    num_threads=4
)


# =====================================
# 5. 학습 결과 확인
# =====================================

sp = spm.SentencePieceProcessor(
    model_file=str(MODEL_PREFIX.with_suffix(".model"))
)

actual_vocab_size = sp.get_piece_size()

print("\n===== Tokenizer Verification =====")

print("Requested Vocabulary:", VOCAB_SIZE)
print("Actual Vocabulary:", actual_vocab_size)

print("UNK ID:", sp.unk_id())
print("BOS ID:", sp.bos_id())
print("EOS ID:", sp.eos_id())
print("PAD ID:", sp.pad_id())

assert sp.unk_id() == 0
assert sp.bos_id() == 1
assert sp.eos_id() == 2
assert sp.pad_id() == 3

assert actual_vocab_size > 4

# 실제 뉴스 문장으로 토큰화 확인
test_text = (
    "국내 인공지능 데이터센터의 전력 소비와 "
    "냉각 시스템 효율 개선은 중요한 산업 과제다."
)

encoded = sp.encode(test_text, out_type=int)
decoded = sp.decode(encoded)

print("\n===== Tokenization Test =====")
print("Original:", test_text)
print("Token IDs:", encoded)
print("Decoded:", decoded)
print("Token Count:", len(encoded))

assert decoded == test_text

print("\n===== Training Complete =====")
print("Model:", MODEL_PREFIX.with_suffix(".model"))
print("Vocabulary:", MODEL_PREFIX.with_suffix(".vocab"))
print("Actual Vocabulary Size:", actual_vocab_size)
