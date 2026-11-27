
import sentencepiece as spm
from pathlib import Path

# 프로젝트 경로
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "tokenizer" / "fin_tokenizer.model"

# 토크나이저 불러오기
sp = spm.SentencePieceProcessor()
sp.load(str(MODEL_PATH))

# 테스트 문장
text = "한국은행이 기준금리를 동결하면서 금융시장의 관심이 집중되고 있다."

# 1. 문장을 토큰으로 분할
pieces = sp.encode(text, out_type=str)

# 2. 문장을 숫자 ID로 변환
token_ids = sp.encode(text, out_type=int)

# 3. 토큰 ID를 다시 문장으로 복원
decoded_text = sp.decode(token_ids)

# 결과 출력
print("===== FinGPT-KR Tokenizer Test =====")

print("\n[원본 문장]")
print(text)

print("\n[토큰 분할 결과]")
print(pieces)

print("\n[토큰 ID]")
print(token_ids)

print("\n[복원된 문장]")
print(decoded_text)

print("\n[토크나이저 정보]")
print("Vocabulary Size:", sp.get_piece_size())
print("UNK ID:", sp.unk_id())
print("BOS ID:", sp.bos_id())
print("EOS ID:", sp.eos_id())
print("PAD ID:", sp.pad_id())

print("\n[복원 테스트]")
if decoded_text == text:
    print("SUCCESS: 원본 문장과 복원 문장이 일치합니다.")
else:
    print("WARNING: 원본 문장과 복원 문장이 다릅니다.")
