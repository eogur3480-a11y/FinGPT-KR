
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from inference.generate import load_model, generate_summary
from inference.extractive import extractive_summary, split_sentences


st.set_page_config(
    page_title="FinGPT-KR",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def initialize_model():
    return load_model()


st.title("📊 FinGPT-KR")
st.subheader("한국어 경제·금융 뉴스 분석 모델")

st.write(
    "경제·금융 뉴스 원문을 입력하면 "
    "직접 구현하고 학습한 Transformer 생성형 요약과 "
    "TF-IDF 기반 추출형 요약을 비교할 수 있습니다."
)

st.divider()


# Transformer 모델 로딩
try:
    with st.spinner("FinGPT-KR 모델을 불러오는 중입니다..."):
        model, tokenizer, config = initialize_model()

    st.success("Transformer 모델이 정상적으로 준비되었습니다.")

except Exception as e:
    st.error(f"모델 로딩 실패: {e}")
    st.stop()


# 뉴스 원문 입력
st.markdown("### 📰 경제 뉴스 입력")

article = st.text_area(
    "요약할 뉴스 원문을 입력하세요.",
    height=300,
    placeholder="여기에 경제 뉴스 원문을 입력하세요."
)

num_sentences = st.slider(
    "추출형 요약 문장 수",
    min_value=2,
    max_value=5,
    value=3
)


# 요약 실행
if st.button("뉴스 요약하기", type="primary", use_container_width=True):

    if not article.strip():
        st.warning("뉴스 원문을 입력해 주세요.")

    else:
        original_article = article.strip()

        st.markdown("### 📝 요약 결과 비교")

        col1, col2 = st.columns(2)

        # Transformer 생성형 요약
        with col1:
            st.markdown("#### 🤖 Transformer 생성형 요약")

            with st.spinner("Transformer가 요약문을 생성하고 있습니다..."):
                try:
                    summary = generate_summary(
                        model,
                        tokenizer,
                        original_article,
                        config
                    )

                    if summary and summary.strip():
                        st.info(summary)
                    else:
                        st.warning("요약 결과가 생성되지 않았습니다.")

                except Exception as e:
                    st.error(f"Transformer 요약 오류: {e}")

        # TF-IDF 추출형 요약
        with col2:
            st.markdown("#### 📌 TF-IDF 추출형 요약")

            try:
                extracted = extractive_summary(
                    original_article,
                    num_sentences=num_sentences
                )

                if extracted:
                    st.success(extracted)

                    # 원문과 추출 결과 비교
                    original_sentences = set(
                        split_sentences(original_article)
                    )

                    extracted_sentences = split_sentences(extracted)

                    all_matched = (
                        len(extracted_sentences) > 0
                        and all(
                            sentence in original_sentences
                            for sentence in extracted_sentences
                        )
                    )

                    # 검증 결과 출력
                    if all_matched:
                        st.success(
                            "원문 일치 검증 통과: "
                            "모든 요약 문장이 원문에 존재합니다."
                        )
                    else:
                        st.error(
                            "원문 일치 검증 실패: "
                            "원문과 다른 문장이 발견되었습니다."
                        )

                        for sentence in extracted_sentences:
                            if sentence not in original_sentences:
                                st.write("불일치 문장:", sentence)

                else:
                    st.warning("추출형 요약 결과가 없습니다.")

            except Exception as e:
                st.error(f"추출형 요약 오류: {e}")

        st.caption(
            "생성형 요약은 모델이 새로운 문장을 생성하며, "
            "추출형 요약은 입력 원문에서 핵심 문장을 선택합니다."
        )


st.divider()


# 모델 정보
st.markdown("### ⚙️ 모델 정보")

col1, col2 = st.columns(2)

with col1:
    st.metric("모델 구조", "Encoder-Decoder")

with col2:
    st.metric("학습 파라미터", "4.01M")

st.caption(
    "FinGPT-KR | 자체 구현 Transformer | "
    "무작위 초기 가중치부터 학습"
)

st.warning(
    "주의: Transformer는 제한된 데이터로 학습한 실험용 모델입니다. "
    "생성 결과가 실제 뉴스의 정확한 요약을 보장하지는 않습니다. "
    "추출형 요약은 원문 문장을 선택하는 별도 기능입니다."
)
