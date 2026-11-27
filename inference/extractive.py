import math
import re
from collections import Counter


ECONOMIC_KEYWORDS = {
    "경제", "금융", "은행", "한국은행", "기준금리",
    "금리", "물가", "환율", "대출", "예금", "투자",
    "수출", "수입", "증시", "주식", "반도체",
    "인공지능", "데이터센터", "기업", "시장",
    "가계부채", "성장률", "고용", "소비", "경기",
    "엔비디아", "코스닥", "실적"
}


def split_sentences(text):
    """원문을 문장 단위로 분리한다."""
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def tokenize(text):
    return re.findall(r"[가-힣A-Za-z0-9]+", text.lower())


def extractive_summary(article, num_sentences=3):
    """TF-IDF 기반 추출형 요약. 원문 문장만 그대로 반환한다."""

    if not article or not article.strip():
        return ""

    sentences = split_sentences(article)

    if not sentences:
        return ""

    num_sentences = max(1, int(num_sentences))

    if len(sentences) <= num_sentences:
        return "\n\n".join(sentences)

    tokenized = [tokenize(s) for s in sentences]

    document_frequency = Counter()
    term_frequencies = []

    for tokens in tokenized:
        counts = Counter(tokens)
        term_frequencies.append(counts)
        document_frequency.update(set(tokens))

    total = len(sentences)
    scores = []

    for i, (sentence, counts) in enumerate(
        zip(sentences, term_frequencies)
    ):
        word_count = sum(counts.values())

        if word_count == 0:
            scores.append(0.0)
            continue

        tfidf = 0.0

        for word, count in counts.items():
            tf = count / word_count
            idf = math.log(
                (total + 1) / (document_frequency[word] + 1)
            ) + 1
            tfidf += tf * idf

        tfidf /= math.sqrt(word_count)

        keyword_bonus = sum(
            0.12 for word in counts
            if word in ECONOMIC_KEYWORDS
        )
        keyword_bonus = min(keyword_bonus, 0.36)

        position_bonus = 1.0 + 0.25 * (1 - i / total)

        scores.append(
            (tfidf + keyword_bonus) * position_bonus
        )

    ranked = sorted(
        range(total),
        key=lambda i: scores[i],
        reverse=True
    )

    selected = []

    for idx in ranked:
        current = set(tokenized[idx])
        redundant = False

        for previous in selected:
            other = set(tokenized[previous])
            union = current | other
            similarity = (
                len(current & other) / len(union)
                if union else 0
            )

            if similarity > 0.65:
                redundant = True
                break

        if not redundant:
            selected.append(idx)

        if len(selected) == num_sentences:
            break

    selected.sort()

    result_sentences = [sentences[i] for i in selected]

    # 원문에 없는 문장이 포함되면 첫 문장부터 안전하게 대체
    if not all(sentence in sentences for sentence in result_sentences):
        result_sentences = sentences[:num_sentences]

    return "\n\n".join(result_sentences)
