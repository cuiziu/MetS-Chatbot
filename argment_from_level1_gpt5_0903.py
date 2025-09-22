# -*- coding: utf-8 -*-
"""
MetS L1 Q&A Generator (Clean, 2025-09-03)
- 난이도 1: 단일 개념/수치/행동(기준·측정법·횟수·방법) 질문
- 답변: 구체 수치/범위(예: mmHg, mg/dL, cm, %, 분/시간/일/주, 회, kg) ≥ 1
- 선택: 짧은 실행 팁 0~1문장
- 인과/연결 표현(왜/영향/관련/올라/떨어 등) 금지
- HDL/LDL/코르티솔 등 심층·전문 용어 금지
- 구조/의미 유사도 중복 억제(세션 내)
- 자동 저장(5개마다, 카테고리 종료 시, 스크립트 종료 시)
"""

import os
import re
import json
import time
import random
import pandas as pd
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from typing import Dict, Any, Optional, Set, List, Tuple
from difflib import SequenceMatcher
from numpy.linalg import norm
import openai

# =========================
# 1) 설정
# =========================
DIFFICULTY = 1

OUTPUT_CSV_PATH = "knowledge_augmented_level1_final_80_0903.csv"
EMBEDDINGS_CACHE_PATH = "question_embeddings_l1_run_cache.json"

IS_TEST_MODE = False
TEST_MODE_COUNT = 24  # 테스트 시 생성 개수

EMBEDDING_MODEL = "text-embedding-3-small"
MODEL_NAME = os.getenv("GEN_MODEL_NAME", "gpt-5-mini")
MAX_GENERATION_RETRIES = 5
MAX_API_CALL_RETRIES = 5
API_CALL_TIMEOUT = 180  # sec

# 목표 개수(총 80)
TARGET_COUNTS_PER_CATEGORY = {
    "흡연": 16,
    "스트레스": 16,
    "건강": 14,
    "영양": 14,
    "운동": 10,
    "음주": 10,
}

# 유사도 임계치
SIMILARITY_THRESHOLD = 0.86  # 의미 유사
STRUCTURAL_SIMILARITY_THRESHOLD = 0.68  # 구조 유사

# 자동 지표 태깅(대사증후군 관련 핵심 지표 중심)
AUTO_METRIC_MAP: Dict[str, List[str]] = {
    "허리둘레": ["허리둘레", "복부", "뱃살", "배둘레", "복부지방", "내장지방", "배꼽"],
    "수축기 혈압": ["수축기", "최고혈압", "혈압", "혈압계", "mmHg", "커프", "상완"],
    "이완기 혈압": ["이완기", "최저혈압", "mmHg"],
    "혈중 중성지방": ["중성지방", "트리글리세라이드", "기름기"],
    "공복혈당": ["공복혈당", "아침 혈당", "혈당", "mg/dL", "공복"],
    "체중/BMI": ["체중", "BMI", "체지방", "kg", "키", "cm"],
    "일반": ["검사", "측정", "기준", "정상", "주기", "기록"],
}
AUTO_METRICS = list(AUTO_METRIC_MAP.keys())

# 금지 용어(심층·전문)
TECH_TERMS_NOT_ALLOWED_L1 = {
    "교감신경",
    "부교감신경",
    "코르티솔",
    "알도스테론",
    "혈관내피",
    "지질대사",
    "호르몬 분비",
    "자율신경",
    "대사 경로",
    "HDL",
    "LDL",
    "VLDL",
    "트리글리세라이드 합성",
    "인슐린 저항성",
}

# 인과/연결 어휘(질문에서 금지)
CAUSAL_WORDS = {
    "왜",
    "어떻게",
    "영향",
    "관련",
    "올라",
    "떨어",
    "요동",
    "흔들",
    "높아",
    "낮아",
    "나빠",
    "좋아",
    "미치",
    "때문",
    "원인",
    "결과",
}

# 답변 길이
ANSWER_MIN_LEN = 60
ANSWER_MAX_LEN = 110

# 문체 금지/상투어
FORBIDDEN_WORDS = {"일반적으로", "또한", "따라서", "게다가", "즉", "결론적으로"}
TRUISM_PATTERNS = [
    r"규칙적(인)?\s*식사",
    r"골고루\s*먹",
    r"균형\s*잡힌\s*식단",
    r"적절하게\s*운동",
    r"생활습관.*개선",
    r"꾸준히\s*노력",
    r"건강에\s*좋(다|습니다)",
    r"건강에\s*나쁘(다|습니다)",
]
TRUISM_QUESTION_PATTERNS = [
    r"좋(나요|을까요)\?$",
    r"나쁘(나요|까요)\?$",
    r"괜찮(나요|을까요)\?$",
    r"문제\s*없(나요|을까요)\?$",
]

# 숫자/단위 탐지
NUMBER_UNITS = [
    "mmHg",
    "mg/dL",
    "%",
    "cm",
    "mm",
    "분",
    "시간",
    "일",
    "주",
    "회",
    "kcal",
    "kg",
    "m",
]


def _has_number(text: str) -> bool:
    return bool(re.search(r"\d", text) or any(u in text for u in NUMBER_UNITS))


# 내부 톤 힌트(출력엔 노출 X)
STYLE_HINTS = ["표준", "체크형", "숫자요약", "간결체", "부드럽게", "절제된 안내"]

# =========================
# 2) OpenAI 초기화
# =========================
load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =========================
# 3) 템플릿 (대사증후군 L1 전용)
#    - 질문: 단일 개념/측정/기준/방법
#    - 혈압/혈당/허리둘레/중성지방/측정법/생활수칙 중심
# =========================
DIVERSE_QUESTION_TEMPLATES_L1 = {
    "건강": [
        "집에서 혈압을 잴 때 올바른 팔 위치는 어디인가요?",
        "허리둘레는 배꼽 기준으로 어떻게 재나요?",
        "아침 혈당 측정은 식사와 어느 정도 간격을 두고 하나요?",
        "혈압 기록은 어떤 형식으로 적어두는 게 좋나요?",
    ],
    "영양": [
        "라면을 먹는다면 국물은 얼마나 남기는 게 좋나요?",
        "외식할 때 소금을 줄이려면 어떤 선택부터 하면 좋나요?",
        "밥·반찬·과일은 어떤 순서로 먹는 게 좋나요?",
        "단 음료 대신 물 섭취는 어떻게 시작하면 좋나요?",
    ],
    "운동": [
        "걷기를 시작할 때 한 번에 얼마나 걸으면 좋나요?",
        "계단 오르기는 어느 층 정도가 무릎에 무리 없나요?",
        "근력 운동은 일주일에 몇 번이 적당한가요?",
        "운동 전후 스트레칭은 얼마나 하는 게 좋나요?",
    ],
    "스트레스": [
        "혈압을 재기 전 휴식은 어느 정도가 적당한가요?",
        "긴장을 줄이기 위한 호흡은 어떤 리듬으로 하면 좋나요?",
        "잠자기 전 전자기기 사용은 언제 끊는 게 좋나요?",
        "검진 전날 카페인은 어떻게 조절하면 좋나요?",
    ],
    "흡연": [
        "금연 시작일은 어떻게 기록해 두는 게 좋나요?",
        "니코틴 패치는 어느 부위에 붙이는 게 기본인가요?",
        "흡연 대체 행동은 어떤 것부터 시도하면 좋나요?",
        "금연 첫 주 동안 간식 관리는 어떻게 시작하나요?",
    ],
    "음주": [
        "술자리가 있는 날 혈압이나 체중 기록은 언제 하는 게 좋나요?",
        "음주 후 다음 날 물 섭취는 어떻게 시작하면 좋나요?",
        "안주 선택은 어떤 기준으로 고르면 좋나요?",
        "음주 빈도 기록은 어떤 방식이 간단한가요?",
    ],
}


# =========================
# 4) 프롬프트 빌더
# =========================
def build_enhanced_system_prompt(category: str) -> str:
    templates = random.sample(
        DIVERSE_QUESTION_TEMPLATES_L1[category],
        min(3, len(DIVERSE_QUESTION_TEMPLATES_L1[category])),
    )
    sample_qs = "\n".join([f"- {t}" for t in templates])
    tone_hint = random.choice(STYLE_HINTS)
    return f"""[역할]
'서울시 보건소' 대사증후군 Q&A(난이도 1)를 생성합니다.
- 단일 개념/수치/행동(기준·측정법·횟수·방법 등)을 묻고 답합니다.

[질문 규칙]
- 한 가지 주제만 묻습니다.
- **인과/연결 표현 금지**: '왜/영향/관련/올라/떨어' 등 사용 금지.
- 생활 언어 사용. 숫자/범위는 질문에 넣지 않는 것을 기본으로 합니다(필수 아님).
- 예시는 참고만, 표현은 새로 작성.

[답변 규칙]
- **구체 수치/범위 ≥ 1**(mmHg, mg/dL, cm, %, 분/시간/일/주, 회, kg 등).
- 간단한 실행 팁 0~1문장(선택).
- **HDL/LDL/코르티솔 등 심층/전문 용어 금지**.
- 길이: 60~110자.
- 톤 힌트(내부): {tone_hint}

[참고 질문 예시(복붙 금지)]
{sample_qs}

[출력(JSON)]
{{
  "유형": "단일개념",
  "질문": "<단일 주제 질문(인과 표현 금지)>",
  "답변": "<수치/범위 포함 간결한 답변(60~110자)>"
}}""".strip()


def build_user_prompt(category: str) -> str:
    return (
        f"[지시] '{category}' 카테고리 난이도 1 Q&A를 위 형식대로 생성하세요. "
        f"질문은 한 가지 주제만, 답변은 수치/범위 ≥1 포함. 복붙 금지."
    )


# =========================
# 5) 유사도/임베딩/검증
# =========================
def get_structural_pattern(text: str) -> str:
    # 숫자 치환 + 조사 일부 치환으로 구조만 비교
    pattern = re.sub(r"\d+", "[숫자]", text)
    pattern = re.sub(r"(은|는|이|가|을|를|에|의|로|과|와)", "[조사]", pattern)
    return pattern[:160]


def calculate_structural_similarity(a: str, b: str) -> float:
    return SequenceMatcher(
        None, get_structural_pattern(a), get_structural_pattern(b)
    ).ratio()


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    return float(np.dot(v1, v2) / (norm(v1) * norm(v2)))


def get_embedding(text: str) -> List[float]:
    r = client.embeddings.create(input=[text], model=EMBEDDING_MODEL)
    return r.data[0].embedding


def is_semantically_similar(
    new_q: str, existing_embeddings: List[Dict[str, Any]], thr: float
) -> Tuple[bool, str, Optional[List[float]]]:
    try:
        # 구조 유사 먼저
        for item in existing_embeddings:
            s = calculate_structural_similarity(new_q, item["question"])
            if s > STRUCTURAL_SIMILARITY_THRESHOLD:
                return True, f"구조 유사 {s:.2f}", None
        new_emb = get_embedding(new_q)
        for item in existing_embeddings:
            sem = cosine_similarity(new_emb, item["embedding"])
            if sem > thr:
                return True, f"의미 유사 {sem:.2f}", None
        return False, "", new_emb
    except Exception as e:
        tqdm.write(f"유사도 검사 오류: {e}")
        return True, f"유사도 검사 오류", None


def auto_assign_metric(question: str, answer: str) -> str:
    text = f"{question} {answer}"
    best_metric, best_hit = "일반", 0
    for metric, kws in AUTO_METRIC_MAP.items():
        hit = sum(1 for kw in kws if kw in text)
        if hit > best_hit:
            best_metric, best_hit = metric, hit
    return best_metric


def is_truism(text: str, patterns: List[str]) -> bool:
    return any(re.search(p, text) for p in patterns)


# 질문 단일 주제 확인
BEHAVIOR_TERMS = [
    # L1에서 과도한 차단을 피하려고 흡연/음주 용어는 제외(맥락 허용)
    "수면",
    "잠",
    "야근",
    "교대근무",
    "스트레스",
    "명상",
    "카페인",
    "커피",
    "식사",
    "야식",
    "과식",
    "라면",
    "오메가3",
    "걷기",
    "운동",
    "근력",
    "유산소",
    "계단",
    "염분",
    "소금",
    "단 음식",
    "과일",
]
OUTCOME_TERMS = [
    "혈압",
    "수축기",
    "이완기",
    "혈당",
    "공복혈당",
    "아침 혈당",
    "중성지방",
    "콜레스테롤",
    "허리둘레",
    "뱃살",
    "체중",
    "BMI",
    "체지방",
]


def _question_is_single_topic(q: str) -> bool:
    if any(w in q for w in CAUSAL_WORDS):
        return False
    # 행동/상황 + 결과(지표)를 동시에 강하게 묻는 구조 방지
    has_behavior = any(t in q for t in BEHAVIOR_TERMS)
    has_outcome = any(t in q for t in OUTCOME_TERMS)
    if has_behavior and has_outcome:
        return False
    return True


def is_valid_qa_pair(item: Dict[str, Any]) -> Tuple[bool, str]:
    q = item.get("질문", "").strip()
    a = item.get("답변", "").strip()
    t = item.get("유형", "").strip()

    if not all([q, a, t]):
        return False, "필수 항목 누락"
    if t != "단일개념":
        return False, "유형 오류(단일개념 아님)"

    if is_truism(q, TRUISM_QUESTION_PATTERNS):
        return False, "상투적 질문"
    if not _question_is_single_topic(q):
        return False, "질문이 단일 주제 아님"

    if not (ANSWER_MIN_LEN <= len(a) <= ANSWER_MAX_LEN):
        return False, f"답변 길이 부적합({len(a)}자)"
    if any(w in a for w in FORBIDDEN_WORDS):
        return False, "금지어 포함"
    if any(term in q or term in a for term in TECH_TERMS_NOT_ALLOWED_L1):
        return False, "전문 용어 노출(난이도1 위배)"
    if not _has_number(a):
        return False, "답변에 수치/범위 없음"
    if is_truism(a, TRUISM_PATTERNS):
        return False, "당연한 말/상투어"
    return True, "통과"


# =========================
# 6) OpenAI 호출
# =========================
def call_openai_with_retry(**kwargs: Any) -> Optional[Any]:
    stripped_once = False
    UNSUPPORTED = {"temperature", "top_p", "frequency_penalty", "presence_penalty"}

    for i in range(MAX_API_CALL_RETRIES):
        try:
            return client.chat.completions.create(timeout=API_CALL_TIMEOUT, **kwargs)
        except Exception as e:
            msg = str(e)
            if (
                "unsupported_value" in msg
                or "does not support" in msg
                or "Unsupported value" in msg
            ) and not stripped_once:
                for k in list(kwargs.keys()):
                    if k in UNSUPPORTED:
                        kwargs.pop(k, None)
                stripped_once = True
                continue
            tqdm.write(f"API 오류 (재시도 {i+1}/{MAX_API_CALL_RETRIES}): {e}")
            time.sleep(1.5**i)
    return None


def generate_level_qa(category: str) -> Optional[Dict[str, Any]]:
    sys_prompt = build_enhanced_system_prompt(category)
    user_prompt = build_user_prompt(category)
    resp = call_openai_with_retry(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    if not resp:
        return None
    try:
        content = resp.choices[0].message.content
        data = json.loads(content) if content else None
        return data
    except Exception:
        return None


# =========================
# 7) 파이프라인(생성/검증/유사도/저장)
# =========================
REJECTION_STATS: Dict[str, int] = {}


def bump(reason: str):
    REJECTION_STATS[reason] = REJECTION_STATS.get(reason, 0) + 1


SAVE_EVERY_N = 5


def safe_generate_and_validate(
    category: str,
    existing_questions: Set[str],
    existing_embeddings: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    for _ in range(MAX_GENERATION_RETRIES):
        data = generate_level_qa(category)
        if not data:
            bump("생성 실패/빈 응답")
            continue

        data["유형"] = "단일개념"  # 강제 고정

        cleaned = {
            k: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v
            for k, v in data.items()
        }
        q = cleaned.get("질문", "")
        if not q:
            bump("질문 누락")
            continue
        if q.lower() in existing_questions:
            bump("정확 동일 중복")
            continue

        ok, reason = is_valid_qa_pair(cleaned)
        if not ok:
            bump(reason)
            continue

        is_sim, sim_reason, new_emb = is_semantically_similar(
            q, existing_embeddings, SIMILARITY_THRESHOLD
        )
        if is_sim:
            bump(sim_reason or "유사도 초과")
            continue

        metric = auto_assign_metric(cleaned["질문"], cleaned["답변"])

        existing_questions.add(q.lower())
        if new_emb is not None:
            existing_embeddings.append({"question": q, "embedding": new_emb})

        return {
            "카테고리 1": category,
            "카테고리 2": "전문상담사",
            "유형": "단일개념",
            "지표": metric,
            "질문": cleaned["질문"],
            "답변": cleaned["답변"],
            "난이도": DIFFICULTY,
        }
    return None


def save_now(rows: List[Dict[str, Any]], path: str):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")


# =========================
# 8) 메인
# =========================
def main():
    existing_questions: Set[str] = set()  # 이번 세션 내 중복 방지
    existing_embeddings: List[Dict[str, Any]] = []  # 이번 세션 내 의미 중복 방지
    new_items: List[Dict[str, Any]] = []

    if IS_TEST_MODE:
        total_target_count = TEST_MODE_COUNT
        per_cat = max(1, TEST_MODE_COUNT // len(TARGET_COUNTS_PER_CATEGORY))
        target_map = {k: per_cat for k in TARGET_COUNTS_PER_CATEGORY}
    else:
        total_target_count = sum(TARGET_COUNTS_PER_CATEGORY.values())
        target_map = TARGET_COUNTS_PER_CATEGORY

    print(
        f"🚀 난이도 {DIFFICULTY} 실행: 총 {total_target_count}개 목표 (새 데이터셋만 생성)"
    )
    with tqdm(total=total_target_count, desc="데이터 증강", unit="개") as pbar:
        for category, target in target_map.items():
            generated_count = 0
            fails = 0
            max_fails = target * 12

            pbar.set_postfix_str(f"카테고리: {category}")
            while generated_count < target and fails < max_fails:
                try:
                    item = safe_generate_and_validate(
                        category, existing_questions, existing_embeddings
                    )
                    if item:
                        new_items.append(item)
                        generated_count += 1
                        pbar.update(1)
                        fails = 0
                        tqdm.write(
                            f"✅ {category}: '{item['질문'][:30]}...'  → 지표: {item['지표']}"
                        )
                        # 자동 저장(5개마다)
                        if len(new_items) % SAVE_EVERY_N == 0:
                            save_now(new_items, OUTPUT_CSV_PATH)
                            tqdm.write(f"💾 자동 저장: {len(new_items)}개")
                    else:
                        fails += 1
                except RuntimeError as e:
                    tqdm.write(f"치명적 API 오류: {e}")
                    break
                except Exception:
                    time.sleep(0.5)

            # 카테고리 종료 시 한 번 더 저장
            save_now(new_items, OUTPUT_CSV_PATH)
            if generated_count < target:
                tqdm.write(f"⚠️ {category} 목표 {target} 중 {generated_count}개 생성")

    # 최종 저장
    save_now(new_items, OUTPUT_CSV_PATH)
    print(f"\n✅ 최종 저장 완료: {len(new_items)}개 → {OUTPUT_CSV_PATH}")

    # 세션 임베딩 캐시(선택: 다음 실행에서 참고하고 싶다면 로드 로직 추가 가능)
    try:
        with open(EMBEDDINGS_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(existing_embeddings, f, ensure_ascii=False, indent=2)
    except Exception as e:
        tqdm.write(f"임베딩 캐시 저장 실패: {e}")

    if REJECTION_STATS:
        print("\n[거절 사유 요약 Top 15]")
        for k, v in sorted(REJECTION_STATS.items(), key=lambda x: -x[1])[:15]:
            print(f" - {k}: {v}회")


if __name__ == "__main__":
    main()
