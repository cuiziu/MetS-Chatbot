# -*- coding: utf-8 -*-
"""
MetS L3 Q&A Generator (Hybrid Conditions, Anti-Overfit, 2025-09-04)

- 난이도 3: '특정 조건/상황' 하에서의 정보(Q&A) 생성
  * 질문: 반드시 구체적 '조건/상황' 포함 (예: 야간근무 중, 이틀 연속 야식 후, 장거리 운전 뒤 등)
  * 답변: 구체 수치/범위 ≥1 (예: mmHg, mg/dL, %, cm, 분/시간/일/주, 회, kg, bpm)
  * 길이: 70~110자
  * 상담사 톤: '서울시 보건소 대사증후군 상담사'
  * 안전장치: 생활습관 중심 질문엔 의사상담 문구 금지 / 약물·질환·고위험 수치 연관 시에만 마지막에 짧게 권유
- 유형: 환자응대 / 자기학습 (교대 순환)
- 조건 다양화: 버킷 70% + 자유 조건 30% + 최근 조건 Jaccard 다양성 + 버킷 상한/최소
- 예시 과적합 방지: 템플릿/버킷 대표어 n-gram Jaccard 컷 + "예시 복붙 금지" 규칙
- 세션 내 중복 제거: 정확/구조/의미
- 자동 저장: N개마다 + 카테고리 종료시 + 최종 종료시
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
from itertools import cycle
from difflib import SequenceMatcher
from numpy.linalg import norm
import openai
from collections import defaultdict, deque

# =========================
# 1) 설정
# =========================
DIFFICULTY = 3

OUTPUT_CSV_PATH = "knowledge_augmented_level3_hybrid_0904.csv"
EMBEDDINGS_CACHE_PATH = "question_embeddings_l3_run_cache.json"

IS_TEST_MODE = False
TEST_MODE_COUNT = 24  # 테스트 시 총 생성 개수

EMBEDDING_MODEL = "text-embedding-3-small"
MODEL_NAME = os.getenv("GEN_MODEL_NAME", "gpt-5-mini")
MAX_GENERATION_RETRIES = 5
MAX_API_CALL_RETRIES = 5
API_CALL_TIMEOUT = 180  # sec

TARGET_COUNTS_PER_CATEGORY = {
    "흡연": 6,
    "스트레스": 6,
    "건강": 6,
    "영양": 6,
    "운동": 3,
    "음주": 3,
}

# 유사도 임계치
SIMILARITY_THRESHOLD = 0.88  # 의미 유사
STRUCTURAL_SIMILARITY_THRESHOLD = 0.58  # 구조 유사

# 숫자/단위 탐지
NUMBER_UNITS = [
    "mmHg",
    "mg/dL",
    "%",
    "cm",
    "분",
    "시간",
    "일",
    "주",
    "회",
    "kcal",
    "kg",
    "bpm",
]

ANSWER_MIN_LEN = 70
ANSWER_MAX_LEN = 110

# 문체 금지 및 모호어
FORBIDDEN_WORDS = {"일반적으로", "또한", "따라서", "게다가", "즉", "결론적으로"}
VAGUE_PHRASES = {"도움이 될 수 있습니다", "권장됩니다", "필요합니다", "중요합니다"}

# 심층·전문 금지어
TECH_TERMS_NOT_ALLOWED = {
    "교감신경",
    "부교감신경",
    "코르티솔",
    "알도스테론",
    "혈관내피",
    "대사경로",
    "지질대사",
    "호르몬 분비",
    "자율신경",
    "대사 조절",
    "트리글리세라이드 합성",
}

# 상투어 컷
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

# 카테고리-지표 자동 태깅
AUTO_METRIC_MAP: Dict[str, List[str]] = {
    "허리둘레": ["허리둘레", "복부", "뱃살", "배둘레", "복부지방", "내장지방", "배꼽"],
    "수축기 혈압": ["수축기", "최고혈압", "혈압", "mmHg"],
    "이완기 혈압": ["이완기", "최저혈압", "mmHg"],
    "혈중 중성지방": ["중성지방", "트리글리세라이드", "기름기", "VLDL"],
    "공복혈당": ["공복혈당", "아침 혈당", "혈당", "mg/dL", "공복"],
    "행동/생활": [
        "수면",
        "잠",
        "근력 운동",
        "걷기",
        "유산소",
        "식습관",
        "야식",
        "교대근무",
        "스트레스",
        "명상",
        "음주",
        "술",
        "금연",
        "흡연",
        "카페인",
        "약물",
        "라면",
        "과일",
        "오메가3",
        "커피",
        "염분",
        "소금",
        "계단",
        "야근",
    ],
}
AUTO_METRICS = list(AUTO_METRIC_MAP.keys())

# =========================
# 2) 조건 버킷 & 분산
# =========================

# 버킷 70% / 자유 30%
BUCKET_PROB = 0.7

# 최근 조건 텍스트 다양성 검증
CONDITION_RECENT_WINDOW = 12
JACCARD_THRESHOLD = 0.45  # 자유 조건의 "새로움" 기준

# 버킷별 균형 제어
BUCKET_MAX_RATIO = 0.34  # 전체 대비 특정 버킷 상한 비율 (편향 컷)
BUCKET_MIN_RATIO = 0.06  # 전체 대비 특정 버킷 최소 비율(가능하면 충족)

CONDITION_BUCKETS: Dict[str, Dict[str, Any]] = {
    "night_shift": {
        "prompt_hint": "야간근무/교대근무로 수면·식사 시간이 흔들린 상황(구체 시간/횟수 1개 포함).",
        "phrases": ["야간근무", "교대근무", "밤샘", "새벽 근무"],
    },
    "late_snack": {
        "prompt_hint": "늦은 밤 야식/간식이 연속된 상황(예: 자정 이후 탄수화물 간식).",
        "phrases": ["야식", "늦은 밤 간식", "자정", "새벽 간식"],
    },
    "alcohol_evening": {
        "prompt_hint": "저녁 시간 소량/중등 음주 후 다음 날(숙취/갈증/수면 부족 동반 가능).",
        "phrases": ["음주", "술자리", "숙취", "와인", "맥주", "소주"],
    },
    "long_drive_travel": {
        "prompt_hint": "장거리 운전/여행으로 장시간 앉아있거나 식사·수면이 어긋난 상황.",
        "phrases": ["장거리 운전", "버스 여행", "기내", "장시간 앉아"],
    },
    "dehydration_heat": {
        "prompt_hint": "더위/탈수/에어컨 과다로 체액 균형이 흔들린 하루(수분 부족).",
        "phrases": ["더위", "탈수", "수분 부족", "에어컨"],
    },
    "high_carb_meal": {
        "prompt_hint": "탄수화물 위주 과식(면/빵/떡/디저트) 후의 반나절.",
        "phrases": ["탄수화물", "과식", "디저트", "빵", "면", "라면"],
    },
    "stress_peak": {
        "prompt_hint": "업무/학업 마감·발표 등 일시적 스트레스가 매우 큰 날.",
        "phrases": ["발표", "마감", "시험", "면접", "보고"],
    },
    "sedentary_day": {
        "prompt_hint": "하루 대부분 앉아 지낸 날(운동·걷기 거의 없음).",
        "phrases": ["오래 앉아", "하루 종일 앉아", "걷기 부족"],
    },
    "cold_illness_mild": {
        "prompt_hint": "가벼운 감기 기운/몸살기(미열/수면 질 저하).",
        "phrases": ["감기", "콧물", "미열", "몸살"],
    },
}

# 버킷 집계
bucket_counts = defaultdict(int)
recent_condition_texts = deque(maxlen=CONDITION_RECENT_WINDOW)


def total_generated_count() -> int:
    return sum(bucket_counts.values())


def bucket_over_cap(name: str, projected_total: int) -> bool:
    if projected_total <= 0:
        return False
    return (bucket_counts[name] + 1) / projected_total > BUCKET_MAX_RATIO


def pick_condition(total_generated: int) -> str:
    total_now = max(total_generated, 1)
    low_buckets = [
        k
        for k in CONDITION_BUCKETS.keys()
        if (bucket_counts[k] / total_now) < BUCKET_MIN_RATIO
    ]
    if low_buckets:
        return random.choice(low_buckets)
    return random.choice(list(CONDITION_BUCKETS.keys()))


def pick_condition_key_or_open(total_generated: int) -> str:
    if random.random() < BUCKET_PROB:
        return pick_condition(total_generated)
    return "__OPEN__"


def question_contains_condition(q: str, cond_key: str) -> bool:
    if cond_key == "__OPEN__":
        return True
    phrases = CONDITION_BUCKETS[cond_key]["phrases"]
    return any(p in q for p in phrases)


def mark_condition_used(cond_key: str):
    if cond_key != "__OPEN__":
        bucket_counts[cond_key] += 1


def extract_condition_span(question: str) -> str:
    q = (question or "").strip()
    m = re.match(
        r"^(.{3,60}?(?:중|때|날|후|전|동안|상황|중에|시에|하면서)[^,.)]*)([,.)]|\s)", q
    )
    if m:
        return m.group(1)
    m2 = re.search(r"\(([^)]{3,60})\)", q)
    if m2:
        return m2.group(1)
    return q[:55]


def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def is_novel_condition(cond_text: str, threshold: float = JACCARD_THRESHOLD) -> bool:
    return all(jaccard(cond_text, prev) < threshold for prev in recent_condition_texts)


# =========================
# 3) OpenAI/임베딩/유틸
# =========================
load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def has_number(text: str) -> bool:
    t = str(text)
    return bool(re.search(r"\d", t) or any(u in t for u in NUMBER_UNITS))


def is_truism(text: str, patterns: List[str]) -> bool:
    return any(re.search(p, str(text)) for p in patterns)


def get_structural_pattern(text: str) -> str:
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
        return True, "유사도 검사 오류", None


def auto_assign_metric(question: str, answer: str) -> str:
    text = f"{question} {answer}"
    best_metric, best_hit = "행동/생활", 0
    for metric, kws in AUTO_METRIC_MAP.items():
        hit = sum(1 for kw in kws if kw in text)
        if hit > best_hit:
            best_metric, best_hit = metric, hit
    return best_metric


# =========================
# 4) 템플릿 & 예시 (L3)
# =========================
DIVERSE_QUESTION_TEMPLATES_L3 = {
    "흡연": [
        "니코틴 대체요법 중 밤새 잠을 설친 다음 날 혈압이 흔들릴까요?",
        "전자담배 사용 중 야식이 잦으면 공복혈당이 달라질까요?",
        "금연 패치 붙인 날 계단 오르기 후 심박 측정은 어떻게 하나요?",
    ],
    "스트레스": [
        "마감 전날 수면 4시간 뒤 오전 혈압을 재면 수치가 달라질까요?",
        "연속 회의로 물을 거의 못 마신 날 심박 측정은 언제가 좋을까요?",
        "장거리 이동 후 발표 당일 아침 공복혈당이 흔들릴 수 있나요?",
    ],
    "건강": [
        "새벽 퇴근 뒤 아침 공복혈당을 재면 기준 판단이 어려울까요?",
        "장시간 앉아 일한 날 허리둘레 재는 위치와 타이밍은?",
        "더운 날 땀을 많이 흘린 뒤 혈압을 잴 때 주의점은?",
    ],
    "영양": [
        "자정 이후 라면과 탄산을 먹은 다음 날 아침 혈압 변화가 있을까요?",
        "빵·디저트를 과식한 저녁 다음 날 공복혈당은 어떻게 보나요?",
        "여행 중 불규칙 식사에서 중성지방 관리는 어떻게 시작하나요?",
    ],
    "운동": [
        "야외 고온에서 빠르게 걷기 후 혈압·심박 측정은 언제가 좋나요?",
        "아침 공복 운동을 늘린 주간 허리둘레는 어떻게 추적하나요?",
        "주말 장거리 라이딩 후 공복혈당이 들쑥날쑥할까요?",
    ],
    "음주": [
        "저녁에 와인 1잔 후 아침 혈압 측정은 언제가 적당할까요?",
        "회식 다음 날 공복혈당이 흔들릴 때 점심 식단은?",
        "가벼운 음주 + 늦은 취침이 허리둘레에 누적 영향이 있나요?",
    ],
}

# ---- 예시 과적합 방지용 n-gram 풀 ----
ANTI_EXAMPLE_TEXTS = []
for _cat, lst in DIVERSE_QUESTION_TEMPLATES_L3.items():
    ANTI_EXAMPLE_TEXTS.extend(lst)


def ngrams(s: str, n: int = 3) -> Set[str]:
    toks = s.strip().split()
    return set(" ".join(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1)))


ANTI_NGRAMS = [ngrams(x, 3) for x in ANTI_EXAMPLE_TEXTS]
NG_JACCARD_CUTOFF = 0.42  # 예시 복붙/근사 복제 컷


def similar_to_examples(q: str) -> bool:
    qn = ngrams(q, 3)
    if not qn:
        return False
    for base in ANTI_NGRAMS:
        inter = len(qn & base)
        union = len(qn | base)
        if union and (inter / union) >= NG_JACCARD_CUTOFF:
            return True
    return False


# =========================
# 5) 프롬프트 빌더 (L3)
# =========================
def build_system_prompt(category: str, qa_type: str, cond_hint: str) -> str:
    examples = random.sample(
        DIVERSE_QUESTION_TEMPLATES_L3[category],
        min(3, len(DIVERSE_QUESTION_TEMPLATES_L3[category])),
    )
    sample_qs = "\n".join([f"- {t}" for t in examples])
    return f"""[역할]
당신은 **'서울시 보건소 대사증후군 상담사'**입니다. 난이도 3 Q&A를 생성하세요.
- 난이도 3: **특정 조건/상황** 하에서 지표/행동의 **측정·판단·관리** 정보를 제공합니다.

[질문 규칙]
- 질문에 **구체 조건/상황**을 반드시 한 문장 포함 (예: 야간근무 중, 장거리 운전 뒤, 자정 이후 야식 후 등)
- 생활 언어로 자연스럽게. 불필요한 약물명/진단명 나열은 피함.
- **예시 과적합 금지**: 아래 예시는 **스타일 참고용**이며, **같은 조건·표현·구조를 그대로 쓰지 말 것**.

[답변 규칙(상담사 톤)]
- **구체 수치/범위 ≥1** 포함 (mmHg, mg/dL, %, cm, 분/시간/일/주, 회, kg, bpm 등).
- **실행 가능한 행동 팁**을 최소 1개 포함(측정 타이밍/빈도, 식사/수면/운동 변경 등).
- 길이: {ANSWER_MIN_LEN}~{ANSWER_MAX_LEN}자.
- 심층 전문용어(교감신경/코르티솔/혈관내피 등), 상투어/모호어 금지.
- **안전장치 규칙(중요)**:
  * **생활습관/행동 중심 질문** → **의사 상담** 문구 **금지**.
  * **약물/질환/고위험 수치 연관 질문** → 필요한 경우에만 **마지막에 보조적으로** “담당 의사와 상의 권장”을 **짧게** 덧붙임.

[조건 힌트]
- {cond_hint}

[참고 질문 예시(복붙 금지)]
{sample_qs}

[출력(JSON)]
{{
  "유형": "{qa_type}",
  "질문": "<특정 조건/상황을 포함한 질문(생활 언어, 예시와 다른 조건·표현·구조로)>",
  "답변": "<수치/범위 + 실행 팁 포함, {ANSWER_MIN_LEN}~{ANSWER_MAX_LEN}자. 의사상담 문구는 규칙에 맞춰 조건부로만>"
}}""".strip()


def build_user_prompt(category: str, qa_type: str, cond_key: str) -> str:
    if cond_key == "__OPEN__":
        hint = (
            "특정 ‘하루의 상황’이나 ‘외부 조건’을 **새로 제시**하세요. "
            "예: 날씨/수분부족/장거리이동/수면패턴 흔들림/새 식습관 변화/직무특성/생활행사/환경 소음·온도 등. "
            "약물명·진단명·검사명 나열은 피하고, 생활어로 한 문장만."
        )
    else:
        hint = CONDITION_BUCKETS[cond_key]["prompt_hint"]
    return (
        f"[지시] '{category}' 카테고리, '{qa_type}' 유형의 **난이도 3 Q&A**를 생성하세요. "
        f"질문에 **특정 조건/상황**을 반드시 포함. 이번 조건 힌트: {hint} "
        f"답변은 **수치/범위 + 실행 팁**을 포함하고, 생활습관 질문에는 **의사 상담 문구 금지**. "
        f"약물/질환/고위험 수치 연관 시에만 **짧게** 의사상담 권유를 보조적으로 붙이세요. "
        f"예시는 스타일만 참고하고, **같은 조건·표현·구조 복제 금지**. "
        f"불필요한 전문용어/상투어 금지, {ANSWER_MIN_LEN}~{ANSWER_MAX_LEN}자."
    )


# =========================
# 6) 검증
# =========================
def is_valid_l3_pair(item: Dict[str, Any]) -> Tuple[bool, str]:
    q = str(item.get("질문", "") or "").strip()
    a = str(item.get("답변", "") or "").strip()
    t = str(item.get("유형", "") or "").strip()

    if not all([q, a, t]):
        return False, "필수 항목 누락"
    if t not in {"환자응대", "자기학습"}:
        return False, "유형 오류"

    # 질문: 조건/상황 포함 여부(휴리스틱)
    cond_flag = any(
        tok in q
        for tok in [
            "중",
            "때",
            "후",
            "전",
            "동안",
            "상황",
            "중에",
            "시에",
            "하면서",
            "다음 날",
            "밤",
            "새벽",
            "자정",
        ]
    )
    if not cond_flag:
        return False, "조건/상황 미포함"

    # 예시 과적합 컷
    if similar_to_examples(q):
        return False, "예시/버킷 표현 과유사"

    # 답변: 길이/수치/금지어
    if not (ANSWER_MIN_LEN <= len(a) <= ANSWER_MAX_LEN):
        return False, f"답변 길이 부적합({len(a)}자)"
    if any(w in a for w in FORBIDDEN_WORDS):
        return False, "문체 금지어"
    if any(tk in q or tk in a for tk in TECH_TERMS_NOT_ALLOWED):
        return False, "전문 용어 노출"
    if not has_number(a):
        return False, "답변 수치/범위 없음"

    # 상투어 컷
    if is_truism(q, TRUISM_QUESTION_PATTERNS):
        return False, "상투적 질문"
    if is_truism(a, TRUISM_PATTERNS):
        return False, "상투적 답변"
    return True, "통과"


# =========================
# 7) OpenAI 호출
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
                ("unsupported_value" in msg)
                or ("does not support" in msg)
                or ("Unsupported value" in msg)
            ) and not stripped_once:
                for k in list(kwargs.keys()):
                    if k in UNSUPPORTED:
                        kwargs.pop(k, None)
                stripped_once = True
                continue
            tqdm.write(f"API 오류 (재시도 {i+1}/{MAX_API_CALL_RETRIES}): {e}")
            time.sleep(1.5**i)
    return None


def generate_level3(
    category: str, qa_type: str, cond_key: str
) -> Optional[Dict[str, Any]]:
    sys_prompt = build_system_prompt(
        category, qa_type, cond_key if cond_key != "__OPEN__" else "자유 조건 제안"
    )
    user_prompt = build_user_prompt(category, qa_type, cond_key)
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
        return json.loads(content) if content else None
    except Exception:
        return None


# =========================
# 8) 파이프라인 + 자동 저장
# =========================
REJECTION_STATS: Dict[str, int] = {}
SAVE_EVERY_N = 5


def bump(reason: str):
    REJECTION_STATS[reason] = REJECTION_STATS.get(reason, 0) + 1


def save_now(rows: List[Dict[str, Any]], path: str):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def safe_generate_and_validate(
    category: str,
    qa_type: str,
    existing_questions: Set[str],
    existing_embeddings: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    total_now = total_generated_count()
    cond_key = pick_condition_key_or_open(total_now)

    for _ in range(MAX_GENERATION_RETRIES):
        data = generate_level3(category, qa_type, cond_key)
        if not data:
            bump("생성 실패/빈 응답")
            continue

        # 클린업
        cleaned = {
            k: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v
            for k, v in data.items()
        }
        q = cleaned.get("질문", "")
        a = cleaned.get("답변", "")
        t = cleaned.get("유형", "")

        if not q or not a:
            bump("질문/답변 누락")
            continue
        if t not in {"환자응대", "자기학습"}:
            bump("유형 오류")
            continue

        # 버킷 조건/자유 조건 다양성
        if cond_key != "__OPEN__":
            projected_total = max(total_now + 1, 1)
            if bucket_over_cap(cond_key, projected_total):
                bump(f"버킷 상한 초과({cond_key})")
                return None
            if not question_contains_condition(q, cond_key):
                bump(f"버킷 조건 미포함({cond_key})")
                continue
        else:
            cond_span = extract_condition_span(q)
            if not is_novel_condition(cond_span, JACCARD_THRESHOLD):
                bump("자유 조건 유사/반복")
                continue

        # 예시 과적합 컷(질문이 예시 n-gram과 과유사하면 재시도)
        if similar_to_examples(q):
            bump("예시/버킷 표현 과유사")
            continue

        # 세션 중복(정확)
        if q.lower() in existing_questions:
            bump("정확 동일 중복")
            continue

        # L3 규칙 검증
        ok, reason = is_valid_l3_pair(cleaned)
        if not ok:
            bump(reason)
            continue

        # 세션 의미/구조 유사 컷
        is_sim, sim_reason, new_emb = is_semantically_similar(
            q, existing_embeddings, SIMILARITY_THRESHOLD
        )
        if is_sim:
            bump(sim_reason or "유사도 초과")
            continue

        # 통과 → 집계/저장
        metric = auto_assign_metric(q, a)
        existing_questions.add(q.lower())
        if new_emb is not None:
            existing_embeddings.append({"question": q, "embedding": new_emb})
        if cond_key == "__OPEN__":
            recent_condition_texts.append(extract_condition_span(q))
        else:
            mark_condition_used(cond_key)

        return {
            "카테고리 1": category,
            "카테고리 2": "전문상담사",
            "유형": t,
            "지표": metric,
            "질문": q,
            "답변": a,
            "난이도": DIFFICULTY,
        }
    return None


# =========================
# 9) 메인
# =========================
def main():
    existing_questions: Set[str] = set()
    existing_embeddings: List[Dict[str, Any]] = []
    new_items: List[Dict[str, Any]] = []

    if IS_TEST_MODE:
        total_target = TEST_MODE_COUNT
        per_cat = max(1, TEST_MODE_COUNT // len(TARGET_COUNTS_PER_CATEGORY))
        target_map = {k: per_cat for k in TARGET_COUNTS_PER_CATEGORY}
    else:
        total_target = sum(TARGET_COUNTS_PER_CATEGORY.values())
        target_map = TARGET_COUNTS_PER_CATEGORY

    print(
        f"🚀 난이도 {DIFFICULTY} 실행(하이브리드 조건 + 예시 과적합 방지): 총 {total_target}개 목표"
    )
    qa_type_cycler = cycle(["자기학습", "환자응대"])

    with tqdm(total=total_target, desc="데이터 증강(L3)", unit="개") as pbar:
        for category, target in target_map.items():
            generated_count = 0
            fails = 0
            max_fails = target * 15
            pbar.set_postfix_str(f"카테고리: {category}")

            while generated_count < target and fails < max_fails:
                try:
                    qa_type = next(qa_type_cycler)
                    item = safe_generate_and_validate(
                        category, qa_type, existing_questions, existing_embeddings
                    )
                    if item:
                        new_items.append(item)
                        generated_count += 1
                        pbar.update(1)
                        fails = 0
                        tqdm.write(
                            f"✅ {category}/{qa_type}: '{item['질문'][:34]}...'  → 지표: {item['지표']}"
                        )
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

            # 카테고리 종료 시 저장
            save_now(new_items, OUTPUT_CSV_PATH)
            if generated_count < target:
                tqdm.write(f"⚠️ {category} 목표 {target} 중 {generated_count}개 생성")

    # 최종 저장
    save_now(new_items, OUTPUT_CSV_PATH)
    print(f"\n✅ 최종 저장 완료: {len(new_items)}개 → {OUTPUT_CSV_PATH}")

    # 세션 임베딩 캐시(선택 저장)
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
