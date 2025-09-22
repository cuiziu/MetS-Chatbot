# -*- coding: utf-8 -*-
"""
MetS L2 Q&A Generator (Clean, 2025-09-11) - Async, Single Factor, Final Optimized
- 변경점: 비효율적인 구조적 유사도 검사 로직을 제거하여 일관된 속도 보장
- 수정: 상투적 질문 검사 로직 오류 수정 (2025-09-10)
- 개선: 규칙 동기화 및 동적 프롬프트 주입으로 질문 다양성 강화 (2025-09-10)
- 고도화: 답변 재작성, 안티-패터닝, 행동어 확장으로 편중 현상 및 패턴 반복 해결 (2025-09-10)
- 최종 개선: 질문 구조 다양성 확보를 위한 '질문 청사진(Blueprint)' 방식 도입 (2025-09-11)
- 긴급 수정: 특정 키워드 편중 현상 해결을 위한 'TOPIC_POOLS' 세분화 (2025-09-11)
"""

import os
import re
import json
import time
import random
import pandas as pd
import numpy as np
from tqdm.asyncio import tqdm
from dotenv import load_dotenv
from typing import Dict, Any, Optional, Set, List, Tuple
from itertools import cycle
from difflib import SequenceMatcher
from numpy.linalg import norm
import openai
import asyncio

# =========================
# 1) 설정
# =========================
DIFFICULTY = 2
OUTPUT_CSV_PATH = (
    "knowledge_augmented_level2_single_factor_0911_final_v2.csv"  # 파일명 변경
)
EMBEDDINGS_CACHE_PATH = "question_embeddings_l2_single_factor_cache.json"

IS_TEST_MODE = False
TEST_MODE_COUNT = 24

BATCH_SIZE = 10
API_CALL_TIMEOUT = 60

EMBEDDING_MODEL = "text-embedding-3-small"
MODEL_NAME = os.getenv("GEN_MODEL_NAME", "gpt-5-mini")
MAX_API_CALL_RETRIES = 5

TARGET_COUNTS_PER_CATEGORY = {
    "흡연": 10,
    "스트레스": 10,
    "건강": 9,
    "영양": 9,
    "운동": 6,
    "음주": 6,
}

SIMILARITY_THRESHOLD = 0.92

# (기존 설정값들은 생략 - 원본 코드와 동일)
QUESTION_FORBIDDEN_TERMS = {
    "콜레스테롤",
    "HDL",
    "LDL",
    "중성지방",
    "수축기",
    "이완기",
    "트리글리세라이드",
}
AUTO_METRIC_MAP: Dict[str, List[str]] = {
    "허리둘레": ["허리둘레", "복부", "뱃살", "배둘레", "복부지방", "내장지방", "배꼽"],
    "수축기 혈압": ["수축기", "최고혈압", "혈압", "혈압이 올라", "혈압이 높", "mmHg"],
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
TECH_TERMS_NOT_ALLOWED_L2 = {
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
TECH_TERMS_ALLOWED_SELF = {
    "나트륨",
    "염분",
    "당 흡수",
    "인슐린 민감도",
    "지질",
    "체지방",
    "복부비만",
}
L2_LAY_CAUSE_HINTS = {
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
}
ANSWER_MIN_LEN = 70
ANSWER_MAX_LEN = 110
FORBIDDEN_WORDS = {"일반적으로", "또한", "따라서", "게다가", "즉", "결론적으로"}
VAGUE_PHRASES = {"도움이 될 수 있습니다", "권장됩니다", "필요합니다", "중요합니다"}
PATIENT_TONE_PATTERNS = [
    r"습니다",
    r"해요",
    r"하세요",
    r"권합니다",
    r"도움이 됩니다",
    r"점검해 보세요",
    r"알아두세요",
    r"권장합니다",
]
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
BEHAVIOR_TERMS = [
    "수면",
    "잠",
    "야근",
    "교대근무",
    "스트레스",
    "명상",
    "금연",
    "흡연",
    "음주",
    "술",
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
    "걱정",
    "불안감",
    "갈등",
    "감정 억제",
    "스마트폰 사용",
    "소셜미디어",
    "야외 활동",
    "휴식",
    "취미",
    "대인 관계",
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
    "좋은 콜레스테롤",
    "허리둘레",
    "뱃살",
    "체중",
    "인슐린 민감도",
    "당 흡수",
    "체지방",
    "복부비만",
]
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
]
TIP_HINTS = [
    "하세요",
    "해 보세요",
    "권장합니다",
    "줄이",
    "늘리",
    "유지",
    "중단",
    "측정",
    "기록",
    "확인",
    "점검",
    "선택",
    "바꾸",
    "걸으",
    "재세요",
    "관리",
]


# ▼▼▼ [개선] 키워드 편중 현상 해결을 위해 TOPIC_POOLS를 카테고리별로 세분화합니다. ▼▼▼
TOPIC_POOLS = {
    "behavior": {
        "흡연": ["금연 시도", "전자담배 사용", "간헐적 흡연", "취침 전 흡연"],
        "스트레스": [
            "만성적인 업무 스트레스",
            "사소한 일에 대한 걱정",
            "명상이나 심호흡",
            "대인관계 갈등",
        ],
        "건강": ["수면 부족", "불규칙한 수면 패턴", "야간 근무", "낮잠 자는 습관"],
        "영양": [
            "짠 음식 섭취",
            "야식 먹는 습관",
            "과일 위주의 식사",
            "오메가3 섭취",
            "아침 식사 거르기",
        ],
        "운동": [
            "근력 운동",
            "식후 걷기",
            "계단 이용",
            "고강도 인터벌 운동",
            "주말에만 하는 운동",
        ],
        "음주": ["잦은 음주", "폭음하는 습관", "금주", "매일 마시는 반주"],
    },
    "outcome": {
        # 각 카테고리에 특화된 결과 지표
        "흡연": ["혈압", "혈관 건강", "아침 컨디션", "피부 상태"],
        "스트레스": ["혈압 변동", "수면의 질", "공복 혈당", "만성 피로감"],
        "건강": ["아침 공복 혈당", "수면 후 개운함", "몸의 붓기", "하루 중 피로도"],
        "영양": ["허리둘레", "뱃살", "식후 혈당 변화", "중성지방 수치"],
        "운동": [
            "체지방률",
            "근육량",
            "계단을 오를 때의 숨 가쁨",
            "인슐린 민감도",
        ],  # '인슐린 민감도'는 여기에만!
        "음주": ["다음 날 혈압", "중성지방", "체중 증가", "수면의 질 저하"],
        # 모든 카테고리에서 공통적으로 사용할 수 있는 일반적인 결과
        "공통": ["몸무게 변화", "전반적인 컨디션", "혈액 순환", "에너지 수준"],
    },
}
# ▲▲▲ [개선] 종료 ▲▲▲

QUESTION_BLUEPRINTS = [
    "혹시 {behavior}이/가 {outcome}에 영향을 준다는 이야기가 있던데, 사실인가요?",
    "{behavior} 습관과 {outcome} 사이에는 어떤 직접적인 관련이 있나요?",
    "만약 {behavior}을/를 꾸준히 한다면, {outcome}이/가 달라질 수도 있나요?",
    "{behavior}을/를 중단하면 {outcome} 개선에 얼마나 효과가 있나요?",
    "일상에서 {behavior}을/를 자주 하는 편인데, 이것이 {outcome}을/를 높이는 원인이 될 수 있나요?",
    "{behavior}과/와 {outcome}의 상관관계에 대해 구체적으로 알고 싶어요.",
    "제가 {behavior}을/를 하는데, 이것 때문에 {outcome}이/가 나빠질 수 있는지 궁금합니다.",
]


# =========================
# 2) OpenAI 및 함수 정의
# =========================
load_dotenv()
client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _has_number(text: str) -> bool:
    return bool(re.search(r"\d", text) or any(u in text for u in NUMBER_UNITS))


def _has_tip(text: str) -> bool:
    return any(h in text for h in TIP_HINTS)


def _non_trivial_self_question(q: str) -> bool:
    return any(t in q for t in BEHAVIOR_TERMS) and any(t in q for t in OUTCOME_TERMS)


# =========================
# 3) 템플릿 (기존과 동일)
# =========================
DIVERSE_QUESTION_TEMPLATES_L2 = {
    "흡연": [
        "담배를 끊는 것만으로도 혈압이 점차 좋아질 수 있나요?",
        "전자담배 사용과 혈관 건강은 어떤 연관이 있나요?",
        "담배를 피우는 습관이 뱃살을 늘리는 원인이 되기도 하나요?",
    ],
    "스트레스": [
        "긴장을 많이 하는 날에는 혈당이 평소보다 더 흔들릴 수 있나요?",
        "오랫동안 스트레스를 받으면 그것 때문에 허리둘레가 늘어날 수도 있나요?",
        "꾸준한 명상이 혈압 안정에 긍정적인 변화를 가져오나요?",
    ],
    "건강": [
        "수면의 질이 다음 날 혈압 수치와도 관계가 있나요?",
        "잠을 부족하게 자면 아침 공복 혈당이 올라갈 수 있나요?",
        "야간 근무를 하면 혈압이나 혈당 같은 지표들이 안 좋아지나요?",
    ],
    "영양": [
        "평소 식단이 짠 편인데, 이것이 혈압에 영향을 미칠까요?",
        "늦은 밤에 먹는 과일이 아침 혈당 수치와 관련 있나요?",
        "오메가3를 챙겨 먹는 것이 혈액 속 기름기 수치를 낮추는 데 도움이 되나요?",
    ],
    "운동": [
        "근력 운동량과 복부 지방 감소는 서로 연관이 있나요?",
        "밥 먹고 잠깐씩 걷는 습관이 혈당 관리에 정말 효과가 있나요?",
        "엘리베이터 대신 계단을 이용하면 혈압을 낮추는 데 도움이 될까요?",
    ],
    "음주": [
        "음주가 다음 날 혈압을 불안정하게 만드나요?",
        "매일 저녁 마시는 맥주 한 잔과 허리둘레 증가는 관련이 있나요?",
        "술을 끊으면 혈당 수치가 안정되기까지 얼마나 걸리나요?",
    ],
}


# =========================
# 4) 프롬프트 빌더
# =========================
def build_enhanced_system_prompt(category: str, qa_type: str) -> str:
    examples = random.sample(
        DIVERSE_QUESTION_TEMPLATES_L2[category],
        min(3, len(DIVERSE_QUESTION_TEMPLATES_L2[category])),
    )
    sample_qs = "\n".join([f"- {t}" for t in examples])
    if qa_type == "환자응대":
        type_rules = f"""[유형=환자응대 톤]
- 말투: 자연스러운 생활 말투, 완곡한 마무리(예: '~해 보세요', '~가 좋습니다').
- **질문 규칙**:
  - **절대 수치/범위 포함 금지.**
  - **절대 전문 지표 용어({', '.join(sorted(QUESTION_FORBIDDEN_TERMS))}) 포함 금지.** 대신 '혈관 건강', '몸 상태' 등 쉬운 표현 사용.
- **답변 규칙**:
  - **규칙 1: 구체적인 수치/범위가 최소 1개 이상 반드시 포함되어야 합니다.**
  - **규칙 2: '어떻게 해야 하는지'에 대한 실행 가능한 행동 팁이 최소 1개 이상 반드시 포함되어야 합니다.**
- 금지 용어: {', '.join(sorted(TECH_TERMS_NOT_ALLOWED_L2))}"""
    else:
        type_rules = f"""[유형=자기학습 톤]
- 말투: 생활어 기반 전문가 톤.
- **질문 규칙**:
  - 행동과 결과 지표의 인과관계가 명확해야 함.
  - **수치/범위는 질문에 넣지 않는 것을 권장.**
- **답변 규칙**:
  - **구체적인 수치/범위가 최소 1개 이상 반드시 포함되어야 합니다.** (행동 팁은 선택 사항)
- 허용/금지 용어:
  - 일부 허용: {', '.join(sorted(TECH_TERMS_ALLOWED_SELF))}
  - 절대 금지: {', '.join(sorted(TECH_TERMS_NOT_ALLOWED_L2))}"""
    return f"""[역할]
'서울시 보건소' 대사증후군 상담 Q&A(난이도 2)를 생성합니다.
- 난이도 2: **하나의 특정 행동(원인)**이 **하나의 건강 지표(결과)**에 미치는 직접적인 영향을 묻고 답하는 형식입니다.
[핵심 규칙]
- **'하나의 원인 → 하나의 결과'** 구조를 반드시 지켜야 합니다. (예: O '음주가 중성지방에 미치는 영향' / X '회식 때 술과 고기를 같이 먹었을 때')
- **답변 길이**: {ANSWER_MIN_LEN}~{ANSWER_MAX_LEN}자로 엄격히 제한됩니다.
- **금지 부사**: 답변에 '일반적으로, 또한, 따라서, 게다가' 같은 단어는 사용하지 마세요.
{type_rules}
[참고 질문 예시 (절대 따라하지 말 것)]
{sample_qs}
[출력 형식 (JSON)]
{{
  "유형": "{qa_type}",
  "질문": "<규칙을 준수한 질문 생성>",
  "답변": "<규칙을 준수한 답변 생성>"
}}""".strip()


def build_user_prompt(
    category: str, qa_type: str, recent_questions: List[str] = None
) -> str:
    # 1. 카테고리에 맞는 주제어 선택
    behavior = random.choice(TOPIC_POOLS["behavior"].get(category, []))

    # ▼▼▼ [개선] 카테고리별 outcome 풀과 공통 풀을 조합하여 다양성 확보 ▼▼▼
    category_specific_outcomes = TOPIC_POOLS["outcome"].get(category, [])
    common_outcomes = TOPIC_POOLS["outcome"]["공통"]
    combined_outcomes = category_specific_outcomes + common_outcomes
    if not combined_outcomes:  # 혹시 모를 예외 처리
        combined_outcomes = ["건강 상태"]
    outcome = random.choice(combined_outcomes)
    # ▲▲▲ [개선] 종료 ▲▲▲

    # 2. 질문 청사진(구조) 선택 및 뼈대 생성
    blueprint = random.choice(QUESTION_BLUEPRINTS)
    base_question = blueprint.format(behavior=behavior, outcome=outcome)

    # 3. 안티-패터닝 프롬프트 추가
    anti_pattern_prompt = ""
    if recent_questions:
        examples = "\n".join(f"- {q}" for q in recent_questions)
        anti_pattern_prompt = f"\n[최근 생성된 질문들 (절대 따라하지 말 것)]\n{examples}\n**위와 같은 질문 구조나 표현은 피해서 새롭게 생성하세요.**"

    # 4. 최종 프롬프트 조합
    tail = (
        "질문엔 수치/범위 없이, 답변은 수치+행동팁 모두 포함"
        if qa_type == "환자응대"
        else "질문엔 수치/범위가 없어도 됨, 답변은 수치/범위 필수(팁 선택), 당연한 질문 금지"
    )

    return (
        f"[지시] '{category}' 카테고리, '{qa_type}' 유형의 **난이도 2 Q&A**를 생성하세요.\n"
        f"아래의 **[질문 뼈대]**를 바탕으로, 훨씬 더 자연스럽고 창의적인 최종 질문으로 완성해주세요. "
        f"단, 핵심 의미( '{behavior}'와(과) '{outcome}'의 관계)는 유지해야 합니다."
        f'\n\n[질문 뼈대]\n"{base_question}"\n'
        f"{anti_pattern_prompt}"
        f"\n[추가 규칙]\n반드시 '하나의 원인 -> 하나의 결과' 규칙을 지켜주세요. {tail}. 복붙 금지, 문장은 자연스럽게."
    )


# =========================
# 5) 검증 및 기타 함수 (기존과 동일)
# =========================
async def get_embeddings(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    try:
        response = await client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
        return [item.embedding for item in response.data]
    except Exception as e:
        tqdm.write(f"임베딩 API 오류: {e}")
        return [[] for _ in texts]


def auto_assign_metric(question: str, answer: str) -> str:
    text, best_metric, best_hit = f"{question} {answer}", "행동/생활", 0
    for metric, kws in AUTO_METRIC_MAP.items():
        hit = sum(1 for kw in kws if kw in text)
        if hit > best_hit:
            best_metric, best_hit = metric, hit
    return best_metric


def is_valid_qa_pair(item: Dict[str, Any]) -> Tuple[bool, str]:
    q, a, qa_type = (
        item.get("질문", "").strip(),
        item.get("답변", "").strip(),
        item.get("유형", "").strip(),
    )
    if not all([q, a, qa_type]):
        return False, "필수 항목 누락"
    if qa_type not in {"환자응대", "자기학습"}:
        return False, "유형 오류"
    if not (ANSWER_MIN_LEN <= len(a) <= ANSWER_MAX_LEN):
        return False, f"답변 길이 부적합({len(a)}자)"
    if any(w in a for w in FORBIDDEN_WORDS):
        return False, "금지어 포함"
    if any(term in q or term in a for term in TECH_TERMS_NOT_ALLOWED_L2):
        return False, "전문 용어 노출"
    if any(term in q for term in QUESTION_FORBIDDEN_TERMS):
        return False, "질문에 전문 지표 용어 포함"
    if not any(h in f"{q} {a}" for h in L2_LAY_CAUSE_HINTS):
        return False, "생활 인과감 부족"
    if qa_type == "환자응대":
        if not _has_number(a):
            return False, "환자응대 답변 수치/범위 없음"
        if not _has_tip(a):
            return False, "환자응대 답변 행동 팁 없음"
        if not any(re.search(p, a) for p in PATIENT_TONE_PATTERNS):
            return False, "환자응대 톤 불충분"
    else:  # 자기학습
        if not _non_trivial_self_question(q):
            return False, "자기학습 질문 인과/쌍 개념 불충분"
        if not _has_number(a):
            return False, "자기학습 답변 수치/범위 없음"
    if any(p in a for p in VAGUE_PHRASES) and not _has_tip(a):
        return False, "모호 표현 보완 부족(행동 팁 없음)"
    if any(re.search(p, q) for p in TRUISM_QUESTION_PATTERNS):
        return False, "상투적 질문"
    if any(re.search(p, a) for p in TRUISM_PATTERNS):
        return False, "당연한 말/상투어"
    return True, "통과"


async def call_openai_with_retry(**kwargs: Any) -> Optional[Any]:
    for i in range(MAX_API_CALL_RETRIES):
        try:
            return await client.chat.completions.create(
                timeout=API_CALL_TIMEOUT, **kwargs
            )
        except Exception as e:
            tqdm.write(f"API 오류 (재시도 {i+1}/{MAX_API_CALL_RETRIES}): {e}")
            await asyncio.sleep(1.5**i)
    return None


async def generate_level_qa(
    category: str, qa_type: str, recent_questions: List[str] = None
) -> Optional[Dict[str, Any]]:
    sys_prompt, user_prompt = build_enhanced_system_prompt(
        category, qa_type
    ), build_user_prompt(category, qa_type, recent_questions)
    resp = await call_openai_with_retry(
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


async def _rewrite_answer_for_patient_tone(
    question: str, original_answer: str
) -> Optional[str]:
    rewrite_prompt = f"""[지시]
다음은 사용자의 질문과 AI가 생성한 초안 답변입니다. 답변이 환자에게 전달하기에 충분히 친절하지 않거나, 구체적인 행동 팁 또는 수치가 빠져있습니다. 아래 세 가지 규칙을 반드시 준수하여 답변을 재작성해주세요.
1.  **친절하고 부드러운 말투**로 수정하세요. (예: ~해 보세요, ~것이 좋습니다)
2.  답변에 **구체적인 숫자나 범위(예: %, cm, 분, 횟수 등)를 최소 1개** 반드시 포함하세요.
3.  환자가 **바로 실천할 수 있는 행동 팁을 최소 1개** 반드시 포함하세요.
4.  전체 답변 길이는 **70자에서 110자 사이**로 맞춰주세요.
[사용자 질문]
{question}
[부적절한 초안 답변]
{original_answer}
[재작성된 답변 (JSON 형식)]
{{ "답변": "<규칙에 맞게 재작성된 최종 답변>" }}"""
    resp = await call_openai_with_retry(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": rewrite_prompt}],
        response_format={"type": "json_object"},
    )
    if not resp:
        return None
    try:
        content = resp.choices[0].message.content
        data = json.loads(content) if content else {}
        return data.get("답변")
    except Exception:
        return None


REJECTION_STATS: Dict[str, int] = {}


def bump(reason: str, count: int = 1):
    REJECTION_STATS[reason] = REJECTION_STATS.get(reason, 0) + count


SAVE_EVERY_N = 10


def save_now(rows: List[Dict[str, Any]], path: str):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")


IS_DEBUG_MODE = True


async def main():
    existing_questions: Set[str] = set()
    existing_embeddings: List[Dict] = []
    new_items: List[Dict[str, Any]] = []

    total_target = (
        TEST_MODE_COUNT if IS_TEST_MODE else sum(TARGET_COUNTS_PER_CATEGORY.values())
    )
    target_map = (
        TARGET_COUNTS_PER_CATEGORY
        if not IS_TEST_MODE
        else {
            k: max(1, TEST_MODE_COUNT // len(TARGET_COUNTS_PER_CATEGORY))
            for k in TARGET_COUNTS_PER_CATEGORY
        }
    )

    print(
        f"🚀 난이도 {DIFFICULTY} 단일 요인 Q&A 생성 시작 (디버그 모드): 총 {total_target}개 목표"
    )
    qa_type_cycler = cycle(["자기학습", "환자응대"])

    with tqdm(total=total_target, desc="데이터 증강", unit="개") as pbar:
        for category, target in target_map.items():
            generated_count_cat = 0
            pbar.set_postfix_str(f"카테고리: {category}")
            while generated_count_cat < target:
                num_to_generate = min(BATCH_SIZE, target - generated_count_cat)
                recent_qs_for_prompt = [item["질문"] for item in new_items[-3:]]
                generation_tasks = [
                    generate_level_qa(
                        category, next(qa_type_cycler), recent_qs_for_prompt
                    )
                    for _ in range(num_to_generate)
                ]
                generated_results = await asyncio.gather(*generation_tasks)

                valid_candidates, rewrite_tasks, rewrite_map = [], [], {}
                for i, data in enumerate(generated_results):
                    if not data or not data.get("질문"):
                        bump("생성 실패/빈 응답")
                        continue
                    q = data["질문"].strip()
                    if q.lower() in existing_questions:
                        bump("정확 동일 중복")
                        continue
                    ok, reason = is_valid_qa_pair(data)
                    if ok:
                        valid_candidates.append(data)
                        continue
                    if data.get("유형") == "환자응대" and (
                        "답변" in reason or "톤" in reason
                    ):
                        task = _rewrite_answer_for_patient_tone(q, data.get("답변", ""))
                        rewrite_tasks.append(task)
                        rewrite_map[len(rewrite_tasks) - 1] = data
                        bump(f"재작성 시도 ({reason})")
                    else:
                        bump(reason)
                        if IS_DEBUG_MODE:
                            tqdm.write(f"🚫 기각 [{reason}]: Q: {q[:40]}...")
                if rewrite_tasks:
                    rewritten_answers = await asyncio.gather(*rewrite_tasks)
                    for i, new_answer in enumerate(rewritten_answers):
                        original_data = rewrite_map[i]
                        if new_answer:
                            original_data["답변"] = new_answer
                            ok, reason = is_valid_qa_pair(original_data)
                            if ok:
                                valid_candidates.append(original_data)
                                tqdm.write(
                                    f"✨ 재작성 성공: Q: {original_data['질문'][:30]}..."
                                )
                            else:
                                bump(f"재작성 후 기각 ({reason})")
                        else:
                            bump("재작성 API 실패")
                if not valid_candidates:
                    if target > generated_count_cat:
                        tqdm.write(
                            f"⏳ {category} 다음 배치 전 5초 대기 (유효 후보 없음)"
                        )
                        await asyncio.sleep(5)
                    continue
                candidate_questions = [c["질문"] for c in valid_candidates]
                candidate_embeddings = await get_embeddings(candidate_questions)
                proc_candidates = [
                    valid_candidates[i]
                    for i, emb in enumerate(candidate_embeddings)
                    if emb
                ]
                proc_embeddings = [emb for emb in candidate_embeddings if emb]
                if not proc_candidates:
                    if target > generated_count_cat:
                        tqdm.write(f"⏳ {category} 다음 배치 전 5초 대기 (임베딩 실패)")
                        await asyncio.sleep(5)
                    continue
                passed_indices = []
                if not existing_embeddings:
                    passed_indices = range(len(proc_candidates))
                else:
                    existing_emb_np = np.array(
                        [item["embedding"] for item in existing_embeddings]
                    )
                    proc_emb_np = np.array(proc_embeddings)
                    norm_existing = np.linalg.norm(
                        existing_emb_np, axis=1, keepdims=True
                    )
                    norm_proc = np.linalg.norm(proc_emb_np, axis=1, keepdims=True)
                    existing_normalized = existing_emb_np / np.where(
                        norm_existing == 0, 1, norm_existing
                    )
                    proc_normalized = proc_emb_np / np.where(
                        norm_proc == 0, 1, norm_proc
                    )
                    similarity_matrix = proc_normalized @ existing_normalized.T
                    max_sim_per_candidate = similarity_matrix.max(axis=1)
                    for i, sim_score in enumerate(max_sim_per_candidate):
                        if sim_score > SIMILARITY_THRESHOLD:
                            bump("의미 유사")
                            if IS_DEBUG_MODE:
                                q = proc_candidates[i]["질문"]
                                tqdm.write(
                                    f"🚫 기각 [의미 유사도 {sim_score:.2f}]: Q: {q[:40]}..."
                                )
                    passed_indices = np.where(
                        max_sim_per_candidate <= SIMILARITY_THRESHOLD
                    )[0]
                for i in passed_indices:
                    if generated_count_cat >= target:
                        break
                    candidate_data = proc_candidates[i]
                    q, a, t = (
                        candidate_data["질문"],
                        candidate_data["답변"],
                        candidate_data["유형"],
                    )
                    new_emb = proc_embeddings[i]
                    metric = auto_assign_metric(q, a)
                    existing_questions.add(q.lower())
                    existing_embeddings.append({"question": q, "embedding": new_emb})
                    final_item = {
                        "카테고리 1": category,
                        "카테고리 2": "전문상담사",
                        "유형": t,
                        "지표": metric,
                        "질문": q,
                        "답변": a,
                        "난이도": DIFFICULTY,
                    }
                    new_items.append(final_item)
                    generated_count_cat += 1
                    pbar.update(1)
                    tqdm.write(
                        f"✅ [{len(new_items)}/{total_target}] {category}/{t}: '{q[:30]}...' → 지표: {metric}"
                    )
                    if len(new_items) % SAVE_EVERY_N == 0:
                        save_now(new_items, OUTPUT_CSV_PATH)
                        tqdm.write(f"💾 자동 저장: {len(new_items)}개")
                if generated_count_cat < target:
                    tqdm.write(f"⏳ {category} 다음 배치 전 5초 대기")
                    await asyncio.sleep(5)
            save_now(new_items, OUTPUT_CSV_PATH)
    save_now(new_items, OUTPUT_CSV_PATH)
    print(f"\n✅ 최종 저장 완료: {len(new_items)}개 → {OUTPUT_CSV_PATH}")
    if existing_embeddings:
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
    asyncio.run(main())
