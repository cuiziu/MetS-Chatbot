# -*- coding: utf-8 -*-
"""
MetS L2 Q&A Generator (Refactored, 2025-09-11)
- Refactoring Goal: Improve maintainability, readability, and testability.
- Key Changes:
    1.  Configuration Management: Centralized all settings into an 'AppConfig' dataclass.
    2.  Single Responsibility Principle: Decomposed large functions ('main', 'is_valid_qa_pair') into smaller, focused units.
    3.  State Management: Introduced a 'GenerationState' class to manage execution state cleanly.
    4.  Validation Logic: Implemented a 'QAPairValidator' with a strategy pattern for extensible validation rules.
"""

import os
import re
import json
import time
import random
import asyncio
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Set, List, Tuple, Protocol
from itertools import cycle

import pandas as pd
import numpy as np
from tqdm.asyncio import tqdm
from dotenv import load_dotenv
import openai

# =========================
# 1) CONFIGURATION CLASS
# =========================
@dataclass
class AppConfig:
    """애플리케이션의 모든 설정을 관리합니다."""
    # 파일 및 경로 설정
    output_csv_path: str = "knowledge_augmented_level2_single_factor_0911_refactored.csv"
    embeddings_cache_path: str = "question_embeddings_l2_single_factor_cache.json"

    # 모델 및 API 설정
    gen_model_name: str = os.getenv("GEN_MODEL_NAME", "gpt-5-mini")
    embedding_model: str = "text-embedding-3-small"
    api_call_timeout: int = 60
    max_api_call_retries: int = 5

    # 생성 목표 및 규칙
    difficulty: int = 2
    is_test_mode: bool = False
    test_mode_count: int = 24
    batch_size: int = 10
    save_every_n: int = 10
    is_debug_mode: bool = True
    similarity_threshold: float = 0.92
    target_counts_per_category: Dict[str, int] = field(default_factory=lambda: {
        "흡연": 10, "스트레스": 10, "건강": 9,
        "영양": 9, "운동": 6, "음주": 6,
    })

    # 검증 규칙
    answer_min_len: int = 70
    answer_max_len: int = 110
    
    question_forbidden_terms: Set[str] = field(default_factory=lambda: {
        "콜레스테롤", "HDL", "LDL", "중성지방", "수축기",
        "이완기", "트리글리세라이드",
    })
    tech_terms_not_allowed_l2: Set[str] = field(default_factory=lambda: {
        "교감신경", "부교감신경", "코르티솔", "알도스테론", "혈관내피",
        "대사경로", "지질대사", "호르몬 분비", "자율신경", "대사 조절",
        "트리글리세라이드 합성",
    })
    tech_terms_allowed_self: Set[str] = field(default_factory=lambda: {
        "나트륨", "염분", "당 흡수", "인슐린 민감도", "지질", "체지방", "복부비만",
    })
    forbidden_words: Set[str] = field(default_factory=lambda: {
        "일반적으로", "또한", "따라서", "게다가", "즉", "결론적으로"
    })
    patient_tone_patterns: List[str] = field(default_factory=lambda: [
        r"습니다", r"해요", r"하세요", r"권합니다", r"도움이 됩니다",
        r"점검해 보세요", r"알아두세요", r"권장합니다",
    ])
    truism_question_patterns: List[str] = field(default_factory=lambda: [
        r"좋(나요|을까요)\?$", r"나쁘(나요|까요)\?$", r"괜찮(나요|을까요)\?$",
        r"문제\s*없(나요|을까요)\?$",
    ])
    number_units: List[str] = field(default_factory=lambda: [
        "mmHg", "mg/dL", "%", "cm", "분", "시간", "일", "주", "회", "kcal", "kg",
    })
    tip_hints: List[str] = field(default_factory=lambda: [
        "하세요", "해 보세요", "권장합니다", "줄이", "늘리", "유지",
        "중단", "측정", "기록", "확인", "점검", "선택", "바꾸",
        "걸으", "재세요", "관리",
    ])
    
    # 프롬프트 내용
    topic_pools: Dict[str, Dict] = field(default_factory=lambda: {
        "behavior": {
            "흡연": ["금연 시도", "전자담배 사용", "간헐적 흡연", "취침 전 흡연"],
            "스트레스": ["만성적인 업무 스트레스", "사소한 일에 대한 걱정", "명상이나 심호흡", "대인관계 갈등"],
            "건강": ["수면 부족", "불규칙한 수면 패턴", "야간 근무", "낮잠 자는 습관"],
            "영양": ["짠 음식 섭취", "야식 먹는 습관", "과일 위주의 식사", "오메가3 섭취", "아침 식사 거르기"],
            "운동": ["근력 운동", "식후 걷기", "계단 이용", "고강도 인터벌 운동", "주말에만 하는 운동"],
            "음주": ["잦은 음주", "폭음하는 습관", "금주", "매일 마시는 반주"],
        },
        "outcome": {
            "흡연": ["혈압", "혈관 건강", "아침 컨디션", "피부 상태"],
            "스트레스": ["혈압 변동", "수면의 질", "공복 혈당", "만성 피로감"],
            "건강": ["아침 공복 혈당", "수면 후 개운함", "몸의 붓기", "하루 중 피로도"],
            "영양": ["허리둘레", "뱃살", "식후 혈당 변화", "중성지방 수치"],
            "운동": ["체지방률", "근육량", "계단을 오를 때의 숨 가쁨", "인슐린 민감도"],
            "음주": ["다음 날 혈압", "중성지방", "체중 증가", "수면의 질 저하"],
            "공통": ["몸무게 변화", "전반적인 컨디션", "혈액 순환", "에너지 수준"],
        },
    })
    question_blueprints: List[str] = field(default_factory=lambda: [
        "혹시 {behavior}이/가 {outcome}에 영향을 준다는 이야기가 있던데, 사실인가요?",
        "{behavior} 습관과 {outcome} 사이에는 어떤 직접적인 관련이 있나요?",
        "만약 {behavior}을/를 꾸준히 한다면, {outcome}이/가 달라질 수도 있나요?",
        "{behavior}을/를 중단하면 {outcome} 개선에 얼마나 효과가 있나요?",
        "일상에서 {behavior}을/를 자주 하는 편인데, 이것이 {outcome}을/를 높이는 원인이 될 수 있나요?",
    ])
    diverse_question_templates_l2: Dict[str, List[str]] = field(default_factory=lambda: {
        "흡연": ["담배를 끊는 것만으로도 혈압이 점차 좋아질 수 있나요?"],
        "스트레스": ["긴장을 많이 하는 날에는 혈당이 평소보다 더 흔들릴 수 있나요?"],
        "건강": ["수면의 질이 다음 날 혈압 수치와도 관계가 있나요?"],
        "영양": ["평소 식단이 짠 편인데, 이것이 혈압에 영향을 미칠까요?"],
        "운동": ["근력 운동량과 복부 지방 감소는 서로 연관이 있나요?"],
        "음주": ["음주가 다음 날 혈압을 불안정하게 만드나요?"],
    })
    auto_metric_map: Dict[str, List[str]] = field(default_factory=lambda: {
        "허리둘레": ["허리둘레", "복부", "뱃살", "배둘레", "복부지방", "내장지방", "배꼽"],
        "수축기 혈압": ["수축기", "최고혈압", "혈압", "혈압이 올라", "혈압이 높", "mmHg"],
        "이완기 혈압": ["이완기", "최저혈압", "mmHg"],
        "혈중 중성지방": ["중성지방", "트리글리세라이드", "기름기", "VLDL"],
        "공복혈당": ["공복혈당", "아침 혈당", "혈당", "mg/dL", "공복"],
        "행동/생활": ["수면", "잠", "운동", "식습관", "스트레스", "음주", "금연", "흡연"],
    })

# =========================
# 2) STATE MANAGEMENT CLASS
# =========================
class GenerationState:
    """생성 프로세스의 동적 상태를 관리합니다."""
    def __init__(self):
        self.rejection_stats: Dict[str, int] = {}
        self.existing_questions: Set[str] = set()
        self.existing_embeddings: List[Dict] = []
        self.new_items: List[Dict] = []

    def bump_rejection(self, reason: str, count: int = 1):
        self.rejection_stats[reason] = self.rejection_stats.get(reason, 0) + count

    def add_item(self, item: Dict, embedding: List[float], config: AppConfig):
        question = item["질문"]
        metric = self._auto_assign_metric(question, item["답변"], config)
        
        final_item = {
            "카테고리 1": item["카테고리 1"],
            "카테고리 2": "전문상담사",
            "유형": item["유형"],
            "지표": metric,
            "질문": question,
            "답변": item["답변"],
            "난이도": config.difficulty,
        }
        
        self.new_items.append(final_item)
        self.existing_questions.add(question.lower())
        self.existing_embeddings.append({"question": question, "embedding": embedding})

    def _auto_assign_metric(self, question: str, answer: str, config: AppConfig) -> str:
        text = f"{question} {answer}"
        best_metric, max_hits = "행동/생활", 0
        for metric, keywords in config.auto_metric_map.items():
            hits = sum(1 for kw in keywords if kw in text)
            if hits > max_hits:
                best_metric, max_hits = metric, hits
        return best_metric

# =========================
# 3) VALIDATION LOGIC
# =========================
class ValidationRule(Protocol):
    def __call__(self, item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]: ...

def _validate_required_fields(item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]:
    if not all(item.get(k, "").strip() for k in ["질문", "답변", "유형"]):
        return False, "필수 항목 누락"
    if item["유형"] not in {"환자응대", "자기학습"}:
        return False, "유형 오류"
    return True, "통과"

def _validate_answer_length(item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]:
    answer_len = len(item.get("답변", ""))
    if not (config.answer_min_len <= answer_len <= config.answer_max_len):
        return False, f"답변 길이 부적합({answer_len}자)"
    return True, "통과"

def _validate_forbidden_terms(item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]:
    q, a = item.get("질문", ""), item.get("답변", "")
    if any(term in q or term in a for term in config.tech_terms_not_allowed_l2):
        return False, "전문 용어 노출"
    if any(term in q for term in config.question_forbidden_terms):
        return False, "질문에 전문 지표 용어 포함"
    if any(word in a for word in config.forbidden_words):
        return False, "금지어 포함"
    return True, "통과"

def _validate_truisms(item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]:
    q = item.get("질문", "")
    if any(re.search(p, q) for p in config.truism_question_patterns):
        return False, "상투적 질문"
    return True, "통과"
    
def _validate_patient_tone(item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]:
    if item.get("유형") != "환자응대":
        return True, "통과"
        
    a = item.get("답변", "")
    has_num = bool(re.search(r"\d", a) or any(u in a for u in config.number_units))
    has_tip = any(h in a for h in config.tip_hints)
    
    if not has_num: return False, "환자응대 답변 수치/범위 없음"
    if not has_tip: return False, "환자응대 답변 행동 팁 없음"
    if not any(re.search(p, a) for p in config.patient_tone_patterns):
        return False, "환자응대 톤 불충분"
    return True, "통과"

def _validate_self_learning_qa(item: Dict[str, Any], config: AppConfig) -> Tuple[bool, str]:
    if item.get("유형") != "자기학습":
        return True, "통과"

    a = item.get("답변", "")
    has_num = bool(re.search(r"\d", a) or any(u in a for u in config.number_units))
    
    if not has_num:
        return False, "자기학습 답변 수치/범위 없음"
    return True, "통과"


class QAPairValidator:
    """Q&A 쌍을 규칙에 따라 검증합니다."""
    def __init__(self, config: AppConfig):
        self.config = config
        self.rules: List[ValidationRule] = [
            _validate_required_fields,
            _validate_answer_length,
            _validate_forbidden_terms,
            _validate_truisms,
            _validate_patient_tone,
            _validate_self_learning_qa,
        ]

    def validate(self, item: Dict[str, Any]) -> Tuple[bool, str]:
        for rule in self.rules:
            is_ok, reason = rule(item, self.config)
            if not is_ok:
                return False, reason
        return True, "통과"

# =========================
# 4) API SERVICE & PROMPT BUILDERS
# =========================
class OpenAIService:
    """OpenAI API와의 모든 상호작용을 처리합니다."""
    def __init__(self, config: AppConfig):
        self.config = config
        load_dotenv()
        self.client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    async def _call_with_retry(self, **kwargs: Any) -> Optional[Any]:
        for i in range(self.config.max_api_call_retries):
            try:
                return await self.client.chat.completions.create(
                    timeout=self.config.api_call_timeout, **kwargs
                )
            except Exception as e:
                tqdm.write(f"API 오류 (재시도 {i+1}/{self.config.max_api_call_retries}): {e}")
                await asyncio.sleep(1.5 ** i)
        return None

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not texts: return []
        try:
            response = await self.client.embeddings.create(input=texts, model=self.config.embedding_model)
            return [item.embedding for item in response.data]
        except Exception as e:
            tqdm.write(f"임베딩 API 오류: {e}")
            return [[] for _ in texts]

    async def generate_qa(self, category: str, qa_type: str, recent_questions: List[str]) -> Optional[Dict[str, Any]]:
        sys_prompt = self._build_system_prompt(category, qa_type)
        user_prompt = self._build_user_prompt(category, qa_type, recent_questions)
        
        resp = await self._call_with_retry(
            model=self.config.gen_model_name,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        if not resp: return None
        try:
            content = resp.choices[0].message.content
            return json.loads(content) if content else None
        except (json.JSONDecodeError, IndexError):
            return None

    async def rewrite_answer(self, question: str, original_answer: str) -> Optional[str]:
        prompt = f"""[지시]
다음 답변을 환자에게 전달하기에 친절하고, 구체적인 팁과 수치가 포함된 내용으로 재작성해주세요.
1. **친절하고 부드러운 말투**로 수정하세요. (예: ~해 보세요)
2. **구체적인 숫자나 범위(예: %, cm, 분)를 최소 1개** 반드시 포함하세요.
3. **실천 가능한 행동 팁을 최소 1개** 반드시 포함하세요.
4. 답변 길이는 **{self.config.answer_min_len}자에서 {self.config.answer_max_len}자 사이**로 맞춰주세요.
[사용자 질문]
{question}
[초안 답변]
{original_answer}
[재작성된 답변 (JSON 형식)]
{{ "답변": "<규칙에 맞게 재작성된 최종 답변>" }}"""
        
        resp = await self._call_with_retry(
            model=self.config.gen_model_name,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        if not resp: return None
        try:
            content = resp.choices[0].message.content
            data = json.loads(content) if content else {}
            return data.get("답변")
        except (json.JSONDecodeError, IndexError):
            return None

    def _build_system_prompt(self, category: str, qa_type: str) -> str:
        templates = self.config.diverse_question_templates_l2
        examples = random.sample(templates[category], min(1, len(templates[category])))
        sample_qs = "\n".join([f"- {t}" for t in examples])
        
        if qa_type == "환자응대":
            type_rules = f"""[유형=환자응대 톤]
- 말투: 자연스러운 생활 말투, 완곡한 마무리
- **질문 규칙**: 절대 수치/범위 및 전문 지표 용어({', '.join(sorted(self.config.question_forbidden_terms))}) 포함 금지.
- **답변 규칙**: 구체적인 수치/범위와 실행 가능한 행동 팁이 각각 최소 1개 이상 반드시 포함되어야 합니다.
- 금지 용어: {', '.join(sorted(self.config.tech_terms_not_allowed_l2))}"""
        else: # 자기학습
            type_rules = f"""[유형=자기학습 톤]
- 말투: 생활어 기반 전문가 톤.
- **답변 규칙**: 구체적인 수치/범위가 최소 1개 이상 반드시 포함되어야 합니다.
- 허용/금지 용어: 일부 허용({', '.join(sorted(self.config.tech_terms_allowed_self))}), 절대 금지({', '.join(sorted(self.config.tech_terms_not_allowed_l2))})"""
          
        return f"""[역할]
'서울시 보건소' 대사증후군 상담 Q&A(난이도 {self.config.difficulty})를 생성합니다.
- 난이도 {self.config.difficulty}: **하나의 특정 행동(원인)**이 **하나의 건강 지표(결과)**에 미치는 직접적인 영향을 묻고 답하는 형식입니다.
- **답변 길이**: {self.config.answer_min_len}~{self.config.answer_max_len}자로 엄격히 제한됩니다.
- **금지 부사**: 답변에 '{', '.join(self.config.forbidden_words)}' 같은 단어는 사용하지 마세요.
{type_rules}
[참고 질문 예시 (절대 따라하지 말 것)]
{sample_qs}
[출력 형식 (JSON)]
{{
  "유형": "{qa_type}",
  "질문": "<규칙을 준수한 질문 생성>",
  "답변": "<규칙을 준수한 답변 생성>"
}}""".strip()

    def _build_user_prompt(self, category: str, qa_type: str, recent_questions: List[str]) -> str:
        behavior = random.choice(self.config.topic_pools["behavior"].get(category, ["금연"]))
        
        outcomes = self.config.topic_pools["outcome"].get(category, []) + self.config.topic_pools["outcome"]["공통"]
        outcome = random.choice(outcomes or ["건강 상태"])
        
        blueprint = random.choice(self.config.question_blueprints)
        base_question = blueprint.format(behavior=behavior, outcome=outcome)

        anti_pattern_prompt = ""
        if recent_questions:
            examples = "\n".join(f"- {q}" for q in recent_questions)
            anti_pattern_prompt = f"\n[최근 생성된 질문들 (절대 따라하지 말 것)]\n{examples}\n**위와 같은 질문 구조나 표현은 피해서 새롭게 생성하세요.**"

        return (
            f"[지시] '{category}' 카테고리, '{qa_type}' 유형의 **난이도 {self.config.difficulty} Q&A**를 생성하세요.\n"
            f"**[질문 뼈대]**를 바탕으로 더 자연스럽고 창의적인 질문으로 완성해주세요. (핵심 의미: '{behavior}'와 '{outcome}'의 관계 유지)"
            f'\n\n[질문 뼈대]\n"{base_question}"{anti_pattern_prompt}'
        )

# =========================
# 5) CORE LOGIC & ORCHESTRATION
# =========================
def load_initial_state(config: AppConfig, state: GenerationState):
    """사용 가능한 경우 캐시에서 기존 데이터를 로드합니다."""
    if os.path.exists(config.embeddings_cache_path):
        try:
            with open(config.embeddings_cache_path, "r", encoding="utf-8") as f:
                state.existing_embeddings = json.load(f)
                state.existing_questions = {item['question'].lower() for item in state.existing_embeddings}
                print(f"🔍 기존 임베딩 캐시 {len(state.existing_embeddings)}개를 불러왔습니다.")
        except Exception as e:
            print(f"⚠️ 임베딩 캐시 로딩 실패: {e}")

def save_results(state: GenerationState, config: AppConfig):
    """최종 데이터프레임과 임베딩 캐시를 저장합니다."""
    if not state.new_items:
        print("생성된 데이터가 없어 저장을 건너뜁니다.")
        return
        
    df = pd.DataFrame(state.new_items)
    df.to_csv(config.output_csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ 최종 저장 완료: {len(state.new_items)}개 → {config.output_csv_path}")

    try:
        with open(config.embeddings_cache_path, "w", encoding="utf-8") as f:
            json.dump(state.existing_embeddings, f, ensure_ascii=False, indent=2)
    except Exception as e:
        tqdm.write(f"임베딩 캐시 저장 실패: {e}")

async def filter_by_similarity(
    candidates: List[Dict], state: GenerationState, service: OpenAIService, config: AppConfig
) -> List[Tuple[Dict, List[float]]]:
    """의미적 유사도를 기준으로 후보 질문들을 필터링합니다."""
    if not candidates:
        return []

    candidate_questions = [c["질문"] for c in candidates]
    candidate_embeddings = await service.get_embeddings(candidate_questions)

    valid_items = [(candidates[i], emb) for i, emb in enumerate(candidate_embeddings) if emb]
    if not valid_items: return []
    if not state.existing_embeddings: return valid_items

    existing_emb_np = np.array([item["embedding"] for item in state.existing_embeddings])
    proc_emb_np = np.array([emb for _, emb in valid_items])
    
    norm_existing = np.linalg.norm(existing_emb_np, axis=1, keepdims=True)
    norm_proc = np.linalg.norm(proc_emb_np, axis=1, keepdims=True)
    existing_normalized = existing_emb_np / np.where(norm_existing == 0, 1e-9, norm_existing)
    proc_normalized = proc_emb_np / np.where(norm_proc == 0, 1e-9, norm_proc)
    
    similarity_matrix = proc_normalized @ existing_normalized.T
    max_sim_per_candidate = similarity_matrix.max(axis=1)

    passed_items = []
    for i, (item, emb) in enumerate(valid_items):
        sim_score = max_sim_per_candidate[i]
        if sim_score <= config.similarity_threshold:
            passed_items.append((item, emb))
        else:
            state.bump_rejection("의미 유사")
            if config.is_debug_mode:
                tqdm.write(f"🚫 기각 [유사도 {sim_score:.2f}]: Q: {item['질문'][:40]}...")
                
    return passed_items

async def process_batch(
    category: str, qa_type_cycler, state: GenerationState, service: OpenAIService, validator: QAPairValidator, config: AppConfig
) -> int:
    """한 배치의 Q&A를 생성, 검증, 처리합니다."""
    recent_qs = [item["질문"] for item in state.new_items[-3:]]
    tasks = [service.generate_qa(category, next(qa_type_cycler), recent_qs) for _ in range(config.batch_size)]
    generated_results = await asyncio.gather(*tasks)

    valid_candidates, rewrite_map = [], {}
    rewrite_tasks = []
    
    for data in generated_results:
        if not data or not data.get("질문"):
            state.bump_rejection("생성 실패/빈 응답")
            continue

        q = data["질문"].strip()
        if q.lower() in state.existing_questions:
            state.bump_rejection("정확 동일 중복")
            continue
            
        data["카테고리 1"] = category
        is_ok, reason = validator.validate(data)

        if is_ok:
            valid_candidates.append(data)
        elif data.get("유형") == "환자응대" and ("답변" in reason or "톤" in reason):
            task = service.rewrite_answer(q, data.get("답변", ""))
            rewrite_tasks.append(task)
            rewrite_map[id(task)] = data # task id를 키로 원본 데이터 저장
            state.bump_rejection(f"재작성 시도 ({reason})")
        else:
            state.bump_rejection(reason)
            if config.is_debug_mode:
                tqdm.write(f"🚫 기각 [{reason}]: Q: {q[:40]}...")
    
    if rewrite_tasks:
        rewritten_answers = await asyncio.gather(*rewrite_tasks)
        for task, new_answer in zip(rewrite_tasks, rewritten_answers):
            original_data = rewrite_map[id(task)]
            if new_answer:
                original_data["답변"] = new_answer
                is_ok, reason = validator.validate(original_data)
                if is_ok:
                    valid_candidates.append(original_data)
                    tqdm.write(f"✨ 재작성 성공: Q: {original_data['질문'][:30]}...")
                else:
                    state.bump_rejection(f"재작성 후 기각 ({reason})")
            else:
                state.bump_rejection("재작성 API 실패")

    final_items = await filter_by_similarity(valid_candidates, state, service, config)

    for item, embedding in final_items:
        state.add_item(item, embedding, config)

    return len(final_items)


async def main():
    """메인 오케스트레이션 함수"""
    config = AppConfig()
    state = GenerationState()
    service = OpenAIService(config)
    validator = QAPairValidator(config)

    load_initial_state(config, state)
    
    target_map = (
        config.target_counts_per_category if not config.is_test_mode
        else {
            k: max(1, config.test_mode_count // len(config.target_counts_per_category))
            for k in config.target_counts_per_category
        }
    )
    total_target = sum(target_map.values())
    
    print(f"🚀 난이도 {config.difficulty} Q&A 생성 시작 (리팩토링 버전): 총 {total_target}개 목표")
    
    qa_type_cycler = cycle(["자기학습", "환자응대"])
    
    with tqdm(total=total_target, desc="Q&A 증강", unit="개") as pbar:
        pbar.update(len(state.new_items))

        for category, target_count in target_map.items():
            generated_in_cat = 0
            while generated_in_cat < target_count:
                num_added = await process_batch(category, qa_type_cycler, state, service, validator, config)
                
                if num_added > 0:
                    added_this_batch = min(num_added, target_count - generated_in_cat)
                    pbar.update(added_this_batch)
                    generated_in_cat += added_this_batch
                
                if generated_in_cat < target_count:
                    await asyncio.sleep(3)

    save_results(state, config)
    
    if state.rejection_stats:
        print("\n[거절 사유 요약 Top 15]")
        sorted_stats = sorted(state.rejection_stats.items(), key=lambda x: -x[1])[:15]
        for reason, count in sorted_stats:
            print(f" - {reason}: {count}회")

if __name__ == "__main__":
    asyncio.run(main())