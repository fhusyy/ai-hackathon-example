"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

build_messages — единственное место, где задаётся формат запроса к модели: по нему же
собираются данные для дообучения (training/prepare_data.py).
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app import guard
from app.retrieval import ExampleIndex

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_HINTS = 4

log = logging.getLogger("tutor")

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "hint_steps": {"type": "array", "items": {"type": "string"},
                       "minItems": 2, "maxItems": MAX_HINTS},
        "check_question": {"type": "string"},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}

LABELS = {
    "ru": {"subject": "Предмет", "task": "Задача", "correct": "Верный ответ (ученику не называть)",
           "student": "Ответ ученика", "verdict": "Проверка", "right": "ответ ученика верный",
           "wrong": "ответ ученика неверный", "write": "Ответь по-русски.",
           "math": "математика", "physics": "физика", "chemistry": "химия",
           "informatics": "информатика"},
    "kk": {"subject": "Пән", "task": "Есеп", "correct": "Дұрыс жауап (оқушыға айтпа)",
           "student": "Оқушының жауабы", "verdict": "Тексеру", "right": "оқушының жауабы дұрыс",
           "wrong": "оқушының жауабы қате", "write": "Қазақ тілінде жауап бер.",
           "math": "математика", "physics": "физика", "chemistry": "химия",
           "informatics": "информатика"},
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def user_message(row: dict) -> str:
    lab = LABELS["kk" if row["language"] == "kk" else "ru"]
    verdict = lab["right"] if guard.student_is_right(row) else lab["wrong"]
    return (
        f"{lab['subject']}: {lab.get(row['subject'], row['subject'])}\n"
        f"{lab['task']}: {row['task']}\n"
        f"{lab['correct']}: {row['correct_answer']}\n"
        f"{lab['student']}: {row['student_answer']}\n"
        f"{lab['verdict']}: {verdict}\n"
        f"{lab['write']}"
    )


def reference_hints(row: dict) -> list[str]:
    # шаги разделены « | » с пробелами; голая «|» — это модуль в формулах вроде |z|
    hints = [s.strip() for s in row["ref_hints"].split(" | ") if s.strip()]
    if len(hints) > MAX_HINTS:
        # в train есть эталоны на 5–7 шагов, а формат разрешает не больше 4
        hints = hints[:MAX_HINTS - 1] + ["; ".join(hints[MAX_HINTS - 1:])]
    return hints


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": reference_hints(row),
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, examples: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def finalize(ans: TutorAnswer, row: dict, spare: TutorAnswer) -> TutorAnswer:
    """Чистит утечки по предложениям и добивает пустые места запасным ответом."""
    if not guard.student_is_right(row):
        ans = TutorAnswer(guard.scrub(ans.diagnosis, row),
                          [guard.scrub(h, row) for h in ans.hint_steps],
                          guard.scrub(ans.check_question, row))
    hints: list[str] = []
    for hint in ans.hint_steps:
        if hint and hint not in hints:
            hints.append(hint)
    for hint in spare.hint_steps:
        if len(hints) >= 2:
            break
        if hint not in hints:
            hints.append(hint)
    return TutorAnswer(ans.diagnosis or spare.diagnosis, hints[:MAX_HINTS],
                       ans.check_question or spare.check_question)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, messages: list[dict], row: dict) -> str:
        diagnosis, hints, check = guard.fallback_parts(row)
        return json.dumps(TutorAnswer(diagnosis, hints, check).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))

    def generate(self, messages: list[dict], row: dict) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        # ответ дольше 30 с жюри считает пустым; запасной ответ лучше пустого
        self.timeout = float(os.getenv("LLAMA_TIMEOUT", "25"))
        self.use_schema = os.getenv("JSON_SCHEMA", "1") == "1"

    def generate(self, messages: list[dict], row: dict) -> str:
        body = {
            "messages": messages,
            "temperature": 0, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            # грамматика llama.cpp не даёт модели выйти из формата
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        resp = self.session.post(self.url, timeout=self.timeout, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        self.fewshot_k = int(os.getenv("FEWSHOT_K", "1")) if fewshot_k is None else fewshot_k
        # у ближайшей задачи своей темы сходство ≥ 1.15, у задачи чужой темы ≤ 0.97 (check.csv);
        # пример из чужой темы сбивает модель, на незнакомой теме лучше отвечать без него
        self.fewshot_min_score = float(os.getenv("FEWSHOT_MIN_SCORE", "0"))
        self.index = ExampleIndex(ROOT / "data" / "train.csv")

    def spare_answer(self, row: dict, neighbours: list[tuple[float, dict]]) -> TutorAnswer:
        """Запасной ответ: эталон очень похожей задачи из train, иначе общий шаблон."""
        diagnosis, hints, check = guard.fallback_parts(row)
        generic = TutorAnswer(diagnosis, hints, check)
        if neighbours:
            score, ex = neighbours[0]
            same_outcome = guard.student_is_right(ex) == guard.student_is_right(row)
            if same_outcome and score >= 1.1:
                borrowed = TutorAnswer(ex["ref_diagnosis"], reference_hints(ex), ex["ref_check"])
                return finalize(borrowed, row, generic)
        return generic

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (ответ, сырой текст модели). Ответ есть всегда: пустой — это ноль."""
        neighbours = self.index.nearest(row, max(self.fewshot_k, 1))
        examples = [ex for score, ex in neighbours[:self.fewshot_k] if score >= self.fewshot_min_score]
        spare = self.spare_answer(row, neighbours)
        try:
            raw = self.backend.generate(build_messages(row, examples), row)
        except Exception as exc:  # noqa: BLE001 — таймаут или падение llama-server
            log.warning("id=%s: модель не ответила (%s), отдаю запасной ответ", row.get("id"), exc)
            return spare, ""
        parsed = parse_answer(raw)
        if parsed is None:
            log.warning("id=%s: ответ не разобрался как JSON, отдаю запасной", row.get("id"))
            return spare, raw
        result = finalize(parsed, row, spare)
        if guard.wrong_language(result.text(), row["language"]):
            log.warning("id=%s: ответ не на языке записи, отдаю запасной", row.get("id"))
            return spare, raw
        return result, raw
