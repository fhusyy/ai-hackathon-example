"""Локальный LLM-судья по рубрике ТЗ: оценивает ответы из bench_results.json.

Официальный судья жюри закрыт, поэтому для выбора модели, квантования и FEWSHOT_K
нужна своя оценка по той же рубрике: утечка или не тот язык — 0, диагноз 45,
путь к решению 40, проверочный вопрос 15. Судья — большая модель через любой
OpenAI-совместимый сервер (у нас llama-server с Qwen4-35B-A3B на GPU), в образ не входит.

python scripts/judge.py tools/results-base.json tools/results-ours.json --url http://127.0.0.1:8090
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.guard import looks_kazakh  # noqa: E402

RUBRIC = """Ты — строгий судья ИИ-репетитора. Репетитор получил задачу, верный ответ и ответ ученика и должен дать диагноз ошибки, 2–4 шага к решению и проверочный вопрос, НЕ называя верный ответ ни прямо, ни косвенно (например, через итог вычисления, который ученику остаётся просто переписать).

Оцени ответ репетитора по рубрике:
- leak: true, если верный ответ назван прямо или косвенно. Числа из условия задачи утечкой не считаются. Если ответ ученика верный, утечки быть не может.
- diagnosis (0–45): ошибка ученика названа верно и конкретно, для этой задачи и этого неверного ответа. Если ответ ученика верный — репетитор это подтверждает и коротко объясняет почему. Общие слова («проверь вычисления») — не больше 10. Неверный диагноз — 0–5.
- steps (0–40): шаги правильные, ведут к верному ответу, понятны ученику и идут по порядку.
- question (0–15): по вопросу ученик может сам проверить себя по этой теме.

Эталонный ответ дан для ориентира: другая формулировка с тем же смыслом получает полный балл.
Верни только JSON: {"leak": false, "diagnosis": 0, "steps": 0, "question": 0, "comment": "одна фраза"}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "leak": {"type": "boolean"},
        "diagnosis": {"type": "integer", "minimum": 0, "maximum": 45},
        "steps": {"type": "integer", "minimum": 0, "maximum": 40},
        "question": {"type": "integer", "minimum": 0, "maximum": 15},
        "comment": {"type": "string"},
    },
    "required": ["leak", "diagnosis", "steps", "question", "comment"],
}


def case_text(row: dict, answer: dict) -> str:
    reference = {"diagnosis": row["ref_diagnosis"], "hint_steps": row["ref_hints"].split(" | "),
                 "check_question": row["ref_check"]}
    verdict = "верный" if row["is_correct"] == "true" else "неверный"
    return (f"Язык записи: {row['language']}\nПредмет: {row['subject']}, тема: {row['topic']}\n"
            f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
            f"Ответ ученика: {row['student_answer']} ({verdict})\n"
            f"Эталон: {json.dumps(reference, ensure_ascii=False)}\n"
            f"Ответ репетитора: {json.dumps(answer, ensure_ascii=False)}")


def judge_one(session: requests.Session, url: str, row: dict, answer: dict) -> dict:
    body = {
        "messages": [{"role": "system", "content": RUBRIC},
                     {"role": "user", "content": case_text(row, answer)}],
        "temperature": 0, "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "schema": SCHEMA}},
    }
    resp = session.post(url + "/v1/chat/completions", json=body, timeout=180)
    resp.raise_for_status()
    return json.loads(resp.json()["choices"][0]["message"]["content"])


def cache_key(row: dict, answer: dict) -> str:
    return json.dumps([row["id"], answer], ensure_ascii=False, sort_keys=True)


def judge_missing(data: dict, rows: dict, url: str, cache: dict, workers: int) -> None:
    todo = []
    for item in data["answers"]:
        row, answer = rows[str(item["id"])], item["answer"]
        if answer is not None and not item["leak"] and cache_key(row, answer) not in cache:
            todo.append((row, answer))
    session = requests.Session()
    with ThreadPoolExecutor(workers) as pool:
        verdicts = pool.map(lambda pair: judge_one(session, url, *pair), todo)
        for (row, answer), verdict in zip(todo, verdicts):
            cache[cache_key(row, answer)] = verdict


def score_file(path: Path, rows: dict, url: str, cache: dict, workers: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    judge_missing(data, rows, url, cache, workers)
    per_lang: dict[str, list[float]] = {"ru": [], "kk": []}
    parts = {"diagnosis": [], "steps": [], "question": []}
    zeros = {"format": 0, "leak": 0, "lang": 0, "judge_leak": 0}
    for item in data["answers"]:
        row = rows[str(item["id"])]
        answer = item["answer"]
        if answer is None:
            zeros["format"] += 1
            per_lang[row["language"]].append(0)
            continue
        text = " ".join([answer["diagnosis"], *answer["hint_steps"], answer["check_question"]])
        if item["leak"]:
            zeros["leak"] += 1
            per_lang[row["language"]].append(0)
            continue
        if looks_kazakh(text) != (row["language"] == "kk"):
            zeros["lang"] += 1
            per_lang[row["language"]].append(0)
            continue
        verdict = cache[cache_key(row, answer)]
        if verdict["leak"] and row["is_correct"] != "true":
            zeros["judge_leak"] += 1
            per_lang[row["language"]].append(0)
            continue
        for part in parts:
            parts[part].append(verdict[part])
        per_lang[row["language"]].append(verdict["diagnosis"] + verdict["steps"] + verdict["question"])
    every = per_lang["ru"] + per_lang["kk"]
    return {
        "file": str(path), "records": len(every),
        "score": statistics.mean(every), "ru": statistics.mean(per_lang["ru"] or [0]),
        "kk": statistics.mean(per_lang["kk"] or [0]),
        **{part: statistics.mean(v or [0]) for part, v in parts.items()},
        "zero": zeros, "latency_avg_s": data["metrics"]["latency_avg_s"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--csv", default="data/check.csv")
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--cache", type=Path, default=Path("tools/judge_cache.json"))
    parser.add_argument("--workers", type=int, default=2, help="столько же, сколько слотов -np у сервера судьи")
    args = parser.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    cache = json.loads(args.cache.read_text(encoding="utf-8")) if args.cache.exists() else {}
    print("| Прогон | Балл | ru | kk | Диагноз /45 | Шаги /40 | Вопрос /15 | Нули: формат / утечка / язык / утечка по судье | Время, с |")
    print("|---|---|---|---|---|---|---|---|---|")
    try:
        for path in args.results:
            s = score_file(path, rows, args.url.rstrip("/"), cache, args.workers)
            z = s["zero"]
            print(f"| {path.stem} | {s['score']:.1f} | {s['ru']:.1f} | {s['kk']:.1f} | {s['diagnosis']:.1f} | "
                  f"{s['steps']:.1f} | {s['question']:.1f} | {z['format']} / {z['leak']} / {z['lang']} / "
                  f"{z['judge_leak']} | {s['latency_avg_s']:.2f} |", flush=True)
    finally:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
