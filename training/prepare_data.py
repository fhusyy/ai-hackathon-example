"""Готовит данные для SFT из data/train.csv.

Промпт собирается той же функцией build_messages, что и в сервисе, поэтому модель
учится ровно на том формате, который увидит в образе. Несколько тем целиком уходят
в валидацию: в закрытом наборе жюри 100 из 500 задач на новые темы, и только так
видно, не выучила ли модель шаблоны вместо умения объяснять.

С --fewshot 1 в промпт, как в сервисе с FEWSHOT_K=1, подставляется ближайшая задача из
train с её эталоном. Сама запись в соседи не попадает. Для части записей сосед берётся из
другой темы: так модель учится не переписывать пример, когда тема новая, а такие задачи
будут в закрытом наборе.

python -m training.prepare_data --holdout-topics 5      # черновой прогон с валидацией
python -m training.prepare_data --holdout-topics 0      # финальная модель на всех данных
python -m training.prepare_data --holdout-topics 0 --fewshot 1
python -m training.prepare_data --holdout-topics 0 --fewshot 1 --new-topic-example none
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from app import guard
from app.retrieval import ExampleIndex
from app.tutor import build_messages, reference_hints, reference_json


def reference_is_clean(row: dict) -> bool:
    if guard.student_is_right(row):
        return True
    text = " ".join([row["ref_diagnosis"], *reference_hints(row), row["ref_check"]])
    return not guard.sentence_leaks(text, row)


def neighbour(index: ExampleIndex, row: dict, other_topic: bool) -> list[dict]:
    for _, cand in index.nearest(row, 60):
        if cand["id"] == row["id"] or not reference_is_clean(cand):
            continue
        if other_topic != (cand["topic"] == row["topic"]):
            return [cand]
    return []


def to_record(row: dict, examples: list[dict]) -> dict:
    return {
        "id": row["id"], "language": row["language"], "subject": row["subject"],
        "topic": row["topic"],
        "row": {k: row[k] for k in ("id", "subject", "language", "task",
                                     "correct_answer", "student_answer")},
        "messages": build_messages(row, examples),
        "completion": reference_json(row),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--out", default="data/sft")
    parser.add_argument("--holdout-topics", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--fewshot", type=int, choices=(0, 1), default=0)
    parser.add_argument("--other-topic-share", type=float, default=0.25)
    # none — как в сервисе с FEWSHOT_MIN_SCORE: на незнакомой теме промпт без примера
    parser.add_argument("--new-topic-example", choices=("other", "none"), default="other")
    args = parser.parse_args()

    with open(args.train, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]

    clean = [r for r in rows if reference_is_clean(r)]
    print(f"записей: {len(rows)}, эталонов с утечкой выброшено: {len(rows) - len(clean)}")

    topics = sorted({r["topic"] for r in clean})
    held = set(random.Random(args.seed).sample(topics, args.holdout_topics)) if args.holdout_topics else set()
    examples: dict[str, list[dict]] = {r["id"]: [] for r in clean}
    if args.fewshot:
        # соседи только из обучающей части: отложенные темы должны остаться новыми
        index = ExampleIndex(Path(args.train))
        index_rows = [(i, r) for i, r in enumerate(index.rows) if r["topic"] not in held]
        index.rows = [r for _, r in index_rows]
        index.vectors = [index.vectors[i] for i, _ in index_rows]
        index.right = [index.right[i] for i, _ in index_rows]
        pick = random.Random(args.seed + 1)
        for r in clean:
            new_topic = pick.random() < args.other_topic_share
            if new_topic and args.new_topic_example == "none":
                continue
            examples[r["id"]] = neighbour(index, r, other_topic=new_topic)
        missing = sum(not v for v in examples.values())
        print(f"few-shot: сосед найден у {len(clean) - missing} из {len(clean)}")
    train = [to_record(r, examples[r["id"]]) for r in clean if r["topic"] not in held]
    val = [to_record(r, examples[r["id"]]) for r in clean if r["topic"] in held]
    random.Random(args.seed).shuffle(train)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for rec in part:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        langs = Counter(r["language"] for r in part)
        print(f"{name}: {len(part)} (kk {langs['kk']}, ru {langs['ru']})")
    if held:
        print("отложенные темы:", "; ".join(sorted(held)))


if __name__ == "__main__":
    main()
