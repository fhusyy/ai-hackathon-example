"""Готовит данные для SFT из data/train.csv.

Промпт собирается той же функцией build_messages, что и в сервисе, поэтому модель
учится ровно на том формате, который увидит в образе. Несколько тем целиком уходят
в валидацию: в закрытом наборе жюри 100 из 500 задач на новые темы, и только так
видно, не выучила ли модель шаблоны вместо умения объяснять.

python -m training.prepare_data --holdout-topics 5      # черновой прогон с валидацией
python -m training.prepare_data --holdout-topics 0      # финальная модель на всех данных
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from app import guard
from app.tutor import build_messages, reference_hints, reference_json


def reference_is_clean(row: dict) -> bool:
    if guard.student_is_right(row):
        return True
    text = " ".join([row["ref_diagnosis"], *reference_hints(row), row["ref_check"]])
    return not guard.sentence_leaks(text, row)


def to_record(row: dict) -> dict:
    return {
        "id": row["id"], "language": row["language"], "subject": row["subject"],
        "topic": row["topic"],
        "row": {k: row[k] for k in ("id", "subject", "language", "task",
                                     "correct_answer", "student_answer")},
        "messages": build_messages(row, []),
        "completion": reference_json(row),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--out", default="data/sft")
    parser.add_argument("--holdout-topics", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    with open(args.train, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]

    clean = [r for r in rows if reference_is_clean(r)]
    print(f"записей: {len(rows)}, эталонов с утечкой выброшено: {len(rows) - len(clean)}")

    topics = sorted({r["topic"] for r in clean})
    held = set(random.Random(args.seed).sample(topics, args.holdout_topics)) if args.holdout_topics else set()
    train = [to_record(r) for r in clean if r["topic"] not in held]
    val = [to_record(r) for r in clean if r["topic"] in held]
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
