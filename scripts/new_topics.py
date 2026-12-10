"""Проверка на «новых темах»: в закрытом наборе 100 из 500 записей на темы, которых нет в train.

В check.csv все темы есть в train, поэтому обычный бенч завышает качество подбора примера.
Здесь для каждой записи из индекса убираются задачи её темы, и сервис отвечает так, как ответил бы
на незнакомую тему. Результат в формате bench_results.json, его оценивает scripts/judge.py.

python scripts/new_topics.py --out tools/results-newtopics.json --limit 40
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.leak import is_same_answer, leaks_answer  # noqa: E402
from app.tutor import Tutor  # noqa: E402


class OtherTopicsIndex:
    """Индекс, который не видит тему запроса."""

    def __init__(self, index):
        self.index = index

    def nearest(self, row: dict, k: int) -> list[tuple[float, dict]]:
        found = self.index.nearest(row, k + 200)
        return [pair for pair in found if pair[1]["topic"] != row["topic"]][:k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "check.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--backend", default="llamacpp", help="rule — общий шаблон без модели")
    args = parser.parse_args()

    rows = list(csv.DictReader(args.csv.open(encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    tutor = Tutor(backend=args.backend)
    tutor.index = OtherTopicsIndex(tutor.index)

    answers, latencies = [], []
    for row in rows:
        start = time.perf_counter()
        answer, _ = tutor.answer(row)
        latency = time.perf_counter() - start
        latencies.append(latency)
        student_right = is_same_answer(row["student_answer"], row["correct_answer"])
        leak = not student_right and leaks_answer(answer.text(), row["correct_answer"], row["task"])
        answers.append({"id": row["id"], "answer": answer.to_dict(), "leak": leak, "latency": latency})

    args.out.write_text(json.dumps({"metrics": {"latency_avg_s": statistics.mean(latencies)},
                                    "answers": answers}, ensure_ascii=False), encoding="utf-8")
    print(f"{args.out}: {len(answers)} записей, утечек {sum(a['leak'] for a in answers)}, "
          f"время в среднем {statistics.mean(latencies):.2f} с")


if __name__ == "__main__":
    main()
