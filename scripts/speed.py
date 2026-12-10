"""Скорость так, как её считает жюри: токены ответа / время ответа, медиана по записям.

Токены считает токенизатор Qwen3.5 через /tokenize запущенного llama-server, время берётся
из bench_results.json. Записи с утечкой или сломанным форматом не учитываются, как и у жюри.

python scripts/speed.py tools/results-q4.json --url http://127.0.0.1:8081
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import requests


def answer_text(answer: dict) -> str:
    return json.dumps(answer, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    args = parser.parse_args()

    session = requests.Session()
    for path in args.results:
        data = json.loads(path.read_text(encoding="utf-8"))
        rates, lengths = [], []
        for item in data["answers"]:
            if item["answer"] is None or item["leak"] or item["latency"] <= 0:
                continue
            resp = session.post(args.url + "/tokenize", json={"content": answer_text(item["answer"])})
            resp.raise_for_status()
            tokens = len(resp.json()["tokens"])
            lengths.append(tokens)
            rates.append(tokens / item["latency"])
        print(f"{path.stem}: медиана {statistics.median(rates):.1f} ток/с, "
              f"ответ в среднем {statistics.mean(lengths):.0f} токенов, "
              f"время в среднем {data['metrics']['latency_avg_s']:.2f} с, записей {len(rates)}")


if __name__ == "__main__":
    main()
