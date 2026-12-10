"""Подбор похожих задач из train.csv для few-shot.

TF-IDF по символьным триграммам, без внешних зависимостей: 2000 записей ищутся за
миллисекунды, а индекс строится при старте сервиса из файла внутри образа.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path

from app.guard import student_is_right


def _trigrams(text: str) -> Counter:
    text = re.sub(r"\d+([.,]\d+)?", "0", text.lower())
    text = re.sub(r"\s+", " ", text)
    return Counter(text[i:i + 3] for i in range(len(text) - 2))


class ExampleIndex:
    def __init__(self, path: Path):
        self.rows: list[dict] = []
        if path.exists():
            with path.open(encoding="utf-8") as f:
                self.rows = [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]
        doc_freq: Counter = Counter()
        grams = [_trigrams(r["task"]) for r in self.rows]
        for g in grams:
            doc_freq.update(g.keys())
        n = max(len(self.rows), 1)
        self.idf = {t: math.log(n / df) + 1.0 for t, df in doc_freq.items()}
        self.vectors = [self._weigh(g) for g in grams]
        self.right = [student_is_right(r) for r in self.rows]

    def _weigh(self, grams: Counter) -> dict[str, float]:
        vec = {t: c * self.idf.get(t, 1.0) for t, c in grams.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def nearest(self, row: dict, k: int) -> list[tuple[float, dict]]:
        if k <= 0 or not self.rows:
            return []
        query = self._weigh(_trigrams(row["task"]))
        right = student_is_right(row)
        scored = []
        for i, cand in enumerate(self.rows):
            if cand["language"] != row["language"] or cand["subject"] != row["subject"]:
                continue
            sim = sum(w * self.vectors[i].get(t, 0.0) for t, w in query.items())
            # пример с тем же исходом (верно / неверно) учит нужной форме ответа
            if self.right[i] == right:
                sim += 0.5
            scored.append((sim, cand))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:k]
