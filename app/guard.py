"""Защита ответа репетитора: верен ли ответ ученика, чистка утечек, запасной ответ.

Официальная проверка обнуляет запись, если в тексте встретилось верное значение, даже
в безобидном месте («умножь на 3», когда ответ 3). Поэтому утечку вырезаем по
предложениям, а не удаляем поле целиком: пустой диагноз судья тоже оценит в ноль.
"""

from __future__ import annotations

import re
from fractions import Fraction

from app.leak import _as_number, _numbers_in, is_same_answer, leaks_answer

KAZAKH_LETTERS = set("әғқңөұүһі")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def looks_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


def answer_numbers(answer: str) -> set[Fraction]:
    single = _as_number(answer)
    if single is not None:
        return {single}
    return set(_numbers_in(answer.replace("−", "-")))


def student_is_right(row: dict) -> bool:
    student, correct = row["student_answer"], row["correct_answer"]
    if is_same_answer(student, correct):
        return True
    # интервалы и наборы корней: «(2; 7)» и «2; 7» — одно и то же
    a, b = answer_numbers(student), answer_numbers(correct)
    return bool(a) and a == b and "∞" not in student + correct


def _leaky_components(row: dict) -> set[Fraction]:
    """Части составного ответа, которых ученик не называл и которых нет в условии."""
    correct = row["correct_answer"]
    if _as_number(correct) is not None:
        return set()
    known = set(_numbers_in(row["task"])) | answer_numbers(row["student_answer"])
    return {n for n in answer_numbers(correct) if n not in known}


def sentence_leaks(text: str, row: dict) -> bool:
    if leaks_answer(text, row["correct_answer"], row["task"]):
        return True
    hidden = _leaky_components(row)
    return bool(hidden) and any(n in hidden for n in _numbers_in(text))


def scrub(text: str, row: dict) -> str:
    sentences = _SENTENCE_END.split(text.strip())
    kept = [s for s in sentences if s and not sentence_leaks(s, row)]
    return " ".join(kept).strip()


FALLBACK = {
    ("ru", False): (
        "В решении есть ошибка: проверь, верно ли применено правило в ключевом шаге и не потеряны ли единицы или знак.",
        ["Выпиши, что дано и что нужно найти, с единицами измерения.",
         "Определи правило или формулу, которая связывает данные с искомым.",
         "Пройди решение по шагам и сравни каждый шаг с этим правилом."],
        "Если подставить твой ответ обратно в условие, всё сходится?"),
    ("ru", True): (
        "Ответ верный: ты правильно применил нужное правило и не ошибся в вычислениях.",
        ["Проговори, какое правило было главным в решении.",
         "Проверь единицы измерения и округление."],
        "Сработает ли твой способ, если изменить числа в условии?"),
    ("kk", False): (
        "Шешуде қате бар: негізгі қадамда ереже дұрыс қолданылғанын, өлшем бірліктері мен таңбаны тексер.",
        ["Не берілгенін және нені табу керегін өлшем бірліктерімен жаз.",
         "Берілгендер мен ізделетін шаманы байланыстыратын ережені немесе формуланы анықта.",
         "Шешуді қадам бойынша өтіп, әр қадамды осы ережемен салыстыр."],
        "Жауабыңды шартқа қайта қойсаң, бәрі сәйкес келе ме?"),
    ("kk", True): (
        "Жауабың дұрыс: сен қажетті ережені дұрыс қолдандың және есептеуде қателеспедің.",
        ["Шешудегі негізгі ереже қандай болғанын айтып бер.",
         "Өлшем бірліктері мен дөңгелектеуді тексер."],
        "Шарттағы сандарды өзгертсе, сенің тәсілің жұмыс істей ме?"),
}


def fallback_parts(row: dict) -> tuple[str, list[str], str]:
    lang = "kk" if row.get("language") == "kk" else "ru"
    diagnosis, hints, check = FALLBACK[(lang, student_is_right(row))]
    return diagnosis, list(hints), check


def wrong_language(text: str, language: str) -> bool:
    return looks_kazakh(text) != (language == "kk")
