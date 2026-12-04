"""
Ядро конвейера: триаж (M0) и извлечение текста (M1).
Веб-интерфейс только вызывает эти функции, вся логика здесь.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import os

import numpy as np
import pymupdf

SCHEMA_VERSION = "1.0"
# Правообладатель изданий — пишется в document.json (rights.holder) и в подписи
# раздела для машин. Задаётся переменной окружения, по умолчанию не указан:
# программа не знает, чьи это книги, и не должна выдумывать.
RIGHTS_HOLDER = os.environ.get("PDF_PIPELINE_RIGHTS_HOLDER") or None

# --- пороги триажа ------------------------------------------------------
MIN_CHARS_PER_PAGE = 100    # меньше — страница считается пустой по тексту
TEXT_RATIO_TEXT = 0.80      # >= 80% текстовых страниц -> текстовый PDF
TEXT_RATIO_SCAN = 0.20      # <= 20% -> скан
SAMPLE_PAGES = 20           # сколько страниц смотрим у толстых книг
GARBLED_RATIO = 0.15        # доля мусорных символов -> битые шрифты

# --- пороги "тяжёлого" скана -------------------------------------------
MIN_GOOD_DPI = 200          # ниже — распознавать будет тяжело
MAX_MIDTONE = 0.28          # доля серых полутонов: фон, шум, просветы
QUALITY_SAMPLE = 3          # сколько страниц рендерим для оценки качества


def sha256(path: Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()



# составные слова, где дефис — часть слова, а не перенос по слогам.
# Если разрыв строки приходится ровно на этот дефис, его нельзя стирать:
# «художественно-\nпромышленная» должно остаться «художественно-промышленная»,
# а не слипнуться в «художественнопромышленная» — иначе поиск по названию
# организации перестаёт работать. Список не претендует на полноту,
# это конкретные повторяющиеся случаи, а не общее правило.
_HYPHEN_KEEP = {
    "санкт", "усть", "юго", "северо", "южно", "западно", "восточно", "северно",
    "художественно", "историко", "научно", "технико", "финансово",
    "профессионально", "учебно", "медико", "военно", "физико", "химико",
    "литературно", "общественно", "социально", "естественно",
}


def soft_clean(text: str) -> str:
    # \u041c\u044f\u0433\u043a\u0438\u0439 \u043f\u0435\u0440\u0435\u043d\u043e\u0441 (U+00AD) \u2014 \u0441\u0438\u043c\u0432\u043e\u043b \u043f\u043e \u043e\u043f\u0440\u0435\u0434\u0435\u043b\u0435\u043d\u0438\u044e \u043d\u0435\u0432\u0438\u0434\u0438\u043c\u044b\u0439, \u043e\u0442\u043c\u0435\u0447\u0430\u0435\u0442
    # \u043c\u0435\u0441\u0442\u043e \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e\u0433\u043e \u043f\u0435\u0440\u0435\u043d\u043e\u0441\u0430, \u0430 \u043d\u0435 \u043d\u0430\u0441\u0442\u043e\u044f\u0449\u0438\u0439 \u0434\u0435\u0444\u0438\u0441. \u0423 PDF \u0441 \u0442\u0435\u043a\u0441\u0442\u043e\u0432\u044b\u043c
    # \u0441\u043b\u043e\u0435\u043c \u043e\u0442 \u0441\u0442\u043e\u0440\u043e\u043d\u043d\u0435\u0433\u043e OCR (\u043d\u0430\u043f\u0440\u0438\u043c\u0435\u0440, producer: ABBYY FineReader) \u043e\u043d
    # \u0441\u0442\u043e\u0438\u0442 \u0431\u0443\u043a\u0432\u0430\u043b\u044c\u043d\u043e \u043d\u0430 \u043a\u0430\u0436\u0434\u043e\u043c \u0441\u043b\u043e\u0433\u0435, \u043d\u0435\u0437\u0430\u0432\u0438\u0441\u0438\u043c\u043e \u043e\u0442 \u0442\u043e\u0433\u043e, \u043f\u0435\u0440\u0435\u043d\u0435\u0441\u043b\u0430\u0441\u044c
    # \u0441\u0442\u0440\u043e\u043a\u0430 \u043d\u0430 \u0441\u0430\u043c\u043e\u043c \u0434\u0435\u043b\u0435 \u0438\u043b\u0438 \u043d\u0435\u0442. \u0421\u0430\u043c pymupdf4llm \u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u0435\u0442 \u2014 \u043f\u0440\u0438
    # \u0441\u043a\u043b\u0435\u0439\u043a\u0435 \u0430\u0431\u0437\u0430\u0446\u0430 \u0432 \u043e\u0434\u043d\u0443 \u0441\u0442\u0440\u043e\u043a\u0443 \u043c\u0435\u043d\u044f\u0435\u0442 \u043f\u0435\u0440\u0435\u043d\u043e\u0441 \u0441\u0442\u0440\u043e\u043a\u0438 \u043d\u0430 \u043f\u0440\u043e\u0431\u0435\u043b, \u043d\u043e
    # \u043c\u044f\u0433\u043a\u0438\u0439 \u043f\u0435\u0440\u0435\u043d\u043e\u0441 \u0440\u044f\u0434\u043e\u043c \u043d\u0435 \u0442\u0440\u043e\u0433\u0430\u0435\u0442, \u0438 \u0441\u043b\u043e\u0432\u043e, \u0440\u0430\u0437\u043e\u0440\u0432\u0430\u043d\u043d\u043e\u0435 \u043d\u0430 \u043a\u043e\u043d\u0446\u0435
    # \u0441\u0442\u0440\u043e\u043a\u0438, \u0440\u0430\u0441\u043f\u0430\u0434\u0430\u0435\u0442\u0441\u044f \u043d\u0430 \u0434\u0432\u0430 \u0433\u043e\u0442\u043e\u0432\u044b\u0445 \u0441\u043b\u043e\u0432\u0430 \u0441 \u043f\u0440\u043e\u0431\u0435\u043b\u043e\u043c \u043f\u043e\u0441\u0435\u0440\u0435\u0434\u0438\u043d\u0435:
    # \u00ab\u0447\u0442\u043e\xad \u0431\u044b\u00bb \u0432\u043c\u0435\u0441\u0442\u043e \u00ab\u0447\u0442\u043e\u0431\u044b\u00bb. \u0423\u0431\u0438\u0440\u0430\u0435\u043c \u043c\u044f\u0433\u043a\u0438\u0439 \u043f\u0435\u0440\u0435\u043d\u043e\u0441 \u0432\u043c\u0435\u0441\u0442\u0435 \u0441 \u043b\u044e\u0431\u044b\u043c
    # \u043f\u0440\u043e\u0431\u0435\u043b\u043e\u043c \u0438\u043b\u0438 \u043f\u0435\u0440\u0435\u0432\u043e\u0434\u043e\u043c \u0441\u0442\u0440\u043e\u043a\u0438 \u0441\u0440\u0430\u0437\u0443 \u043f\u043e\u0441\u043b\u0435 \u043d\u0435\u0433\u043e \u2014 \u0442\u0430\u043c, \u0433\u0434\u0435 \u043e\u043d \u0441\u0442\u043e\u0438\u0442,
    # \u0441\u043b\u043e\u0432\u043e \u0434\u043e\u043b\u0436\u043d\u043e \u0441\u043a\u043b\u0435\u0438\u0442\u044c\u0441\u044f \u0446\u0435\u043b\u0438\u043a\u043e\u043c, \u0430 \u043d\u0435 \u043f\u0440\u0435\u0432\u0440\u0430\u0442\u0438\u0442\u044c\u0441\u044f \u0432 \u0434\u0432\u0430 \u0440\u0430\u0437\u043d\u044b\u0445.
    # \u041d\u0435 \u0442\u043e\u0442 \u0441\u043b\u0443\u0447\u0430\u0439, \u0447\u0442\u043e \u043d\u0438\u0436\u0435 \u0441 \u043d\u0430\u0441\u0442\u043e\u044f\u0449\u0438\u043c \u0434\u0435\u0444\u0438\u0441\u043e\u043c: \u0443 \u043c\u044f\u0433\u043a\u043e\u0433\u043e \u043f\u0435\u0440\u0435\u043d\u043e\u0441\u0430 \u043d\u0435\u0442
    # \u0440\u0430\u0437\u0432\u0438\u043b\u043a\u0438 \u00ab\u043f\u043e\u0441\u0442\u043e\u044f\u043d\u043d\u044b\u0439 \u0438\u043b\u0438 \u043f\u043e \u0441\u043b\u043e\u0433\u0430\u043c\u00bb \u2014 \u043f\u043e \u043e\u043f\u0440\u0435\u0434\u0435\u043b\u0435\u043d\u0438\u044e \u0441\u0438\u043c\u0432\u043e\u043b\u0430 \u043e\u043d
    # \u043d\u0435\u0432\u0438\u0434\u0438\u043c, \u0442\u043e \u0435\u0441\u0442\u044c \u043d\u0435 \u043d\u0435\u0441\u0451\u0442 \u0441\u043c\u044b\u0441\u043b\u0430 \u0441\u0430\u043c \u043f\u043e \u0441\u0435\u0431\u0435.
    text = re.sub(r"\u00ad[ \t\n]*", "", text)

    def _join_hyphen(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if left.lower() in _HYPHEN_KEEP:
            return f"{left}-{right}"      # постоянный дефис — оставляем
        return f"{left}{right}"           # перенос по слогам — склеиваем

    text = re.sub(r"(\w+)-\n(\w+)", _join_hyphen, text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()



# Latin-1 Supplement — в русской книге таких букв быть не должно, зато
# именно в этот диапазон попадают байты CP1251, прочитанные как Latin-1.
# Нужна цепочка минимум из трёх букв подряд: испорченное русское слово
# целиком лежит в этом диапазоне, а во французском или немецком тексте
# буква с диакритикой стоит одна среди обычных латинских («Café»,
# «Müller»). Без этого условия «Café» превращалось в «Cafй» — поймано на
# проверке до того, как попало в работу: одиночная буква после замены
# тривиально «стопроцентно кириллическая» и проходила проверку доли.
_MOJIBAKE_RE = re.compile(r"[À-ÿ]{3,}")


def fix_mojibake(text: str) -> tuple[str, int]:
    """
    Чинит порчу кодировки вида «Áîãäàí Êîâàëü÷óê» вместо «Богдан Ковальчук».

    Механизм установлен точно, не угадан: у PDF в декоративном шрифте
    заголовка (например, подшитый субсет «a_Assuan») битая таблица
    ToUnicode, и байты CP1251 достаются читателю как Latin-1. Обратное
    преобразование однозначное: latin1 -> cp1251. Найдено на двух реальных
    детских книгах, и там же подтверждено независимо — то же имя автора на
    последней странице набрано другим шрифтом и читается верно.

    Подставляется только если результат стал кириллицей — та же защита, что
    у `fix_homoglyphs`: не превращать случайно настоящий французский или
    немецкий текст в кашу.
    """
    fixes = 0

    def repl(m: re.Match) -> str:
        nonlocal fixes
        s = m.group(0)
        try:
            candidate = s.encode("latin1").decode("cp1251")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return s
        if _cyr_share(candidate) < 0.9:
            return s
        fixes += 1
        return candidate

    return _MOJIBAKE_RE.sub(repl, text), fixes


def text_from_geometry(boxes: list[dict], line_tol: float = 3.0) -> str:
    """
    Собирает текст страницы по координатам слов: слова с одинаковой
    вертикальной позицией — одна строка, строки идут сверху вниз.

    Зачем не взять просто сырое извлечение: оно разбивает на строки по
    пробелам в вёрстке. В книге с выключкой по ширине («Внутри было
    прохладно и безопасно» — все пять слов на одной строке, y=183, но с
    широкими пробелами) получался столбик из отдельных слов, а синтезатор
    речи для незрячего читателя делает паузу на каждой строке, то есть
    после каждого слова. Просто склеить все строки подряд тоже нельзя:
    в выходных данных каталога фамилии стоят на разных строках, и
    слипаться в один абзац они не должны — проверено на реальном
    каталоге с выходными данными на последней странице.

    Абзац отделяется там, где вертикальный промежуток между строками
    заметно больше обычного межстрочного для этой страницы.
    """
    if not boxes:
        return ""
    lines: dict[int, list[dict]] = {}
    for b in boxes:
        lines.setdefault(round(b["top"] / line_tol), []).append(b)

    keys = sorted(lines)
    tops = [min(b["top"] for b in lines[k]) for k in keys]
    gaps = [b - a for a, b in zip(tops, tops[1:])]
    typical = sorted(gaps)[len(gaps) // 2] if gaps else 0.0

    out: list[str] = []
    for n, k in enumerate(keys):
        row = " ".join(b.get("text") or "" for b in sorted(lines[k], key=lambda b: b["left"]))
        if n and typical and (tops[n] - tops[n - 1]) > 1.6 * typical:
            out.append("")          # пустая строка — граница абзаца
        out.append(row.strip())
    return "\n".join(x for x in out if x is not None).strip()


_ORDER_WORD_RE = re.compile(r"\w+", re.UNICODE)


def word_order_differs(layout_text: str, raw_text: str) -> bool:
    """
    Признак того, что два способа извлечения разошлись именно в порядке
    слов, а не в содержании: набор слов совпадает точь-в-точь, а
    последовательность разная. Значит один из двух точно перепутал
    порядок — какой именно, решает `order_by_geometry`, не догадка.
    """
    lw = _ORDER_WORD_RE.findall(layout_text.lower())
    rw = _ORDER_WORD_RE.findall(raw_text.lower())
    return bool(lw) and bool(rw) and sorted(lw) == sorted(rw) and lw != rw


def geometric_word_order(boxes: list[dict], line_tol: float = 3.0) -> list[str]:
    """
    Порядок слов, каким он физически стоит на странице: сверху вниз по
    строкам, внутри строки слева направо. Берётся из координат слов самого
    PDF (те же, что использует детектор таблиц) — это не эвристика о
    правильном чтении, а измерение по странице.
    """
    ws = sorted(boxes, key=lambda b: (round(b["top"] / line_tol), b["left"]))
    words: list[str] = []
    for b in ws:
        words += _ORDER_WORD_RE.findall((b.get("text") or "").lower())
    return words


def order_by_geometry(layout_text: str, raw_text: str, boxes: list[dict]) -> bool:
    """
    Решает, чей порядок слов ближе к физической странице. Возвращает True,
    если правее сырое извлечение (тогда его и надо брать).

    Зачем понадобилось: pymupdf4llm путает порядок там, где абзац в PDF
    оформлен необычно — по одному слову на строку (декоративный приём,
    встречается в детских книгах). «Внутри было прохладно и безопасно»
    превращалось в «было и безопасно. Внутри прохладно»: слова целые,
    набор тот же, поэтому ни словарь, ни соотношение длин это не ловят.

    Но обратное тоже бывает, и чаще: на обычной странице с заданиями
    сырое извлечение выдавало текст почти задом наперёд, а разметчик был
    прав. Сначала было сделано «сырое всегда правее» — на реальном
    прогоне это испортило 6 книг из 19, поймано сравнением с прошлым
    результатом. Поэтому решает не предположение, а измерение: чей
    порядок ближе к порядку слов по координатам на странице.
    """
    geom = geometric_word_order(boxes)
    if not geom:
        return False
    lw = _ORDER_WORD_RE.findall(layout_text.lower())
    rw = _ORDER_WORD_RE.findall(raw_text.lower())
    to_layout = SequenceMatcher(None, geom, lw).ratio()
    to_raw = SequenceMatcher(None, geom, rw).ratio()
    return to_raw > to_layout


# латинские буквы, неотличимые на вид от кириллических
_LAT2CYR = str.maketrans("ABCEHKMOPTXacekopxyu", "АВСЕНКМОРТХасекорхуи")
_CYR = re.compile(r"[а-яёА-ЯЁ]")
_LAT = re.compile(r"[a-zA-Z]")


def _cyr_share(s: str) -> float:
    c, l = len(_CYR.findall(s)), len(_LAT.findall(s))
    return c / (c + l) if c + l else 0.0


def fix_homoglyphs(text: str) -> tuple[str, int]:
    """
    Распознавание часто подставляет латинские буквы вместо кириллических:
    «Tak» вместо «так», «BBK» вместо «ББК». Глазами не видно, а поиск ломается.
    Чиним только там, где вокруг русский текст, и только если слово после
    замены становится целиком кириллическим. Английские абзацы не трогаем.
    """
    fixed = 0
    out = []
    for para in text.split("\n\n"):
        if _cyr_share(para) < 0.7:
            out.append(para)
            continue

        def repl(match):
            nonlocal fixed
            w = match.group(0)
            if len(w) < 2:
                # Однобуквенный токен — это не слово, чинить нечего: реальных
                # слов в один символ не бывает, зато именно так выглядят имена
                # HTML-тегов от разметчика («u» в <u>…</u>, «a» в <a href=…>).
                # Без этой границы «u» превращалась в кириллическую «и», тег
                # ломался в «<и>…</и>», и наш же strip_markup его не узнавал —
                # обрывок разметки утекал в TXT, тот самый баг, что чинили раньше.
                return w
            if not _LAT.search(w):
                return w
            candidate = w.translate(_LAT2CYR)
            if _LAT.search(candidate):      # осталась латиница — не наш случай
                return w
            fixed += 1
            return candidate

        out.append(re.sub(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё-]*", repl, para))
    return "\n\n".join(out), fixed


# TXT — это версия для чтения вслух: её слушают синтезаторы речи и программы
# экранного доступа, ради чего проект во многом и затевался. Разметка в неё
# попадать не должна. Разметчик оставляет в тексте служебные вставки HTML —
# комментарии вокруг текста, найденного внутри иллюстрации, и переносы <br>;
# прежняя чистка сносила только символ «>», превращая их в обрывки
# «<!-- Start of picture text --» и «<br», которые диктор прочитает вслух.
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HTML_BR = re.compile(r"<br\s*/?>", re.I)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^<>]{0,200}>")


# Таблицы разметчик отдаёт трубами Markdown. В Markdown это уместно, в TXT —
# нет: диктор читает «вертикальная черта» между каждой ячейкой, а строка-
# разделитель «|---|---|» превращается в набор тире. Содержимое ячеек при этом
# нужно сохранить целиком — структуру таблицы программа и так не восстанавливает
# и честно помечает страницу как table_like, но текст из ячеек терять нельзя.
_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _flatten_table_row(line: str) -> str | None:
    """
    Строка таблицы -> обычная строка: ячейки через тире, труб не остаётся.
    None означает, что строку надо выбросить совсем.
    """
    # строкой таблицы считаем только то, что начинается с трубы: случайная
    # труба посреди обычного текста таблицей не является
    if not line.lstrip().startswith("|"):
        return line
    if _MD_TABLE_SEP.match(line):
        return None                    # строка-разделитель содержания не несёт
    # перенос внутри ячейки для чтения вслух — это просто пробел
    cells = [c.strip() for c in _HTML_BR.sub(" ", line).strip().strip("|").split("|")]
    return " — ".join(c for c in cells if c)


def strip_markup(md: str) -> str:
    """
    Убирает разметку из Markdown, оставляя сам текст.

    Порядок здесь важен. Строка таблицы в Markdown — это одна строка, а
    переносы внутри ячеек сделаны через <br>. Если сначала развернуть <br>
    в переводы строк, строка таблицы развалится на несколько и разобрать её
    уже нельзя. Поэтому таблицы разбираются первыми, и только потом <br>
    превращается в перенос в обычном тексте. Снятие звёздочек и решёток —
    последним: иначе оно съело бы «>» и покрошило теги на обрывки.
    """
    text = _HTML_COMMENT.sub("", md)
    # строки-разделители выбрасываются целиком, а не оставляют пустую строку:
    # иначе первая строка таблицы отрывается от остальных и читается как заголовок
    rows = (_flatten_table_row(l) for l in text.split("\n"))
    text = "\n".join(r for r in rows if r is not None)
    text = _HTML_BR.sub("\n", text)
    text = _HTML_TAG.sub("", text)
    return re.sub(r"^#+\s*|[*_`>]", "", text, flags=re.M)


# --- название издания и ISBN ---------------------------------------------
#
# Название — единственное место реестра, где легко начать врать. Поэтому
# программа не выбирает «самое похожее на название», а идёт по источникам
# в порядке надёжности и записывает, откуда взяла: metadata (так сказано
# в самом файле), layout (выделено на титульном листе кеглем или прописными),
# ocr (то же, но с распознанного скана), filename (не нашли, взяли имя файла).
# Поле title_source видно в реестре — оператор сразу знает, чему верить.

_META_JUNK = {"", "(anonymous)", "untitled", "без имени", "документ", "document"}
_SECTION_WORDS = {"содержание", "оглавление", "введение", "аннотация", "summary"}


def _meta_title(meta_title: str, filename: str) -> str | None:
    """Название из метаданных PDF, если оно не мусор и не то же имя файла."""
    t = (meta_title or "").strip()
    if t.lower() in _META_JUNK or len(t) < 4:
        return None
    if t.lower().endswith(".pdf"):
        return None
    # генераторы часто кладут в метаданные имя файла или путь
    stem = Path(filename).stem
    if t == stem or t.replace(" ", "_") == stem or t.startswith("Microsoft Word -"):
        return None
    return t


def _is_caps(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 4:
        return False
    return sum(1 for c in letters if c.isupper()) / len(letters) >= 0.8


def _clean_title(parts: list[str]) -> str | None:
    t = re.sub(r"\s+", " ", " ".join(parts)).strip(" .,:;-–—_")
    if len(t) < 4 or len(t) > 200:
        return None
    if t.lower() in _SECTION_WORDS:
        return None
    if sum(1 for c in t if c.isalpha()) < 4:
        return None
    return t


def title_from_layout(page) -> str | None:
    """
    Название по вёрстке титульного листа. Два признака, в таком порядке:
    самый крупный кегль на странице, а среди строк этого кегля — набранные
    прописными. Второй признак нужен там, где вся страница набрана одним
    кеглем и заголовок выделен только капителью: так устроены титульные
    листы учебных изданий.
    """
    lines = []
    for b in page.get_text("dict").get("blocks", []):
        for l in b.get("lines", []):
            txt = "".join(sp["text"] for sp in l.get("spans", [])).strip()
            if txt and l.get("spans"):
                lines.append({"text": txt, "size": round(max(sp["size"] for sp in l["spans"]), 1),
                              "top": l["bbox"][1]})
    if not lines:
        return None

    top_limit = page.rect.height * 0.75          # выходные данные внизу — не название
    lines = [l for l in lines if l["top"] <= top_limit]
    if not lines:
        return None

    biggest = max(l["size"] for l in lines)
    candidates = [l for l in lines if l["size"] >= biggest - 0.1]

    caps = [l for l in candidates if _is_caps(l["text"])]
    chosen = sorted(caps or candidates, key=lambda l: l["top"])

    # берём только строки, идущие подряд: заголовок — это несколько строк
    # вплотную, а не всё крупное, что нашлось по странице. Без этого из
    # страницы с однородным кеглем собирается бессмыслица из обрывков
    # («1. Задание меры», «Инженерные»).
    step = biggest * 2.2
    run = [chosen[0]]
    for prev, cur in zip(chosen, chosen[1:]):
        if cur["top"] - prev["top"] > step:
            break
        run.append(cur)
    return _clean_title([l["text"] for l in run[:4]])


# страница выходных данных: УДК, ББК, ISBN, «печатается по решению».
# Названия там нет, а крупный шрифт есть — если её принять за титульную,
# в реестр уедет кусок библиографического шифра вместо названия книги.
_IMPRINT_MARKERS = ("удк", "ббк", "isbn", "печатается по решению", "составитель")


def looks_like_imprint(text: str) -> bool:
    head = (text or "")[:400].lower()
    return sum(1 for m in _IMPRINT_MARKERS if m in head) >= 2


_STRIP = ".,;:()»«|!'\""


def title_from_boxes(boxes: list[dict] | None, page_text: str = "") -> str | None:
    """
    Название с распознанного скана. Текстового слоя нет, кегля тоже нет —
    есть только высота распознанных слов, поэтому судим по ней.

    Правило нарочно строгое. Неверное название в реестре хуже, чем честное
    «имя файла»: первое выглядит достоверно и разъедется по другим системам,
    второе человек увидит и поправит. Поэтому если у страницы нет внятного
    перепада в высоте букв или она похожа на выходные данные — не гадаем.
    """
    if not boxes or looks_like_imprint(page_text):
        return None

    # Шум от плохого скана даёт отдельные «слова» с огромной и неверной высотой:
    # исковерканный прямоугольник вместо буквы, обрывок линии таблицы. Разброс
    # высоты один и тот же что у настоящего декоративного заголовка каталога,
    # что у мусора на анкете — по одной высоте их не отличить. Отличает
    # уверенность и длина: заголовок — это настоящие слова, распознанные
    # уверенно (90%+), а мусор — короткие обрывки на грани или ниже уверенности
    # Tesseract в самом себе. Порог уверенности взят заметно строже общего
    # WEAK_WORD_CONF: здесь неверная догадка идёт не в список «посмотри сам»,
    # а прямо в название издания, а это записывается как факт.
    words = [b for b in boxes if b["conf"] >= 70 and b["height"] > 0
             and len(b["text"].strip(_STRIP)) >= 3]
    if len(words) < 2:
        return None

    heights = sorted(b["height"] for b in words)
    median = heights[len(heights) // 2]
    tallest = heights[-1]
    if tallest < median * 1.6:
        return None                      # страница набрана ровно, титула не видно

    limit = max(median * 1.6, tallest * 0.7)
    big = [b for b in words if b["height"] >= limit]
    if not (1 <= len(big) <= 12):
        return None

    # собираем по строкам: сначала сверху вниз, внутри строки — слева направо
    line_h = max(median, 1)
    big.sort(key=lambda b: (round(b["top"] / line_h), b["left"]))
    return _clean_title([b["text"].strip() for b in big])


_ISBN_RE = re.compile(r"ISBN[\s:]*([0-9][0-9\-\s–—]{8,24}[0-9Xx])")


def _isbn_valid(digits: str) -> bool:
    if len(digits) == 13 and digits.isdigit():
        s = sum((1 if i % 2 == 0 else 3) * int(c) for i, c in enumerate(digits))
        return s % 10 == 0
    if len(digits) == 10:
        body, check = digits[:9], digits[9].upper()
        if not body.isdigit():
            return False
        s = sum((10 - i) * int(c) for i, c in enumerate(body))
        s += 10 if check == "X" else (int(check) if check.isdigit() else 0)
        return s % 11 == 0
    return False


def find_isbn(text: str) -> str | None:
    """
    ISBN из текста — только тот, что сошёлся по контрольной цифре.
    На распознанном скане цифры путаются, и без проверки сюда легко попал бы
    правдоподобный, но неверный номер. Контрольная сумма как раз и решает,
    имеем мы право его записать или нет.
    """
    for m in _ISBN_RE.finditer(text or ""):
        raw = re.sub(r"[\s–—]", "-", m.group(1))
        digits = re.sub(r"[^0-9Xx]", "", raw)
        if _isbn_valid(digits):
            return raw.strip("-")
    return None


def garbled_ratio(text: str) -> float:
    if not text:
        return 0.0
    allowed = ".,;:!?()[]{}«»\"'-–—/\\%№&@#*+=<>|_~$§"
    bad = sum(1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in allowed))
    return bad / len(text)


def pick_pages(total: int, limit: int) -> list[int]:
    if total <= limit:
        return list(range(total))
    step = total / limit
    return sorted({int(i * step) for i in range(limit)})


def scan_quality(doc, page_numbers=None) -> dict:
    """Качество скана: разрешение и зашумлённость. Только по содержательным страницам."""
    dpis, midtones = [], []
    pool = page_numbers if page_numbers else list(range(doc.page_count))
    if not pool:
        return {"dpi": None, "midtone": None}
    for i in [pool[j] for j in pick_pages(len(pool), QUALITY_SAMPLE)]:
        page = doc[i]
        w_in = page.rect.width / 72.0
        for img in page.get_images(full=True):
            try:
                info = doc.extract_image(img[0])
                if w_in > 0 and info.get("width"):
                    dpis.append(info["width"] / w_in)
            except Exception:
                pass
        try:
            pix = page.get_pixmap(dpi=90, colorspace=pymupdf.csGRAY)
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            midtones.append(float(((arr > 60) & (arr < 200)).mean()))
        except Exception:
            pass

    return {
        "dpi": round(float(np.median(dpis)), 0) if dpis else None,
        "midtone": round(float(np.mean(midtones)), 3) if midtones else None,
    }


def page_role(page, doc=None) -> tuple[str, dict]:
    """
    Чем является страница: текст, иллюстрация, обложка или пустая.
    Обложки, форзацы и вклейки не должны влиять ни на вердикт, ни на распознавание.

    Сначала смотрим в текстовый слой, и только потом — на картинку страницы.
    Оценка по пикселям (много цвета, мало белого) нужна там, где спросить
    больше некого, то есть на сканах. Если у страницы есть собственный текст,
    спорить с ним незачем: это факт, а не догадка по доле белого.
    """
    chars = len((page.get_text("text") or "").strip())

    pix = page.get_pixmap(dpi=70)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    rgb = arr[:, :, :3].astype(np.int16)
    gray = rgb.mean(axis=2)

    m = {
        "white": round(float((gray > 200).mean()), 3),      # доля бумаги
        "sat": round(float((rgb.max(axis=2) - rgb.min(axis=2)).mean()), 1),  # цветность
        "ink": round(float((gray < 100).mean()), 4),        # доля тёмного
        "midtone": round(float(((gray > 60) & (gray < 200)).mean()), 3),
        "chars": chars,
    }

    if chars >= MIN_CHARS_PER_PAGE:
        return "text", m
    if m["white"] > 0.985 and m["ink"] < 0.002:
        return "blank", m
    if m["white"] < 0.60 or m["sat"] > 12:
        return "image", m
    return "text", m


ROLE_LABELS = {"text": "текст", "image": "иллюстрация", "blank": "пустая", "cover": "обложка"}


def classify_pages(doc) -> list[dict]:
    """Роль каждой страницы. Первые и последние иллюстрации помечаются обложкой."""
    roles = []
    for i in range(doc.page_count):
        role, m = page_role(doc[i])
        roles.append({"page": i + 1, "role": role, **m})

    # обложкой считаем только самую первую и самую последнюю страницу,
    # остальное нетекстовое остаётся иллюстрацией или форзацем
    for i in (0, doc.page_count - 1):
        if 0 <= i < len(roles) and roles[i]["role"] == "image":
            roles[i]["role"] = "cover"

    # На скане «иллюстрацией» по пикселям выходит и текстовая страница на цветной
    # бумаге или с цветной картинкой над текстом: титул, выходные данные, оглавление,
    # английское резюме в художественном альбоме. Пропустить её — потерять текст
    # целиком. Поэтому такие страницы быстро читаем Tesseract и смотрим, есть ли там
    # связный текст: это проверка фактом, а не догадка по доле белого. Только для
    # сканов: у текстового PDF слово остаётся за его собственным слоем.
    with_layer = sum(1 for r in roles if r["chars"] >= MIN_CHARS_PER_PAGE)
    if with_layer * 2 <= len(roles):
        for r in roles:
            if r["role"] == "image":
                words = probe_text_words(doc[r["page"] - 1])
                if words is not None:
                    r["probe_words"] = words
                    if words >= PROBE_MIN_WORDS:
                        r["role"] = "text"
    return roles


PROBE_DPI = 150          # для «есть ли здесь текст» хватает; 300 не нужно
PROBE_MIN_WORDS = 15     # на иллюстрациях без текста в корпусе — 0, на титулах — от 19
PROBE_MIN_CONF = 80


def probe_text_words(page) -> int | None:
    """Сколько слов (от трёх букв) Tesseract уверенно читает на странице.
    None — проверить нечем (нет Tesseract или он упал); тогда роль не меняем."""
    if not shutil.which("tesseract"):
        return None
    png = page.get_pixmap(dpi=PROBE_DPI, colorspace=pymupdf.csGRAY).tobytes("png")
    try:
        out = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "3", "tsv"],
                             input=png, capture_output=True, timeout=120)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if out.returncode != 0:
        return None
    words = 0
    for line in out.stdout.decode("utf-8", "replace").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12 or not parts[11].strip():
            continue
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        if conf >= PROBE_MIN_CONF and len(re.sub(r"[^A-Za-zА-Яа-яЁё]", "", parts[11])) >= 3:
            words += 1
    return words


# --- детекторы трудных мест на странице -----------------------------------
#
# Не пытаются распознать таблицу или формулу правильно — Tesseract для этого
# не предназначен, у таблицы после него теряется структура строк и столбцов,
# формула превращается в кашу из случайных символов. Задача этих функций
# скромнее: заметить, что здесь что-то не так, и пометить страницу, а не
# выдать её как обычный текст, в котором просто ошибся десяток букв.

FORMULA_SYMBOLS = set("∑∫√±≤≥≈∞≠÷×∂∆αβγδεθλμπσφχψω")
FORMULA_PATTERN = re.compile(
    r"[a-zA-Zа-яА-Я]\s*[=≈≤≥]\s*[\d.\-]|[a-zA-Zа-яА-Я][²³¹⁰⁴⁵⁶⁷⁸⁹]|[⁄∕]\s*[a-zA-Zа-яА-Я\d]"
)


def detect_formula(text: str) -> bool:
    """Грубая эвристика: заметно математических символов и конструкций на странице."""
    symbols = sum(1 for ch in text if ch in FORMULA_SYMBOLS)
    patterns = len(FORMULA_PATTERN.findall(text))
    return (symbols + patterns) >= 2


def detect_table(boxes: list[dict] | None, line_tol: int = 12, min_gap_abs: int = 25) -> dict:
    """
    Ищет повторяющиеся большие промежутки между словами на одной высоте —
    признак столбцов. Возвращает флаг и число строк, где это видно,
    не структуру таблицы: где стоит гадать, программа гадать не должна.
    line_tol и min_gap_abs — в тех же единицах, что и координаты boxes
    (пиксели скана при OCR, точки PDF при родном текстовом слое).
    """
    if not boxes or len(boxes) < 6:
        return {"table_like": False, "aligned_lines": 0}

    lines: dict[int, list[dict]] = {}
    for b in sorted(boxes, key=lambda b: b["top"]):
        key = next((k for k in lines if abs(k - b["top"]) <= line_tol), None)
        lines.setdefault(key if key is not None else b["top"], []).append(b)

    gaps_by_line = []
    for words in lines.values():
        if len(words) < 3:
            continue
        words = sorted(words, key=lambda w: w["left"])
        gaps = [words[i + 1]["left"] - (words[i]["left"] + words[i]["width"])
                for i in range(len(words) - 1)]
        if not gaps:
            continue
        med = sorted(gaps)[len(gaps) // 2] or 1
        big = [words[i]["left"] + words[i]["width"] + gaps[i] // 2
               for i, g in enumerate(gaps) if g > 2.5 * med and g > min_gap_abs]
        if big:
            gaps_by_line.append(big)

    # столбец — это большой промежуток, повторяющийся на одном и том же
    # месте в нескольких разных строках подряд
    positions = [x for line in gaps_by_line for x in line]
    aligned = 0
    for x in positions:
        if sum(1 for line in gaps_by_line if any(abs(x - p) <= 20 for p in line)) >= 3:
            aligned += 1
    aligned_lines = len(gaps_by_line) if aligned else 0
    return {"table_like": aligned_lines >= 3, "aligned_lines": aligned_lines}


# «Текстовый PDF» не значит «набран вручную». Издательские сайты и особенно
# книгообменники нередко публикуют PDF, у которых текстовый слой сам получен
# сторонним распознаванием (кто-то отсканировал бумажную книгу и прогнал её
# через ABBYY FineReader или похожий инструмент, прежде чем выложить файл).
# Наш триаж такое не отличает от честного набора — текстовый слой формально
# есть, доля высокая, вердикт TEXT. Но унаследованный слой может нести
# остаточные ошибки исходного распознавания: пропущенное слово, слипшиеся
# без пробела слова — то, что не поймать эвристикой, не как гомоглифы или
# мягкий перенос (это чиним) или таблицы (это только помечаем). Единственное,
# что можно сделать честно, не гадая, — назвать факт по метаданным файла и
# предупредить человека, что стоит присмотреться внимательнее.
_THIRD_PARTY_OCR_MARKERS = (
    "abbyy", "finereader", "readiris", "omnipage", "tesseract",
    "adobe acrobat", "nitro ocr", "soda pdf",
)


def detect_third_party_ocr(doc) -> str | None:
    """Возвращает название инструмента, если метаданные PDF на него указывают."""
    meta = doc.metadata or {}
    for field in ("producer", "creator"):
        value = (meta.get(field) or "").strip()
        low = value.lower()
        for marker in _THIRD_PARTY_OCR_MARKERS:
            if marker in low:
                return value
    return None


# ── Невидимый текст в PDF с текстовым слоем ──────────────────────────────────
#
# Страница выглядит нормально, а в текстовом слое под ней лежит что-то другое.
# В машиночитаемом издании это опаснее, чем битая буква: человек смотрит на
# страницу и видит порядок, а нейросеть читает и цитирует то, чего на странице
# нет. Проверка обязана быть в M1: у распознанных сканов (M2/M3) весь слой
# невидимый по устройству — так и делается PDF с поиском, — и там этот признак
# не значит ничего.
#
# Режим отрисовки текста 3 — «не рисовать» (PDF 32000-1, таблица 106).
HIDDEN_RENDER_MODE = 3
# Ниже этой непрозрачности текст на странице уже не различить.
HIDDEN_MAX_OPACITY = 0.05
HIDDEN_SHOW_CHARS = 200


def _span_text(span: dict) -> str:
    """Собирает строку из символов спана: в texttrace они лежат по одному."""
    out = []
    for ch in span.get("chars") or []:
        code = ch[0] if isinstance(ch, (list, tuple)) else None
        if isinstance(code, int) and code > 31:
            out.append(chr(code))
    return "".join(out).strip()


def _looks_invisible(span: dict) -> bool:
    """
    Невидимый текст: либо явный режим «не рисовать», либо прозрачность почти
    ноль. Цвет здесь сознательно не проверяется: белый текст на тёмной плашке —
    обычная вёрстка заголовков и шапок таблиц, в корпусе такого нашлось 25
    мест в двух книгах, и по цвету они все попали бы в подозрительные.
    """
    if span.get("type") == HIDDEN_RENDER_MODE:
        return True
    opacity = span.get("opacity")
    return (1.0 if opacity is None else opacity) <= HIDDEN_MAX_OPACITY


def find_hidden_text(doc) -> list[dict]:
    """
    Ищет страницы, где рядом с обычным видимым текстом лежит невидимый.

    Признак — смешение на одной странице, и это не придирка: в реальном
    корпусе из 20 книг (686 страниц) страница была либо целиком видимой
    (обычная вёрстка), либо целиком невидимой (скан с текстовым слоем — так и
    делается PDF с поиском). Ни одной смешанной не нашлось, то есть ложных
    срабатываний у признака нет, а поймать он должен именно приписку: текст,
    которого человек на странице не видит, а машина прочитает и процитирует.

    Возвращает сам спрятанный текст, а не «обнаружено подозрительное»: решать,
    приписка это или особенность вёрстки, человеку, и решать он должен по
    тому, что там написано.
    """
    found = []
    for pno in range(doc.page_count):
        page = doc[pno]
        try:
            spans = page.get_texttrace()
        except Exception:
            continue
        visible = hidden = False
        texts = []
        for sp in spans:
            if _looks_invisible(sp):
                hidden = True
                text = _span_text(sp)
                if text:
                    texts.append(text)
            elif _span_text(sp):
                visible = True
        if not (visible and hidden and texts):
            continue
        joined = " ".join(texts)
        found.append({
            "page": pno + 1,
            "text": joined[:HIDDEN_SHOW_CHARS],
            "truncated": len(joined) > HIDDEN_SHOW_CHARS,
            "spans": len(texts),
        })
    return found


def text_layer_is_invisible(doc) -> bool:
    """
    Весь текстовый слой книги невидим — значит страницы это картинки, а текст
    под ними кто-то уже распознал до нас. Сам по себе это не дефект, так
    устроен любой PDF с поиском. Но относиться к такому тексту надо как к
    выводу чужого распознавания, а не к набранному вручную: там свои ошибки,
    и наши проверки для распознанного к нему применимы, а презумпция «в
    текстовом слое написано то, что напечатано» — нет.

    Нужно потому, что метаданные молчат: обе копии каталога «Сина» в корпусе
    пришли без единого следа инструмента в producer/creator, и
    `detect_third_party_ocr` на них не срабатывает.
    """
    seen_text = False
    for pno in range(doc.page_count):
        try:
            spans = doc[pno].get_texttrace()
        except Exception:
            continue
        for sp in spans:
            if not _span_text(sp):
                continue
            seen_text = True
            if not _looks_invisible(sp):
                return False
    return seen_text


def triage(path: Path, original_name: str | None = None) -> dict:
    """M0. Определяет: текстовый PDF, обычный скан или тяжёлый скан."""
    name = original_name or path.name
    rec = {
        "filename": name,
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        "sha256": sha256(path),
    }
    doc = pymupdf.open(path)
    try:
        if doc.needs_pass:
            rec.update(verdict="ERROR", reason="файл защищён паролем")
            return rec

        rec["pages"] = doc.page_count
        meta = doc.metadata or {}
        meta_title = _meta_title(meta.get("title") or "", name)
        rec["title"] = meta_title or Path(name).stem
        rec["title_source"] = "metadata" if meta_title else "filename"
        rec["author"] = (meta.get("author") or "").strip() or None
        rec["has_toc"] = len(doc.get_toc()) > 0
        rec["text_layer_producer"] = detect_third_party_ocr(doc)

        # 1. Определяем, что за страницы в книге
        roles = classify_pages(doc)
        rec["page_roles"] = roles
        content = [r["page"] - 1 for r in roles if r["role"] == "text"]
        skipped = [r["page"] - 1 for r in roles if r["role"] != "text"]
        rec["content_pages"] = len(content)
        rec["skipped_pages"] = {
            "cover": sum(1 for r in roles if r["role"] == "cover"),
            "image": sum(1 for r in roles if r["role"] == "image"),
            "blank": sum(1 for r in roles if r["role"] == "blank"),
        }

        # название по вёрстке титульного листа — только если в метаданных пусто
        if rec["title_source"] == "filename" and content:
            by_layout = title_from_layout(doc[content[0]])
            if by_layout:
                rec["title"], rec["title_source"] = by_layout, "layout"

        if not content:
            q = scan_quality(doc)
            rec.update(q)
            rec["text_ratio"] = 0.0
            rec["verdict"] = "IMAGES_ONLY"
            rec["reason"] = "текстовых страниц не найдено, только иллюстрации и обложки"
            return rec

        # 2. Текстовый слой ищем только на содержательных страницах
        pages = [content[j] for j in pick_pages(len(content), SAMPLE_PAGES)]
        text_pages = total_chars = 0
        sample = []
        for i in pages:
            txt = (doc[i].get_text("text") or "").strip()
            total_chars += len(txt)
            if len(txt) >= MIN_CHARS_PER_PAGE:
                text_pages += 1
            if len(sample) < 3 and txt:
                sample.append(txt[:400])

        checked = len(pages) or 1
        ratio = text_pages / checked
        rec["pages_checked"] = checked
        rec["text_ratio"] = round(ratio, 2)
        rec["avg_chars"] = int(total_chars / checked)
        rec["garbled"] = round(garbled_ratio(" ".join(sample)), 3)
        rec["sample"] = sample[0] if sample else ""

        if ratio >= TEXT_RATIO_TEXT and rec["garbled"] <= GARBLED_RATIO:
            rec["verdict"] = "TEXT"
            rec["reason"] = "текстовый слой есть на всех содержательных страницах"
            return rec

        if ratio >= TEXT_RATIO_TEXT:
            rec["verdict"] = "TEXT_BROKEN"
            rec["reason"] = "текст есть, но похож на кашу из-за шрифтов"
            rec.update(scan_quality(doc, content))
            return rec

        # 3. Качество скана — тоже только по содержательным страницам
        q = scan_quality(doc, content)
        rec.update(q)
        hard = []
        if q["dpi"] is not None and q["dpi"] < MIN_GOOD_DPI:
            hard.append(f"низкое разрешение, {int(q['dpi'])} dpi")
        if q["midtone"] is not None and q["midtone"] > MAX_MIDTONE:
            hard.append("серый фон и шум")
        if ratio > TEXT_RATIO_SCAN:
            hard.append("текст есть лишь на части страниц")

        if hard:
            rec["verdict"] = "SCAN_HARD"
            rec["reason"] = "; ".join(hard)
        else:
            rec["verdict"] = "SCAN"
            rec["reason"] = "чистый скан, распознавание должно пройти нормально"
        return rec
    finally:
        doc.close()


# --- отчёт для человека: что проверить перед публикацией -------------------
#
# Таблицы, формулы, слабые слова программа находит сама, но раньше эта
# информация жила только в document.json, который никто не открывает
# вручную. Для реального сайта мало «программа сделала, что могла» — нужно
# явно показать человеку, куда посмотреть, прежде чем публиковать. Отчёт
# не пытается угадать точнее в сомнительных местах (это и есть риск внести
# новую ошибку вместо старой) — он честно перечисляет, где сама программа
# не уверена, и оставляет решение человеку. Работает на общей схеме
# document.json, одинаково после M1 и после M2/M3.
#
# Первая версия ставила один и тот же тревожный флаг «нужна проверка» и
# книге с одним слабым словом в подписи, и книге с полусотней слабых слов
# и уверенностью 75% — то есть почти всем книгам с хоть одним найденным
# словом. Проверить глазами штук десять так ещё можно, тысячу — уже нет,
# а если флаг горит почти всегда, его быстро перестают замечать вообще —
# это хуже, чем совсем без флага. Поэтому вместо да/нет — три уровня:
# «срочно» (заслуживает внимания раньше остальных), «стоит посмотреть»
# (мелкие мелочи, не горит), «чисто». При большом потоке книг это и есть
# ответ на масштаб: человек в первую очередь разбирает уровень «срочно»,
# по «стоит посмотреть» — выборочно, россыпью, не поштучно.

REVIEW_CONF_THRESHOLD = 92.0   # ниже — уже не идеальный скан, «стоит посмотреть»
URGENT_CONF_THRESHOLD = 80.0   # ниже — явно плохой проход, «срочно»

# --- словарная проверка текста -------------------------------------------
#
# Идея из разбора реального корпуса (17 книг): доля слов, которых нет в
# словаре, по всей книге — грубый инструмент. У обычной книги с профессио-
# нальной лексикой (фамилии, аббревиатуры, термины) она честно проседает до
# 88-92% и это нормально, а редкая слипшаяся ошибка вроде «тогрехожил» тонет
# в тысячах слов и почти не двигает общий процент — не поймать порогом.
# Пробовал ловить это по отклонению процента на странице от медианы по
# книге — на реальных данных давало ложные срабатывания на титульных и
# справочных страницах чаще, чем реальные находки, проверено и отброшено.
#
# Поэтому используется в двух ролях:
#   1) сам список незнакомых слов идёт в review.md как короткая подсказка,
#      где посмотреть глазами — не статус, а адрес (нашёл «тогрехожил» на
#      конкретной странице за секунды, а не за чтение всей книги);
#   2) общий процент по книге — только как страховка от явно провального
#      распознавания целиком, порог откалиброван по факту: худшая из
#      реально проверенных нормальных книг — 88.6%.
# Ниже этой доли совпадения слоя с напечатанным — уже не «книга со сложной
# вёрсткой», а расхождение. Порог поставлен ниже худшей из реально проверенных
# книг (0.576 — скан с чужим распознаванием), калибровка в docs/CHECKLIST.md.
LAYER_MATCH_URGENT = 0.50

DICT_MIN_WORDS = 50          # меньше слов по всей книге — считать нечего
DICT_MIN_PAGE_WORDS = 15     # меньше слов на странице — не группировать отдельно
DICT_WATCH_RATE = 85.0       # ниже — «стоит посмотреть» (ниже худшей нормальной книги)
DICT_URGENT_RATE = 70.0      # ниже — «срочно», запас на случай реально плохого прохода
DICT_WORD_RE = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.IGNORECASE)
# Знак ударения (U+0301) — отдельный символ поверх буквы, а не часть буквы.
# В детских книгах и словарях он стоит сплошь, и слово «цви́ркали» разрывалось
# на «цви» и «ркали»: обе половины честно не находились в словаре и попадали
# в отчёт как подозрительные, хотя слово целое и верное. В сам текст не лезем —
# ударение там на месте и нужно; убираем только перед сверкой со словарём.
_STRESS_RE = re.compile("[\u0300\u0301\u0341]")
DICT_SHOW_LIMIT = 60         # сколько редких слов показывать в review.md

_MORPH = None


def _get_morph():
    global _MORPH
    if _MORPH is None:
        import pymorphy3
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


# Буквы, которые Tesseract путает на старом типографском наборе: у «н», «п»,
# «и» одна и та же пара вертикальных штрихов, отличается только перекладина;
# «з» и «в», «с» и «о», «т» и «г» сливаются, когда краска легла неровно.
# Получено на реальном скане книги 1936 года по ручному эталону, см. CHECKLIST.
CONFUSABLE = {
    "н": "пи", "п": "ниц", "и": "нп", "ц": "п",
    "з": "в", "в": "з", "с": "ое", "о": "с", "е": "с",
    "т": "г", "г": "т", "ш": "щ", "щ": "ш",
}
_CYR_WORD = re.compile(r"[А-Яа-яЁё]+")
# Целое кириллическое слово: не кусок токена вроде «Сау1еПа» с латиницей или цифрой.
_CONF_TOKEN = re.compile(r"(?<![\w-])[А-Яа-яЁё]+(?![\w-])")


def _confusable_variants(w: str, max_subs: int):
    """Все варианты слова с заменой ровно max_subs путаных букв."""
    import itertools
    pos = [i for i, ch in enumerate(w) if ch in CONFUSABLE]
    for idx in itertools.combinations(pos, max_subs):
        for alts in itertools.product(*(CONFUSABLE[w[i]] for i in idx)):
            chars = list(w)
            for i, a in zip(idx, alts):
                chars[i] = a
            yield "".join(chars)


def fix_confusable_word(word: str) -> str | None:
    """
    Исправление для одного слова или None. Срабатывает, только если:
    слова нет в словаре, в нём 3+ буквы, и среди вариантов с заменой одной
    путаной буквы ровно один словарный (если таких нет — двух букв, и тоже
    ровно один). Два и больше словарных варианта — не угадываем, оставляем
    как есть: слово и так попадёт в список «вне словаря» в review.md.
    """
    if len(word) < 4 or not _CYR_WORD.fullmatch(word):
        return None
    # С заглавной — часто имя или фамилия, которых нет в словаре («Верн»
    # превращался в «Верп»): короткие имена не трогаем совсем.
    if word[0].isupper() and len(word) < 5:
        return None
    morph = _get_morph()
    low = word.lower()
    if morph.word_is_known(low):
        return None
    for subs in (1, 2):
        found = {v for v in _confusable_variants(low, subs) if morph.word_is_known(v)}
        if len(found) == 1:
            fixed = found.pop()
            if word.isupper():
                return fixed.upper()
            if word[0].isupper():
                return fixed[0].upper() + fixed[1:]
            return fixed
        if found:
            return None
    return None


def fix_confusables(text: str) -> tuple[str, list[dict]]:
    """
    Словарная правка путаных букв в тексте распознавания (только M2/M3:
    в чужом текстовом слое источник истины — он сам, его не трогаем).
    Возвращает текст и список правок {before, after} — все они идут в
    document.json и review.md, ничего не меняется молча.
    """
    fixes = []

    def repl(m):
        w = m.group(0)
        # Обрывок слова после переноса, который не склеился («фонетиче-\nские»):
        # словарь его не знает, а «исправление» превращает хвост в чужое слово.
        before = text[max(0, m.start() - 4):m.start()]
        if before.rstrip("\n ‘'\"«“").endswith("-"):
            return w
        f = fix_confusable_word(w)
        if f and f != w:
            fixes.append({"before": w, "after": f})
            return f
        return w

    return _CONF_TOKEN.sub(repl, text), fixes


def dictionary_check(pages: list[dict]) -> dict | None:
    """
    Проверяет каждое кириллическое слово книги по словарю русского языка
    (pymorphy3 + открытый словарь OpenCorpora). Латиница, цифры и смешанные
    токены не считаются — это не ошибки, а сноски/индексы/формулы, словарь
    им не судья. Возвращает None, если слов слишком мало для статистики.
    """
    morph = _get_morph()
    total_checked = total_known = 0
    unknown_by_word: dict[str, dict] = {}
    for p in pages:
        text = p.get("text") or ""
        page_no = p.get("page")
        words = [w.lower() for w in DICT_WORD_RE.findall(_STRESS_RE.sub("", text)) if len(w) >= 3]
        if not words:
            continue
        for w in words:
            total_checked += 1
            if morph.word_is_known(w):
                total_known += 1
            else:
                entry = unknown_by_word.setdefault(w, {"word": w, "count": 0, "pages": []})
                entry["count"] += 1
                if page_no is not None and page_no not in entry["pages"]:
                    entry["pages"].append(page_no)

    if total_checked < DICT_MIN_WORDS:
        return None

    rate = round(100 * total_known / total_checked, 1)
    # редкие впереди — слово, повторённое много раз одинаково, почти
    # наверняка термин или сокращение, а не случайный сбой распознавания;
    # порядок внутри одной частоты — по первой странице, а не по алфавиту
    # (иначе список из 50+ редких слов обрежется на первых буквах алфавита
    # и не дойдёт до слова ближе к концу книги)
    flagged = sorted(unknown_by_word.values(), key=lambda e: (e["count"], e["pages"][0] if e["pages"] else 0))
    return {
        "checked": total_checked,
        "known": total_known,
        "rate": rate,
        "unique_unknown": len(unknown_by_word),
        "flagged_words": flagged[:DICT_SHOW_LIMIT],
        "flagged_total": len(flagged),
    }


def classify_review_tier(record: dict) -> tuple[str, list[str]]:
    """
    Три уровня, каждый — по простому, объяснимому правилу, без скрытых весов:

    срочно          — средняя уверенность распознавания ниже 80%, ИЛИ есть
                       страницы с уверенностью ниже общего порога (weak_pages
                       уже посчитан в ocr.py), ИЛИ разметчик подставил сырой
                       текст вместо структуры (сам засомневался в себе), ИЛИ
                       словарная проверка провалилась катастрофически по
                       всей книге.
    стоит_посмотреть — что угодно из «срочно» не сработало, но нашлись
                       отдельные слабые слова, средняя уверенность 80–92%,
                       текст получен сторонним OCR, или доля словарных слов
                       по книге заметно ниже нормы — не тревога, а список
                       на будущее.
    чисто            — ничего из вышеперечисленного.

    Таблицы и формулы сюда больше не попадают: это заметка о структуре
    страницы («мы её не разбираем»), а не признак ошибки в тексте — раньше
    любая таблица красила всю книгу жёлтым, хотя с самим текстом всё в
    порядке (проверено на реальном корпусе: 7 из 12 жёлтых книг были жёлтыми
    только из-за этого). Они по-прежнему перечислены в review.md, просто не
    поднимают уровень.

    Возвращает (tier, reasons) — reasons те же короткие строки, что раньше
    шли в review.md, используются и для сортировки очереди на проверку.
    """
    pages = record.get("pages") or []
    stats = record.get("stats") or {}

    fallback_pages = [p["page"] for p in pages if p.get("origin") == "raw_fallback"]
    reorder_pages = [p["page"] for p in pages if p.get("origin") == "raw_reorder_fix"]
    weak_words = stats.get("weak_words") or []
    weak_pages = stats.get("weak_pages") or []
    mean_conf = stats.get("mean_conf")
    dict_check = stats.get("dict_check")

    urgent_reasons, minor_reasons = [], []

    if mean_conf is not None and mean_conf < URGENT_CONF_THRESHOLD:
        urgent_reasons.append(f"средняя уверенность распознавания {mean_conf}% — ниже {URGENT_CONF_THRESHOLD:.0f}%")
    if weak_pages:
        urgent_reasons.append(f"страниц с низкой уверенностью: {len(weak_pages)}")
    if fallback_pages:
        urgent_reasons.append(f"сырое извлечение вместо разметки на {len(fallback_pages)} стр.")
    hidden = stats.get("hidden_text") or []
    if hidden:
        # Самый тяжёлый из возможных случаев: человек видит одно, машина
        # читает другое. Это не «стоит посмотреть при случае».
        pages_list = ", ".join(f"стр. {h['page']}" for h in hidden[:5])
        leaked = sum(1 for h in hidden if h.get("in_output"))
        tail = (f"из них попало в наш текст: {leaked} стр." if leaked
                else "в наш текст не попало, но лежит в самом PDF")
        urgent_reasons.append(
            f"невидимый текст поверх обычного на {len(hidden)} стр. ({pages_list}); "
            + tail)
    if stats.get("invisible_layer"):
        minor_reasons.append(
            "весь текстовый слой невидим — страницы это картинки, а текст под ними "
            "распознал кто-то до нас: относиться к нему надо как к распознанному")
    layer = stats.get("layer_check") or {}
    if layer.get("pages") and layer.get("worst_rate") is not None \
            and layer["worst_rate"] < LAYER_MATCH_URGENT:
        urgent_reasons.append(
            f"текстовый слой расходится с напечатанным на стр. {layer['worst_page']}: "
            f"на странице нашлось лишь {layer['worst_rate']*100:.0f}% слов слоя")
    if reorder_pages:
        minor_reasons.append(
            f"порядок слов перепутан разметчиком и исправлен на {len(reorder_pages)} стр. "
            "(слова те же, порядок восстановлен по координатам слов в PDF)")
    if dict_check and dict_check["rate"] < DICT_URGENT_RATE:
        urgent_reasons.append(
            f"словарь узнал только {dict_check['rate']}% слов по всей книге — "
            f"ниже {DICT_URGENT_RATE:.0f}%, похоже на массовый сбой распознавания")

    if mean_conf is not None and URGENT_CONF_THRESHOLD <= mean_conf < REVIEW_CONF_THRESHOLD:
        minor_reasons.append(f"средняя уверенность распознавания {mean_conf}% — ниже {REVIEW_CONF_THRESHOLD:.0f}%")
    if weak_words:
        minor_reasons.append(f"слов с низкой уверенностью: {len(weak_words)}")
    if dict_check and DICT_URGENT_RATE <= dict_check["rate"] < DICT_WATCH_RATE:
        minor_reasons.append(
            f"словарь узнал {dict_check['rate']}% слов по книге — ниже нормы, "
            "список подозрительных слов — в разделе ниже")

    producer = (record.get("pipeline") or {}).get("text_layer_producer")
    if producer:
        minor_reasons.append(
            f"текстовый слой получен сторонним OCR ({producer}) — может нести "
            "остаточные ошибки исходного распознавания (пропущенное слово, "
            "слипшиеся слова), их не поймать эвристикой")

    if urgent_reasons:
        return "срочно", urgent_reasons + minor_reasons
    if minor_reasons:
        return "стоит_посмотреть", minor_reasons
    return "чисто", []


def _plural(n: int, one: str, few: str, many: str) -> str:
    """
    Русское склонение после числа: 1 место, 2 места, 5 мест. Отчёт читает
    человек, и «2 мест» в нём выглядит как недоделка, даже если по сути всё
    верно.
    """
    if n % 100 in (11, 12, 13, 14):
        return many
    last = n % 10
    if last == 1:
        return one
    if last in (2, 3, 4):
        return few
    return many


def build_review_report(record: dict) -> dict:
    """
    Возвращает {"needs_review": bool, "tier": "срочно"|"стоит_посмотреть"|"чисто",
    "reasons": [...], "markdown": "..."}.
    needs_review сохранён для обратной совместимости (tier != "чисто") —
    интерфейс и реестр теперь смотрят в первую очередь на tier, не на него.
    """
    pages = record.get("pages") or []
    stats = record.get("stats") or {}
    title = (record.get("bibliographic") or {}).get("title") or (record.get("source") or {}).get("filename", "")

    table_pages = [p["page"] for p in pages if (p.get("hazards") or {}).get("table_like")]
    formula_pages = [p["page"] for p in pages if (p.get("hazards") or {}).get("formula_like")]
    fallback_pages = [p["page"] for p in pages if p.get("origin") == "raw_fallback"]
    reorder_pages = [p["page"] for p in pages if p.get("origin") == "raw_reorder_fix"]
    weak_words = stats.get("weak_words") or []
    weak_pages = stats.get("weak_pages") or []
    mojibake_fixes = stats.get("mojibake_fixes") or 0

    tier, reasons = classify_review_tier(record)
    needs_review = tier != "чисто"

    lines = [f"# Что проверить перед публикацией — «{title}»", ""]
    if tier == "срочно":
        lines.append("**🔴 Срочно — заслуживает внимания раньше остальных книг.** Причины:")
        lines += [f"- {r}" for r in reasons]
    elif tier == "стоит_посмотреть":
        lines.append("**🟡 Стоит посмотреть при случае** — не горит, но список на будущее:")
        lines += [f"- {r}" for r in reasons]
    else:
        lines.append(
            "🟢 Программа не нашла мест, которые сама считает сомнительными. Это не "
            "гарантия отсутствия ошибок — распознавание никогда не бывает стопроцентным, "
            "— но явных поводов для проверки не найдено.")
    lines.append("")

    if table_pages:
        lines += ["## Таблицы", "",
                   "Структуру (строки, столбцы) программа не восстанавливает — только "
                   "замечает, что таблица есть, чтобы не выдать искажённый порядок текста "
                   "за надёжный. Смотреть по оригиналу: " + ", ".join(f"стр. {p}" for p in table_pages),
                   ""]
    if formula_pages:
        lines += ["## Формулы", "",
                   "После Tesseract формула — каша из случайных символов, ей нельзя "
                   "доверять даже частично. Страницы: " + ", ".join(f"стр. {p}" for p in formula_pages),
                   ""]
    if fallback_pages:
        lines += ["## Сырое извлечение вместо разметки", "",
                   "Разметчик отдал подозрительно мало текста для этой страницы, подставлен "
                   "сырой текст без структуры — могли потеряться заголовки. Страницы: "
                   + ", ".join(f"стр. {p}" for p in fallback_pages), ""]
    hidden = stats.get("hidden_text") or []
    if hidden:
        lines += ["## Невидимый текст на странице — прочитайте, что там написано", "",
                   "На этих страницах поверх обычного текста лежит текст, который на "
                   "странице не виден: в PDF он помечен «не рисовать» или сделан "
                   "полностью прозрачным. Человек, листая книгу, его не увидит, а "
                   "программа — увидит. Про каждую строку ниже отдельно сказано, "
                   "попала ли она в наш текст: разметчик невидимое иногда "
                   "выбрасывает. Но даже не попавшее остаётся в самом PDF и "
                   "достанется любому другому инструменту, который откроет файл — "
                   "в том числе нейросети, которая будет это издание читать. "
                   "Программа ничего не удаляет и не правит: приписка это, остаток "
                   "вёрстки или служебная пометка — видно только по содержанию. "
                   "Прочитайте и решите сами.", ""]
        for h in hidden:
            tail = "…" if h.get("truncated") else ""
            where = "попало в наш текст" if h.get("in_output") else "в наш текст не попало"
            lines.append(f"- стр. {h['page']} ({where}): «{h['text']}{tail}»")
        lines.append("")

    if stats.get("invisible_layer"):
        lines += ["## Текст в этой книге не набран, а распознан до нас", "",
                   "Весь текстовый слой помечен как невидимый — значит страницы это "
                   "картинки, а текст под ними получен чьим-то распознаванием. "
                   "Метаданные файла об этом молчат, признак найден по самому слою. "
                   "Относиться к такому тексту надо как к выводу распознавания: там "
                   "бывают пропущенные и слипшиеся слова, и презумпция «в слое "
                   "написано ровно то, что напечатано» к нему не применима.", ""]

    layer = stats.get("layer_check") or {}
    if layer:
        lines += ["## Сверка текстового слоя с тем, что напечатано", ""]
        if layer.get("reason"):
            lines += [f"Не выполнялась: {layer['reason']}. Это единственная проверка, "
                       "которая читает саму картинку страницы; без неё расхождение между "
                       "слоем и печатью остаётся незамеченным.", ""]
        elif layer.get("pages"):
            lines += [f"Проверено страниц: {layer['checked']} (самые насыщенные текстом). "
                       "Страница отрисовывается в картинку, читается распознаванием и "
                       "сравнивается со слоем по словам. Считается доля слов слоя, "
                       "которые нашлись и на картинке: ищем не огрехи распознавания, а "
                       "то, чего на странице нет, а в слое есть.", ""]
            for r in layer["pages"]:
                mark = " ← смотреть" if r["rate"] < LAYER_MATCH_URGENT else ""
                lines.append(f"- стр. {r['page']}: совпало {r['rate']*100:.0f}% слов "
                              f"из {r['words']}{mark}")
            lines.append("")

    if mojibake_fixes:
        lines += ["## Порча кодировки — исправлено", "",
                   f"В тексте нашлось {mojibake_fixes} "
                   f"{_plural(mojibake_fixes, 'место', 'места', 'мест')} вида "
                   "«Áîãäàí Êîâàëü÷óê» вместо "
                   "«Богдан Ковальчук»: у шрифта внутри PDF испорчена таблица соответствия "
                   "букв, и текстовый слой отдаёт русские буквы как набор латинских. "
                   "Преобразование обратное и однозначное — не догадка, а расшифровка, — "
                   "поэтому исправлено молча. Сверить один раз всё равно стоит.", ""]
    if reorder_pages:
        lines += ["## Порядок слов был перепутан — исправлено", "",
                   "На этих страницах абзац выключен по ширине: пробелы между словами "
                   "растянуты до края строки. Разметчик принимает такие широкие пробелы за "
                   "границы колонок и собирает текст по мнимым колонкам, а не слева направо — "
                   "каждое слово при этом прочитано верно. Набор слов на странице сверен: он совпадает "
                   "полностью, только очерёдность была другой. Порядок восстановлен по "
                   "координатам слов на странице: слова с одинаковой высотой — одна строка, "
                   "строки сверху вниз, то есть так, как текст физически напечатан. "
                   "Стоит один раз сверить с оригиналом. Страницы: "
                   + ", ".join(f"стр. {p}" for p in reorder_pages), ""]
    if weak_words:
        lines += ["## Слова с низкой уверенностью", "",
                   "Отдельные слова, не вся страница целиком — страница может читаться "
                   "хорошо в среднем, а конкретное слово внутри плохо. Каждое уже "
                   "перечитано отдельно на увеличенной картинке без соседних слов; там, "
                   "где перечит дал другой результат увереннее прежнего, вариант показан "
                   "рядом — это не замена текста, а подсказка, что посмотреть в оригинале.",
                   ""]
        by_page: dict = {}
        for w in weak_words:
            by_page.setdefault(w.get("page"), []).append(w)
        for pg in sorted(by_page, key=lambda x: (x is None, x)):
            parts = []
            for w in by_page[pg]:
                s = f"«{w['text']}» ({w['conf']:.0f}%)"
                if w.get("recheck_text"):
                    s += f" — при перечите: «{w['recheck_text']}» ({w['recheck_conf']:.0f}%)"
                if w.get("easyocr_text"):
                    s += f" — по второму движку (EasyOCR): «{w['easyocr_text']}» ({w['easyocr_conf']:.0f}%)"
                if w.get("engines_agree"):
                    s += " — 🔸 два независимых движка сошлись на одном варианте, стоит взглянуть в первую очередь"
                parts.append(s)
            lines.append(f"- стр. {pg}: {', '.join(parts)}")
        lines.append("")

    dict_check = stats.get("dict_check")
    if dict_check and dict_check.get("flagged_words"):
        lines += ["## Слов нет в словаре русского языка", "",
                   f"Словарь узнал {dict_check['rate']}% слов по книге ({dict_check['known']} из "
                   f"{dict_check['checked']}). Это не список ошибок — большинство таких слов "
                   "окажутся именами, сокращениями или профессиональными терминами, которых "
                   "просто нет в словаре. Но здесь же прячутся слипшиеся или обрубленные слова "
                   "(«тогрехожил» вместо «то греха хожил» — реальный случай), их так проще "
                   "найти взглядом, чем перечитывая всю книгу. Сначала самые редкие — то, что "
                   "повторяется много раз одинаково, обычно термин, а не сбой.",
                   ""]
        for w in dict_check["flagged_words"]:
            pages_s = ", ".join(f"стр. {p}" for p in w["pages"][:6])
            if len(w["pages"]) > 6:
                pages_s += f" и ещё {len(w['pages']) - 6}"
            times = "" if w["count"] == 1 else f" — {w['count']} раз(а)"
            lines.append(f"- «{w['word']}»{times}: {pages_s}")
        if dict_check["flagged_total"] > len(dict_check["flagged_words"]):
            lines.append(f"- ...и ещё {dict_check['flagged_total'] - len(dict_check['flagged_words'])} "
                          "слов, не показаны, чтобы не растягивать список")
        lines.append("")

    fixes = stats.get("roman_numeral_fixes") or []
    homoglyphs = stats.get("homoglyph_fixes") or 0
    confirmed = stats.get("confirmed_weak_words") or 0
    conf_fixes = stats.get("confusable_fixes") or []
    if fixes or homoglyphs or confirmed or conf_fixes:
        lines += ["## Что программа проверила и исправила сама", "",
                   "Для прозрачности: эти правки программа сделала сама. Римские цифры и "
                   "слабые слова подтверждены отдельным перечитыванием, остальные — по "
                   "правилам, описанным в каждой строке.", ""]
        if homoglyphs:
            lines.append(f"- гомоглифов (кириллица/латиница) исправлено: {homoglyphs}")
        for f in fixes:
            lines.append(f"- стр. {f['page']}: «{f['before']}» → «{f['after']}» (римская цифра)")
        if conf_fixes:
            lines.append(f"- похожих букв исправлено по словарю ({len(conf_fixes)}): слова не было "
                         "в словаре, а замена одной-двух похожих букв давала ровно одно словарное слово. "
                         "Если среди них есть ошибка — это имя или термин, сверьте со страницей:")
            for f in conf_fixes[:200]:
                lines.append(f"  - стр. {f['page']}: «{f['before']}» → «{f['after']}»")
            if len(conf_fixes) > 200:
                lines.append(f"  - ...и ещё {len(conf_fixes) - 200}")
        if confirmed:
            lines.append(f"- слов было под вопросом, но перечит на увеличенной картинке "
                          f"совпал с уже распознанным и снял вопрос: {confirmed}")
        lines.append("")

    return {"needs_review": needs_review, "tier": tier, "reasons": reasons, "markdown": "\n".join(lines)}


def add_book_extras(path: Path, out_dir: Path, tri: dict, record: dict, pages: list[dict]) -> None:
    """
    Дополнительные выдачи к тексту: книга в HTML и вынутые картинки. Одна
    общая точка для M1 и M2/M3, чтобы форматы не расходились между способами
    обработки. Ошибка здесь не должна отнять у читателя основной текст, но и не
    молчит: она пишется в document.json.
    """
    import htmlout
    import images
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        htmlout.write_book_html(out_dir, (record.get("bibliographic") or {}).get("title") or "", pages)
        record["html"] = True
    except Exception as e:
        record["html"] = False
        record["html_error"] = f"{type(e).__name__}: {e}"
    layer = out_dir / "book_searchable.pdf"
    rec = images.extract_images(path, out_dir, tri, layer if layer.exists() else None)
    record["images"] = {"count": rec["count"], "scan_pages": len(rec["scan_pages_skipped"]),
                        "problems": len(rec["problems"])}
    if rec["items"]:
        try:
            import describe
            rec["describe"] = describe.describe_items(out_dir, rec)
            images.write_record(out_dir, rec)
            record["images"]["described"] = rec["describe"].get("described", 0)
        except Exception as e:
            record["images"]["describe_error"] = f"{type(e).__name__}: {e}"


def extract_text(path: Path, out_dir: Path, tri: dict, verify_layer: bool = True) -> dict:
    """M1. Извлечение текста из PDF с текстовым слоем."""
    import pymupdf4llm

    doc = pymupdf.open(path)
    try:
        toc = doc.get_toc() or []
        page_count = doc.page_count
        raw_pages = [soft_clean(doc[i].get_text("text") or "") for i in range(page_count)]
        # координаты слов из самого PDF — тот же формат, что использует детектор таблиц
        word_boxes = []
        for i in range(page_count):
            words = doc[i].get_text("words")
            word_boxes.append([
                {"text": w[4], "left": w[0], "top": w[1], "width": w[2] - w[0], "height": w[3] - w[1]}
                for w in words
            ])
    finally:
        doc.close()

    # Разметчику запрещено распознавать что-либо самому.
    #
    # Начиная с pymupdf4llm 1.28 to_markdown по умолчанию сам решает, что часть
    # страниц стоит распознать, и зовёт свой Tesseract — с английским языком.
    # На русской книге с нормальным текстовым слоем это давало два вреда сразу:
    # в текст вклеивалась каша, вычитанная с иллюстраций и схем
    # («Texnuveckan paseedka<br>= | =<br>Goa» вместо подписи к рисунку), а в
    # document.json при этом честно стояло "ocr": false, "method": "text_layer".
    # Плюс результат M1 начинал зависеть от того, стоит ли на машине Tesseract.
    # Распознавание — дело M2/M3, там для него есть русский язык и защиты.
    try:
        chunks = pymupdf4llm.to_markdown(str(path), page_chunks=True, use_ocr=False)
    except TypeError:
        # версии до 1.28 ничего сами не распознают, параметра у них нет
        chunks = pymupdf4llm.to_markdown(str(path), page_chunks=True)

    pages, md_parts, fallbacks, reorder_fixes, homoglyph_fixes, mojibake_fixes = [], [], 0, 0, 0, 0
    for i, ch in enumerate(chunks, start=1):
        clean = soft_clean(ch.get("text") or "")
        raw = raw_pages[i - 1] if i <= len(raw_pages) else ""
        origin = "layout"
        if len(clean) < 0.5 * len(raw) and len(raw) >= 40:
            clean, origin = raw, "raw_fallback"
            fallbacks += 1
        elif word_order_differs(clean, raw) and order_by_geometry(
                clean, raw, word_boxes[i - 1] if i <= len(word_boxes) else []):
            clean, origin = text_from_geometry(
                word_boxes[i - 1] if i <= len(word_boxes) else []), "raw_reorder_fix"
            reorder_fixes += 1

        # Текстовый слой не обязательно набран вручную — PDF мог получить его
        # от стороннего OCR ещё до нас (выдаёт метаданные: producer вроде
        # «ABBYY FineReader»). Там те же гомоглифы кириллица/латиница, что и
        # в нашем собственном распознавании («Нир://» вместо «http://» в
        # ссылках) — раньше эта защита срабатывала только после M2/M3, здесь
        # тот же случай, та же уже проверенная функция.
        clean, hg = fix_homoglyphs(clean)
        homoglyph_fixes += hg

        # Порча кодировки от битой таблицы шрифта в самом PDF — только в M1:
        # распознавание (M2/M3) отдаёт текст сразу в UTF-8 и такой порчи
        # физически не даёт, там эта проверка была бы кодом про невозможное.
        clean, mj = fix_mojibake(clean)
        mojibake_fixes += mj

        boxes = word_boxes[i - 1] if i <= len(word_boxes) else []
        table = detect_table(boxes, line_tol=3, min_gap_abs=6)
        pages.append({
            "page": i, "text": clean, "chars": len(clean), "origin": origin,
            "hazards": {"table_like": table["table_like"], "formula_like": detect_formula(clean)},
        })
        if clean:
            md_parts.append(clean)

    # Приписка в невидимом слое: страница выглядит нормально, а машина читает
    # и цитирует то, чего на ней нет. Проверка дешёвая (весь корпус — секунда)
    # и не требует ничего, кроме самого PDF.
    doc = pymupdf.open(path)
    try:
        hidden = find_hidden_text(doc)
        invisible_layer = text_layer_is_invisible(doc)

        # Попал ли спрятанный текст в наш результат — вопрос отдельный, и
        # отвечать на него надо фактом, а не «наверное, попал». Разметчик
        # pymupdf4llm невидимый текст иногда выбрасывает, а сырое извлечение
        # (пути raw_fallback и raw_reorder_fix) берёт всё подряд. Проверено:
        # на подложенной странице разметчик приписку отбросил, get_text —
        # оставил. Так что смотрим в тот текст, который реально записан.
        by_page = {p["page"]: (p.get("text") or "") for p in pages}
        for h in hidden:
            probe = " ".join((h.get("text") or "").split()[:6]).lower()
            page_text = " ".join(by_page.get(h["page"], "").split()).lower()
            h["in_output"] = bool(probe) and probe in page_text

        # Сверка слоя с напечатанным требует Tesseract и нескольких секунд,
        # поэтому её можно выключить; выключенная — так и записывается, без
        # вида, будто проверена.
        layer_check = None
        if verify_layer:
            try:
                import ocr as _ocr
                layer_check = _ocr.verify_text_layer(doc, pages)
            except Exception as e:
                layer_check = {"checked": 0, "pages": [],
                                "reason": f"проверка не отработала ({type(e).__name__})"}
    finally:
        doc.close()

    md = "\n\n".join(md_parts)
    txt = soft_clean(strip_markup(md))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    record = {
        "schema_version": SCHEMA_VERSION,
        "doc_id": tri["sha256"][:16],
        "source": {
            "filename": tri["filename"],
            "sha256": tri["sha256"],
            "size_bytes": path.stat().st_size,
            "source_url": None,
            "ingested_at": now,
        },
        "rights": {"holder": RIGHTS_HOLDER, "license": None, "access": "machine-readable"},
        "bibliographic": {
            "title": tri.get("title"),
            "title_source": tri.get("title_source"),
            "author": tri.get("author"),
            "publisher": None,
            "year": None,
            "isbn": find_isbn(txt),
            "language": "ru",
        },
        "pipeline": {"stage": "extract_text", "method": "text_layer", "ocr": False, "processed_at": now,
                     "text_layer_producer": tri.get("text_layer_producer")},
        "structure": {"toc": [{"level": l, "title": t, "page": p} for l, t, p in toc], "has_toc": bool(toc)},
        "stats": {
            "pages": page_count,
            "chars": sum(p["chars"] for p in pages),
            "words": len(txt.split()),
            "empty_pages": sum(1 for p in pages if p["chars"] == 0),
            "raw_fallback_pages": fallbacks,
            "reorder_fixed_pages": reorder_fixes,
            "homoglyph_fixes": homoglyph_fixes,
            "mojibake_fixes": mojibake_fixes,
            "hidden_text": hidden,
            "invisible_layer": invisible_layer,
            "layer_check": layer_check,
            "table_pages": [p["page"] for p in pages if p["hazards"]["table_like"]],
            "formula_pages": [p["page"] for p in pages if p["hazards"]["formula_like"]],
            "dict_check": dictionary_check(pages),
        },
        "pages": pages,
        "entities": [],
        "links": [],
    }

    add_book_extras(path, out_dir, tri, record, pages)
    review = build_review_report(record)
    record["review"] = {"needs_review": review["needs_review"], "tier": review["tier"], "reasons": review["reasons"]}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "document.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "book.md").write_text(md, encoding="utf-8")
    (out_dir / "book.txt").write_text(txt, encoding="utf-8")
    (out_dir / "review.md").write_text(review["markdown"], encoding="utf-8")
    return record
