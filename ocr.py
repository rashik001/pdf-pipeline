"""
Модули M2 и M3 — распознавание сканов.

M2: обычный скан, один проход Tesseract.
M3: тяжёлый скан. Сначала калибровка — на нескольких страницах прогоняются
    разные варианты предобработки, выбирается лучший по уверенности Tesseract.
    Затем этим вариантом обрабатывается вся книга, а отдельные провалившиеся
    страницы переспрашиваются остальными способами.

Обложки, форзацы и иллюстрации не распознаются вовсе — их отсеивает триаж.
"""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy.ndimage import uniform_filter

import core

BASE = Path(__file__).parent
SEARCHABLE_FONT = BASE / "static" / "fonts" / "DejaVuSans.ttf"

OCR_DPI = 300           # ниже 300 Tesseract заметно теряет качество
LANG = "rus+eng"
PSM = "3"               # автоматическая сегментация: ловит и заголовки, и колонки
CALIBRATION_PAGES = 3   # сколько страниц смотрим при подборе обработки
RETRY_CONF = 70         # ниже этой уверенности страницу переспрашиваем
MIN_WORDS = 3           # меньше слов — считаем страницу неудачной

PRESETS = ["plain", "otsu", "sauvola", "deskew_sauvola", "upscale_sauvola"]

# Распознавание идёт в несколько потоков. Основное время страницы — это ожидание
# внешнего процесса tesseract, на нём GIL отпущен, поэтому потоков достаточно,
# отдельные процессы не нужны. Результат от числа потоков не зависит: страницы
# независимы друг от друга, порядок сохраняется.
#
# Ограничение сверху — не только ядра, но и память: страница большого формата
# при локальной бинаризации занимает больше гигабайта. Поэтому число потоков
# считается от размера конкретной страницы, а не берётся постоянным.
MAX_WORKERS = 8
PIXEL_BUDGET = 48_000_000   # сколько пикселей страниц держим в работе одновременно


def workers_for(pixels: int) -> int:
    """Сколько страниц такого размера можно распознавать одновременно."""
    cpu = os.cpu_count() or 2
    by_memory = int(PIXEL_BUDGET // max(pixels, 1))
    return max(1, min(cpu, MAX_WORKERS, by_memory))


def _map(pool, fn, items: list):
    """Выполнить fn для каждого элемента — в пуле, если он есть, иначе подряд."""
    if pool is None:
        return [fn(x) for x in items]
    return list(pool.map(fn, items))

PRESET_LABELS = {
    "plain": "без обработки",
    "otsu": "глобальная бинаризация",
    "sauvola": "локальная бинаризация",
    "deskew_sauvola": "выравнивание и локальная бинаризация",
    "upscale_sauvola": "увеличение и локальная бинаризация",
}


def tesseract_available() -> tuple[bool, str]:
    exe = shutil.which("tesseract")
    if not exe:
        return False, "Tesseract не найден"
    try:
        out = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=30)
        langs = {l.strip() for l in out.stdout.splitlines()[1:] if l.strip()}
        if "rus" not in langs:
            return False, "Tesseract есть, но нет русского языка (нужен пакет rus)"
        return True, "ок"
    except Exception as e:
        return False, f"Tesseract не отвечает: {e}"


# ---------- предобработка -------------------------------------------------

def render_gray(page, dpi: int = OCR_DPI) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def otsu_threshold(img: np.ndarray) -> np.ndarray:
    hist = np.bincount(img.ravel(), minlength=256).astype(float)
    total = hist.sum()
    w = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256))
    valid = (w > 0) & (total - w > 0)
    between = np.zeros(256)
    between[valid] = ((mu[-1] * w[valid] / total - mu[valid]) ** 2) / (w[valid] * (total - w[valid]))
    t = int(np.argmax(between))
    return np.where(img > t, 255, 0).astype(np.uint8)


def sauvola(img: np.ndarray, window: int = 41, k: float = 0.2) -> np.ndarray:
    """
    Локальный порог: спасает страницы с неровным фоном и просветом с оборота.

    Считается по месту (out=), а не выражениями: на больших страницах каждое
    промежуточное выражение — это ещё одна копия всей страницы во float32.
    На скане 54 Мпикс прежний вариант поднимал расход памяти до ~1.9 ГБ,
    и из-за этого распознавание нельзя было вести в несколько потоков.
    Порядок арифметики сохранён — результат тот же байт в байт.
    """
    f = img.astype(np.float32)
    mean = uniform_filter(f, window)

    var = f * f                                   # E[x^2] считаем на месте
    uniform_filter(var, window, output=var)
    sq_mean = mean * mean
    var -= sq_mean
    del sq_mean

    np.clip(var, 0, None, out=var)
    np.sqrt(var, out=var)                         # теперь в var лежит std
    var /= 128.0
    var -= 1.0
    var *= k
    var += 1.0
    var *= mean                                   # теперь в var лежит порог
    return np.where(f > var, 255, 0).astype(np.uint8)


def estimate_skew(img: np.ndarray) -> float:
    """Угол перекоса. Ищем по уменьшенной копии, иначе слишком долго."""
    small = np.array(Image.fromarray(img).resize((700, int(700 * img.shape[0] / img.shape[1]))))
    binary = (otsu_threshold(small) < 128).astype(np.float32)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-2.5, 2.6, 0.5):
        rot = np.array(Image.fromarray((binary * 255).astype(np.uint8)).rotate(
            angle, resample=Image.NEAREST, fillcolor=0))
        profile = (rot > 128).sum(axis=1).astype(np.float32)
        score = float(np.var(profile))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def preprocess(img: np.ndarray, preset: str) -> np.ndarray:
    if preset == "plain":
        return img
    if preset == "otsu":
        return otsu_threshold(img)
    if preset == "sauvola":
        return sauvola(img)
    if preset == "deskew_sauvola":
        angle = estimate_skew(img)
        if abs(angle) > 0.2:
            img = np.array(Image.fromarray(img).rotate(angle, resample=Image.BICUBIC, fillcolor=255))
        return sauvola(img)
    if preset == "upscale_sauvola":
        h, w = img.shape
        big = np.array(Image.fromarray(img).resize((int(w * 1.5), int(h * 1.5)), Image.LANCZOS))
        return sauvola(big, window=61)
    return img


# ---------- распознавание -------------------------------------------------

def run_tesseract(img: np.ndarray, lang: str = LANG, psm: str = PSM, want_boxes: bool = False) -> dict:
    """Возвращает текст, среднюю уверенность и число слов.
    want_boxes=True — дополнительно координаты каждого слова (для точечного перечита)."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "page.png"
        Image.fromarray(img).save(src)
        base = Path(tmp) / "out"
        # конфиги передаём параметрами, а не именами файлов конфигурации:
        # так не зависим от того, где у Tesseract лежит папка configs
        cmd = ["tesseract", str(src), str(base), "-l", lang, "--psm", psm, "--oem", "1",
               "-c", "tessedit_create_txt=1", "-c", "tessedit_create_tsv=1"]
        try:
            subprocess.run(cmd, capture_output=True, timeout=600)
        except (subprocess.TimeoutExpired, OSError):
            # одна зависшая или упавшая страница не должна ронять книгу целиком:
            # возвращаем пустой результат, страница попадёт в список слабых
            # и человек увидит, что смотреть. Молча подставлять сюда нечего.
            return {"text": "", "conf": 0.0, "words": 0, "score": 0.0,
                    "boxes": [] if want_boxes else None}

        text = ""
        txt_file = base.with_suffix(".txt")
        if txt_file.exists():
            text = txt_file.read_text(encoding="utf-8", errors="replace")

        confs, boxes = [], []
        tsv_file = base.with_suffix(".tsv")
        if tsv_file.exists():
            for line in tsv_file.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) >= 12 and parts[11].strip():
                    try:
                        c = float(parts[10])
                    except ValueError:
                        continue
                    if c >= 0:
                        confs.append(c)
                        if want_boxes:
                            left, top, w, h = map(int, parts[6:10])
                            boxes.append({"text": parts[11], "conf": c,
                                          "left": left, "top": top, "width": w, "height": h})

    words = len(confs)
    return {
        "text": core.soft_clean(text),
        "conf": round(float(np.mean(confs)), 1) if confs else 0.0,
        "words": words,
        # оценка: важна и уверенность, и объём уверенно прочитанного
        "score": round(sum(c for c in confs if c >= 60) / 100.0, 2),
        "boxes": boxes if want_boxes else None,
    }


# --- точечная перепроверка рискованных мест ------------------------------
#
# Кириллица и латиница делят половину алфавита: Х/X, Е/E, Р/P и так далее
# выглядят одинаково, но это разные символы. Пока движку разрешены оба
# алфавита сразу, он может прочитать «XIX» как «ХХ» — и сделает это уверенно,
# оценка распознавания тут не спасает, ошибка не техническая, а смысловая.
# Лечится не вторым движком, а тем же самым Tesseract с явно суженным
# алфавитом: если во фрагменте заведомо ожидается только латиница
# (римские цифры всегда латинские), для него запрещают кириллицу вообще —
# тогда выбирать не из чего, и движок читает верно.
#
# Ищем не всё подряд, а конкретный, хорошо известный по опыту паттерн:
# короткое слово из букв X, I, V, L, C, D, M (или их кириллических
# двойников Х, У) рядом со словом-триггером вроде «века» или «том».
ROMAN_CHARS = set("XIVLCDMХУ")
ROMAN_SHAPE = re.compile(r"^[XIVLCDMХУ]{1,7}$")
ROMAN_VALID = re.compile(r"^[IVXLCDM]+$")
TRIGGER_WORDS = {"века", "век", "веке", "столетия", "столетие", "столетии",
                  "том", "тома", "томе", "томов", "часть", "издание", "раздел"}

# В каталожных подписях век почти всегда сокращают: «Чайник. XVIII в.», а не
# «XVIII века». По полным формам такое место не ловилось вовсе. Но «в» — ещё и
# самый частый предлог русского языка, и пускать по нему на перечит всё подряд
# нельзя. Поэтому сокращения работают только вместе с признаком формы: токен
# должен и сам состоять из букв римской цифры. Одной низкой уверенности рядом
# с «в» для перечита не хватит.
TRIGGER_ABBREV = {"в", "вв", "стол"}


LOW_CONF_THRESHOLD = 60  # ниже этого — сам Tesseract не уверен, стоит перепроверить
SHORT_TOKEN = re.compile(r"^[A-ZА-ЯЁ]{1,7}$", re.IGNORECASE)
_STRIP = ".,;:()»«|!'\""


def find_roman_risks(boxes: list[dict]) -> list[dict]:
    """
    Слова, которые могут оказаться римской цифрой, прочитанной неверно.
    Триггер ищем не только у соседнего слова, но и через тире —
    «XVII — вторая половина XX века» вполне обычная конструкция в каталогах,
    а триггер «века» там в пяти словах от цифры, не в одном.

    Два независимых признака риска, достаточно любого:
      - форма похожа на римскую цифру (буквы X, I, V, L, C, D, M);
      - короткое слово, которое сам Tesseract прочитал неуверенно. Иногда
        словарь русского языка «подтягивает» цифру к похожему настоящему
        слову — по форме не отличить, а уверенность распознавания при этом
        заметно ниже обычной.
    """
    risks = []
    for i, b in enumerate(boxes):
        token = b["text"].strip(_STRIP)
        if not token:
            continue

        # Уже правильная римская цифра латиницей, прочитанная уверенно, — чинить
        # нечего. Перечит на вырезке тут только вредит: засечка у «I» на
        # увеличенной картинке читается как «L», и «в IV тысячелетии» в реальной
        # книге превращалось в «LV». Перечит нужен для кириллических «ХХ» и для
        # неуверенных коротких слов — они остаются.
        if token.isascii() and ROMAN_VALID.match(token) and b["conf"] >= LOW_CONF_THRESHOLD:
            continue
        shape_risk = bool(ROMAN_SHAPE.match(token))
        conf_risk = bool(SHORT_TOKEN.match(token)) and b["conf"] < LOW_CONF_THRESHOLD
        if not (shape_risk or conf_risk):
            continue

        window = [boxes[j]["text"].strip(_STRIP).lower() for j in range(i + 1, min(i + 7, len(boxes)))]
        if i > 0:
            window.append(boxes[i - 1]["text"].strip(_STRIP).lower())

        triggered = any(w in TRIGGER_WORDS for w in window)
        if not triggered and shape_risk:
            triggered = any(w in TRIGGER_ABBREV for w in window)
        if triggered:
            risks.append({"index": i, "token": token, "box": b})
    return risks


def _crop_region(page, box: dict, px_scale: float, pad: int = 6, dpi: int = 900) -> np.ndarray | None:
    """Вырезает и сильно увеличивает картинку под одним распознанным словом,
    в координатах исходной (непреобразованной) страницы."""
    x = box["left"] / px_scale
    y = box["top"] / px_scale
    w = box["width"] / px_scale
    h = box["height"] / px_scale
    scale = 72.0 / OCR_DPI
    rect = pymupdf.Rect((x - pad) * scale, (y - pad) * scale,
                         (x + w + pad) * scale, (y + h + pad) * scale)
    try:
        pix = page.get_pixmap(dpi=dpi, clip=rect, colorspace=pymupdf.csGRAY)
    except Exception:
        return None
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def recheck_roman(page, box: dict, px_scale: float) -> str | None:
    """Пересчитывает один фрагмент отдельно, с латиницей вместо общего алфавита."""
    arr = _crop_region(page, box, px_scale)
    if arr is None:
        return None
    r = run_tesseract(arr, lang="eng", psm="7")
    candidate = r["text"].strip()
    return candidate if ROMAN_VALID.match(candidate) else None


# Слабое слово перечитывается на чистой увеличенной картинке без соседей,
# которые на полной странице могли сбить сегментацию (табличная линейка
# рядом, край иллюстрации). В отличие от римских цифр, алфавит тут сузить
# нельзя — заранее неизвестно, что это за слово, поэтому результат не
# подставляется в текст молча. Он либо подтверждает уже прочитанное (тогда
# тревогу можно снять — то же слово, но теперь увереннее), либо не совпадает
# с исходным (тогда книге не о чем врать: оставляем как было, а несовпадающий
# вариант — доп. подсказка человеку в review.md, не замена текста).
RECHECK_CONFIRM_CONF = 70   # перечит увереннее этого и совпал — считаем подтверждённым
RECHECK_HINT_CONF = 50      # разошёлся, но перечит увереннее этого — стоит показать как подсказку;
                             # ниже — сам перечит тоже гадание, показывать нечего


# --- второй независимый движок для слов, которые Tesseract не смог перечитать сам ---
#
# EasyOCR — необязательная зависимость: тянет PyTorch (~600 МБ на диск,
# ~1 ГБ памяти при инициализации), поэтому не в requirements.txt и не
# ставится сама по себе. Кто не поставил и не включил — работает как раньше,
# ни лишнего веса, ни лишнего времени. Кто поставил — получает второй,
# независимо устроенный движок как ещё один голос для слов, которые
# перечит тем же Tesseract на чистой картинке не спас (см. recheck_weak_word).
# Иногда совпадает с Tesseract (сильное подтверждение — два разных механизма
# согласились), иногда даёт лучший результат, иногда худший — не замена,
# второй голос, решение по-прежнему за человеком.
#
# Включается переменной окружения — не полагаемся только на «pip install
# нашёлся»: сам прогон на этом движке заметно медленнее (секунды на слово,
# не доли секунды у Tesseract). Человек мог поставить easyocr для чего-то
# другого — не должен молча получить резко замедлившееся распознавание
# книг, если сам этого не просил.
EASYOCR_ENABLED = os.environ.get("PDF_PIPELINE_EASYOCR") == "1"
_easyocr_reader = None
_easyocr_unavailable = False


def _get_easyocr_reader():
    global _easyocr_reader, _easyocr_unavailable
    if not EASYOCR_ENABLED or _easyocr_unavailable:
        return None
    if _easyocr_reader is None:
        try:
            import easyocr
            _easyocr_reader = easyocr.Reader(["ru", "en"], gpu=False, verbose=False)
        except Exception:
            _easyocr_unavailable = True
            return None
    return _easyocr_reader


def recheck_weak_word_easyocr(arr: np.ndarray) -> dict | None:
    """
    Второе мнение через EasyOCR по той же вырезанной картинке, что уже
    прошла через recheck_weak_word. Возвращает {"text", "conf"} (0..100,
    приведено к той же шкале, что у Tesseract) или None, если EasyOCR
    выключен/не поставлен/ничего не увидел.
    """
    reader = _get_easyocr_reader()
    if reader is None:
        return None
    try:
        result = reader.readtext(arr, detail=1)
    except Exception:
        return None
    if not result:
        return None
    # склеиваем все найденные фрагменты через пробел — EasyOCR иногда режет
    # одно слово на несколько кусков там, где Tesseract видел его целиком
    text = " ".join(t for (_, t, _) in result if t.strip())
    if not text:
        return None
    conf = sum(c for (_, _, c) in result) / len(result) * 100.0
    return {"text": text, "conf": round(conf, 1)}


def fix_roman_numerals(doc, page, page_text: str, boxes: list[dict] | None,
                        px_scale: float) -> tuple[str, list[dict]]:
    """Перепроверяет рискованные места на странице, правит уверенные случаи."""
    if not boxes:
        return page_text, []
    fixes = []
    for risk in find_roman_risks(boxes):
        token = risk["token"]
        fixed = recheck_roman(page, risk["box"], px_scale)
        if fixed and fixed != token:
            pattern = re.compile(r"\b" + re.escape(token) + r"\b")
            new_text, n = pattern.subn(fixed, page_text, count=1)
            if n:
                page_text = new_text
                fixes.append({"before": token, "after": fixed})
    return page_text, fixes


WEAK_WORD_CONF = 45     # ниже этого — слово подозрительно, даже если страница в целом хорошая
WEAK_WORD_MIN_LEN = 4   # короткий мусор (предлоги, обрывки) в список не тащим


def find_weak_words(boxes: list[dict] | None) -> list[dict]:
    """
    Отдельные слова с низкой уверенностью — не то же самое, что слабая
    страница. Страница может в среднем читаться на 90+%, а одно слово внутри
    неё — на 20%, потому что строка оказалась мельче, смазанной или попала
    на сгиб. Среднее по странице это прячет, отдельный список — нет.
    """
    if not boxes:
        return []
    return [{"text": b["text"], "conf": b["conf"],
              "left": b["left"], "top": b["top"], "width": b["width"], "height": b["height"]}
            for b in boxes
            if b["conf"] < WEAK_WORD_CONF and len(b["text"].strip(_STRIP)) >= WEAK_WORD_MIN_LEN]


# ── Сверка текстового слоя с тем, что напечатано на странице ─────────────────
#
# Невидимый текст, лежащий поверх видимого, `core.find_hidden_text` не поймает:
# под буквами там нарисованы настоящие буквы, перепад яркости есть. И битую
# таблицу шрифта тоже не поймает — там текст честно нарисован, просто отдаётся
# не теми буквами. Единственный способ убедиться, что слой говорит то же, что
# напечатано, — прочитать напечатанное отдельно и сравнить.
#
# Проверка выборочная: распознать всю книгу ради проверки книги, которую не
# надо распознавать, — потратить часы на то, от чего мы этой веткой уходим.
LAYER_CHECK_PAGES = 3       # сколько страниц сверяем
LAYER_CHECK_MIN_WORDS = 40  # на странице короче сравнивать нечего
LAYER_CHECK_DPI = 200       # ниже 300 для сверки хватает: сличаем слова, не читаем книгу
LAYER_MATCH_WATCH = 0.55    # порог откалиброван по корпусу, см. docs/CHECKLIST.md
# Ниже этого совпадения стоит заподозрить не документ, а перевёрнутую
# страницу и перечитать её в других поворотах.
LAYER_RETRY_BELOW = 0.80

_LAYER_WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def _layer_words(text: str) -> collections.Counter:
    return collections.Counter(w.lower() for w in _LAYER_WORD_RE.findall(text) if len(w) >= 3)


def _match_rate(layer: collections.Counter, seen: collections.Counter) -> float:
    """
    Доля слов слоя, нашедшихся на картинке, с учётом кратности: слово,
    которое в слое встречается трижды, а на странице однажды, засчитывается
    один раз. Иначе размноженная в слое приписка пряталась бы за одним
    настоящим вхождением.
    """
    total = sum(layer.values())
    return sum((layer & seen).values()) / total if total else 0.0


def verify_text_layer(doc, pages: list[dict], sample: int = LAYER_CHECK_PAGES) -> dict | None:
    """
    Сверяет текстовый слой PDF с тем, что видно на странице: несколько самых
    насыщенных текстом страниц отрисовывается в картинку, читается Tesseract
    и сравнивается со слоем по словам.

    Считается доля слов слоя, которые нашлись и в прочитанном с картинки.
    Направление важно: нас интересует не «всё ли прочиталось», а «есть ли в
    слое то, чего на странице нет» — приписки, подменённый текст, буквы от
    битой таблицы шрифта. Обратное направление (Tesseract не разобрал слово)
    нас здесь не касается, это его проблема, а не документа.

    Возвращает None, если проверка не выполнялась, — и говорит почему,
    а не молчит с видом, будто всё проверено.
    """
    ok, why = tesseract_available()
    if not ok:
        return {"checked": 0, "reason": why, "pages": []}

    candidates = sorted(
        (p for p in pages
         if sum(_layer_words(p.get("text") or "").values()) >= LAYER_CHECK_MIN_WORDS),
        key=lambda p: -len(p.get("text") or ""))[:sample]
    if not candidates:
        return None

    results = []
    for p in candidates:
        pno = p["page"]
        try:
            img = render_gray(doc[pno - 1], dpi=LAYER_CHECK_DPI)
        except Exception:
            continue
        layer = _layer_words(p.get("text") or "")
        if not layer:
            continue
        seen = _layer_words(run_tesseract(img)["text"])
        rate = _match_rate(layer, seen)
        # Альбомная таблица на книжной странице лежит боком: человек
        # поворачивает голову, Tesseract с автосегментацией — нет, и выдаёт
        # набор букв. Поймано на стр. 106 «Основ компьютерной разведки»:
        # совпадение 0.005 при совершенно верном текстовом слое. Пробуем
        # другие повороты, только если первый прочитался плохо — на обычной
        # странице лишнего распознавания не будет. Взять лучший из поворотов
        # безопасно: подменённый текст не совпадёт ни в одном из них.
        if rate < LAYER_RETRY_BELOW:
            for k in (2, 1, 3):
                alt = _layer_words(run_tesseract(np.ascontiguousarray(np.rot90(img, k)))["text"])
                alt_rate = _match_rate(layer, alt)
                if alt_rate > rate:
                    rate, seen = alt_rate, alt
                if rate >= LAYER_RETRY_BELOW:
                    break
        missing = [w for w, n in (layer - seen).items()][:20]
        results.append({"page": pno, "rate": round(rate, 3),
                         "words": sum(layer.values()), "missing": missing})

    if not results:
        return None
    worst = min(results, key=lambda r: r["rate"])
    return {
        "checked": len(results),
        "reason": None,
        "pages": results,
        "worst_page": worst["page"],
        "worst_rate": worst["rate"],
        "mean_rate": round(sum(r["rate"] for r in results) / len(results), 3),
    }


def calibrate(doc, content_pages: list[int], pool=None, progress=None) -> dict:
    """
    Подбор обработки: гоняем все варианты на нескольких страницах.
    Варианты независимы, поэтому считаются параллельно — на выбор это не влияет,
    но подбор перестаёт быть самой долгой частью прохода.
    """
    sample = [content_pages[i] for i in core.pick_pages(len(content_pages), CALIBRATION_PAGES)]
    totals = {p: {"score": 0.0, "conf": []} for p in PRESETS}
    steps_total = len(sample) * len(PRESETS)
    done = 0

    for page_no in sample:
        img = render_gray(doc[page_no])
        results = _map(pool, lambda preset: run_tesseract(preprocess(img, preset)), PRESETS)
        done += len(PRESETS)
        if progress:
            progress(f"подбираю обработку, вариант {done} из {steps_total}", 0, len(content_pages))
        for preset, r in zip(PRESETS, results):
            totals[preset]["score"] += r["score"]
            totals[preset]["conf"].append(r["conf"])

    table = [{
        "preset": p,
        "label": PRESET_LABELS[p],
        "score": round(v["score"], 2),
        "conf": round(float(np.mean(v["conf"])), 1) if v["conf"] else 0.0,
    } for p, v in totals.items()]
    table.sort(key=lambda x: x["score"], reverse=True)
    return {"pages_used": [p + 1 for p in sample], "results": table, "chosen": table[0]["preset"]}


# --- невидимый текстовый слой поверх распознанного скана -------------------
#
# Доступность для незрячих — не побочный эффект, а отдельная цель проекта
# (см. CLAUDE.md, раздел 1): скан без текстового слоя программа экранного
# доступа просто не читает, там для неё пустая картинка. TXT этого не
# чинит — незрячий читатель открывает не TXT, а сам PDF в своей программе.
# Поэтому распознанный текст кладётся обратно в PDF невидимым слоем:
# видно то же, что видел бы зрячий (картинка страницы), а программы чтения
# и поиск по файлу получают уже исправленный текст — с гомоглифами,
# римскими цифрами и переносами, как в book.txt, а не сырой вывод Tesseract.
#
# Кегль слоя подбирается: неудачная попытка (когда текст не помещается)
# ничего на страницу не пишет — это проверено отдельно на реальном файле —
# поэтому цикл по убыванию кегля безопасен и не задваивает текст.
TEXT_LAYER_SIZES = (8, 6, 5, 4, 3, 2)

# видимая копия страницы в итоговом PDF — не для повторного распознавания,
# лишние мегабайты тут ни к чему. Ограничиваем не фиксированным dpi, а итоговым
# числом пикселей: у некоторых сканов физическая страница огромная (разворот
# большого формата) при низком исходном разрешении — фиксированные 200 dpi на
# такой странице заставляли PyMuPDF апскейлить мутный скан до 24 Мпикс и
# раздули файл анкеты с 2 до 112 МБ без единого пикселя дополнительной резкости.
# Кладём как JPEG, а не как PNG: это фотография страницы, не чёрно-белая
# бинаризация для OCR, JPEG для неё уместнее и заметно компактнее.
PAGE_IMAGE_DPI = 200            # верхний предел для страниц обычного формата
PAGE_IMAGE_MAX_PIXELS = 2600    # больше — не увеличивает разборчивость, только вес
PAGE_IMAGE_JPEG_QUALITY = 82


def _insert_invisible_text(page, text: str) -> bool:
    """
    Запасной способ: кладёт текст невидимым слоем одним блоком на всю страницу.
    Используется только там, где нет координат слов (страницы после выравнивания
    перекоса — см. _place_word_layer). Хуже основного способа тем, что выделение
    мышью в PDF-читалке идёт по границам этого блока, а не по настоящим словам,
    но текст присутствует и читается программами экранного доступа полностью.
    """
    if not text.strip():
        return True
    for fs in TEXT_LAYER_SIZES:
        deficit = page.insert_textbox(page.rect, text, fontsize=fs, render_mode=3,
                                       fontfile=str(SEARCHABLE_FONT), fontname="F0")
        if deficit >= 0:
            return True
    return False  # даже на минимальном кегле не влезло — не встречалось на реальных книгах


def _homoglyph_fix_boxes(boxes: list[dict]) -> list[dict]:
    """
    Копия слов с гомоглиф-правками в тексте каждого — параллельно тому же
    core.fix_homoglyphs, что чинит book.txt, но применённая к списку слов, а
    не к склеенному тексту, чтобы не потерять соответствие слово-координата.
    Гомоглиф-правка всегда меняет буквы внутри токена, не режет и не клеит
    токены (проверено на реальных страницах — число слов до и после совпадает),
    поэтому склейка через пробел и разбор обратно безопасны.
    """
    words = [b for b in boxes if b["text"].strip()]
    if not words:
        return []
    joined, _ = core.fix_homoglyphs(" ".join(b["text"] for b in words))
    fixed = joined.split(" ")
    if len(fixed) != len(words):
        return words  # не должно случаться — подстраховка, оставляем как было
    return [dict(b, text=t) for b, t in zip(words, fixed)]


_word_font = None   # объект шрифта для расчёта ширины — грузится один раз, лениво


def _get_word_font() -> "pymupdf.Font":
    global _word_font
    if _word_font is None:
        _word_font = pymupdf.Font(fontfile=str(SEARCHABLE_FONT))
    return _word_font


def _place_word_layer(page, boxes: list[dict], px_scale: float) -> None:
    """
    Кладёт каждое распознанное слово невидимо на его собственное место —
    так делает любой нормальный «сэндвич-PDF» (OCRmyPDF, ABBYY, встроенный
    Live Text в macOS). Не один блок текста на всю ширину страницы: при
    блоке выделение мышью в PDF-читалке идёт по его произвольным границам,
    а не по настоящим словам и колонкам — со стороны выглядит как «лесенка»,
    не совпадающая с тем, что видно на картинке. Слово на своём месте —
    выделение и озвучивание идут так же, как в честном текстовом PDF.

    Кегль подбирается по ширине, которую для этого слова нашёл Tesseract,
    а не по высоте буквы. DejaVu Sans у́же многих шрифтов, которыми набраны
    настоящие книги: при подборе по высоте буквы получались нужного роста,
    но короче видимого слова — рамка выделения не дотягивалась до конца
    слова на картинке. Ширина строки в PDF растёт с кеглем линейно, поэтому
    нужный кегль считается напрямую: ширина слова при кегле 1 известна из
    метрик шрифта, дальше это просто пропорция.
    """
    scale = 72.0 / OCR_DPI / px_scale
    font = _get_word_font()
    for b in boxes:
        text = b["text"].strip()
        if not text:
            continue
        x = b["left"] * scale
        w = b["width"] * scale
        h = b["height"] * scale
        baseline_y = (b["top"] + b["height"] * 0.83) * scale

        unit_w = font.text_length(text, fontsize=1.0)
        fs_by_height = max(h * 0.9, 1.0)
        fs = (w / unit_w) if unit_w > 0.01 else fs_by_height
        # подстраховка: короткие токены (пунктуация, цифра) иногда дают
        # неправдоподобно узкую unit_w и раздувают кегль — не даём ширине
        # увести размер больше чем в три раза от оценки по высоте
        fs = max(1.0, min(fs, fs_by_height * 3))

        try:
            page.insert_text((x, baseline_y), text, fontsize=fs,
                              render_mode=3, fontfile=str(SEARCHABLE_FONT), fontname="F0")
        except Exception:
            continue  # одно слово не должно портить всю страницу


def build_searchable_pdf(path: Path, out_path: Path, pages_text: dict[int, str],
                         pages_layout: dict[int, tuple[list[dict], float]] | None = None) -> list[int]:
    """
    Копия исходного PDF с невидимым текстовым слоем поверх распознанных страниц.

    Страница с текстом кладётся картинкой (родным рендером PyMuPDF, не нашей
    бинаризацией для OCR) и уже поверх — невидимый слой. Не копией исходного
    содержимого: у TEXT_BROKEN страница уже могла нести свой, битый текстовый
    слой, и простое копирование положило бы его рядом с нашим — два конфликтующих
    текста на одной странице, программа чтения путалась бы, что читать.
    Страницы без текста (обложка, иллюстрация, пустая) переносятся как есть —
    класть на них нечего, а «нечего класть» не значит подделать: там
    действительно нет текста.

    Где известны координаты слов (pages_layout) — слово кладётся на своё
    место, слово к слову, как в настоящем сэндвич-PDF: выделение мышью и
    чтение вслух идут по реальным словам и колонкам. Так не получается для
    страниц, прошедших выравнивание перекоса (deskew_sauvola) — после
    поворота координаты слов больше не совпадают напрямую с неповёрнутой
    картинкой страницы; для них используется запасной способ — весь текст
    одним блоком (см. _insert_invisible_text). Текст присутствует полностью
    в обоих случаях, разница только в качестве выделения мышью.

    Возвращает номера страниц, где при запасном способе текст не поместился
    ни одним кеглем — в норме список пустой, это на случай будущей необычно
    плотной страницы, чтобы не сделать вид, что текст лёг весь, когда часть
    обрезалась. У основного способа (слово к слову) такого отказа не бывает —
    каждое слово кладётся независимо от остальных.
    """
    pages_layout = pages_layout or {}
    src = pymupdf.open(path)
    out = pymupdf.open()
    incomplete = []
    try:
        for i in range(src.page_count):
            sp = src[i]
            new_page = out.new_page(width=sp.rect.width, height=sp.rect.height)
            text = pages_text.get(i)
            if text:
                dpi = min(PAGE_IMAGE_DPI,
                          int(PAGE_IMAGE_MAX_PIXELS / (max(sp.rect.width, sp.rect.height) / 72.0)))
                pix = sp.get_pixmap(dpi=max(dpi, 72))
                new_page.insert_image(new_page.rect, stream=pix.tobytes("jpeg", jpg_quality=PAGE_IMAGE_JPEG_QUALITY))
                layout = pages_layout.get(i)
                if layout and layout[0]:
                    _place_word_layer(new_page, layout[0], layout[1])
                elif not _insert_invisible_text(new_page, text):
                    incomplete.append(i + 1)
            else:
                new_page.show_pdf_page(new_page.rect, src, i)
        out.save(str(out_path), garbage=3, deflate=True)
    finally:
        src.close()
        out.close()
    return incomplete


def ocr_document(path: Path, out_dir: Path, tri: dict, heavy: bool = True,
                 progress=None) -> dict:
    """
    Полный проход распознавания.
    heavy=False — модуль M2, один проход без подбора.
    heavy=True  — модуль M3, с калибровкой и переспросом плохих страниц.
    """
    ok, why = tesseract_available()
    if not ok:
        raise RuntimeError(why)

    doc = pymupdf.open(path)
    try:
        roles = tri.get("page_roles") or core.classify_pages(doc)
        content = [r["page"] - 1 for r in roles if r["role"] == "text"]
        if not content:
            raise RuntimeError("в файле нет текстовых страниц, распознавать нечего")

        # сколько страниц считаем одновременно — по размеру самой страницы:
        # у книги обычного формата это все ядра, у скана большого формата
        # (например, развёрнутого листа) — одна, иначе не хватит памяти
        probe_px = doc[content[0]].rect.width * doc[content[0]].rect.height * (OCR_DPI / 72.0) ** 2
        workers = workers_for(int(probe_px))
        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

        try:
            calibration = None
            preset = "sauvola"
            if heavy:
                if progress:
                    progress("подбираю обработку", 0, len(content))
                calibration = calibrate(doc, content, pool=pool, progress=progress)
                preset = calibration["chosen"]

            pages, retried, fixes_total, roman_fixes, weak_words_all = [], 0, 0, [], []
            confusable_fixes: list[dict] = []
            confirmed_weak_words = 0
            pages_layout: dict[int, tuple[list[dict], float]] = {}   # для текстового слоя PDF
            done = 0
            first_boxes = None      # слова первой содержательной страницы — для названия
            first_text = ""
            # страницы идут порциями: рендер — в этом потоке (pymupdf не рассчитан
            # на одновременную работу с одним документом), а распознавание порции —
            # параллельно. Порядок страниц и результат от этого не меняются.
            for start in range(0, len(content), workers):
                batch = content[start:start + workers]
                if progress:
                    progress(f"распознаю, {PRESET_LABELS[preset]}", done + 1, len(content))
                imgs = [render_gray(doc[page_no]) for page_no in batch]
                firsts = _map(pool, lambda im: run_tesseract(preprocess(im, preset), want_boxes=True), imgs)

                for page_no, img, best in zip(batch, imgs, firsts):
                    best_preset = preset

                    if heavy and (best["conf"] < RETRY_CONF or best["words"] < MIN_WORDS):
                        retried += 1
                        alts = [a for a in PRESETS if a != preset]
                        tries = _map(pool, lambda a: (a, run_tesseract(preprocess(img, a), want_boxes=True)), alts)
                        for alt, r in tries:
                            if r["score"] > best["score"]:
                                best, best_preset = r, alt

                    if first_boxes is None:
                        first_boxes, first_text = best["boxes"], best["text"]

                    page_text, fixes = core.fix_homoglyphs(best["text"])
                    fixes_total += fixes
                    # путаные буквы старого набора (н/п/и, з/в, т/г…) — по словарю,
                    # только когда вариант ровно один; каждая правка в отчёт
                    page_text, conf_fixes = core.fix_confusables(page_text)
                    confusable_fixes += [dict(f, page=page_no + 1) for f in conf_fixes]

                    # координаты слов для текстового слоя PDF — с теми же гомоглиф-
                    # правками, что и page_text, но применёнными к списку слов, а не
                    # к склеенному тексту, иначе связь слово-координата потеряется
                    layout_boxes = _homoglyph_fix_boxes(best["boxes"]) if best["boxes"] else []
                    if conf_fixes and layout_boxes:
                        # те же правки — в невидимый слой PDF, слово в слово
                        swap = {f["before"]: f["after"] for f in conf_fixes}
                        layout_boxes = [dict(b, text=b["text"].replace(b["text"].strip(_STRIP), swap[b["text"].strip(_STRIP)]))
                                        if b["text"].strip(_STRIP) in swap else b for b in layout_boxes]

                    # точечная проверка римских цифр — только если знаем масштаб пикселей
                    # относительно исходной страницы; после выравнивания перекоса
                    # координаты больше не совпадают напрямую, такие страницы пропускаем.
                    # Один и тот же перечит патчит сразу оба места — и текст страницы,
                    # и соответствующее слово в layout_boxes — второй раз пересчитывать
                    # не нужно.
                    px_scale = {"upscale_sauvola": 1.5}.get(best_preset, 1.0 if best_preset != "deskew_sauvola" else None)
                    if px_scale and layout_boxes:
                        for risk in find_roman_risks(layout_boxes):
                            fixed = recheck_roman(doc[page_no], risk["box"], px_scale)
                            if fixed and fixed != risk["token"]:
                                pattern = re.compile(r"\b" + re.escape(risk["token"]) + r"\b")
                                new_text, n = pattern.subn(fixed, page_text, count=1)
                                if n:
                                    page_text = new_text
                                    roman_fixes.append({"page": page_no + 1, "before": risk["token"], "after": fixed})
                                layout_boxes[risk["index"]] = dict(layout_boxes[risk["index"]], text=fixed)
                        pages_layout[page_no] = (layout_boxes, px_scale)

                    table = core.detect_table(best["boxes"])
                    formula = core.detect_formula(page_text)
                    weak_words = find_weak_words(best["boxes"])

                    # перечит каждого слабого слова отдельно, на чистой увеличенной
                    # картинке без соседей — на полной странице сегментацию мог сбить
                    # край таблицы или иллюстрации рядом. Ничего не подставляется в
                    # текст молча: совпал перечит увереннее прежнего — снимаем слово
                    # из списка (подтверждено независимо), разошёлся — оставляем как
                    # было, дополнительно показываем человеку второй вариант.
                    #
                    # EasyOCR (если включён) пробуется вторым шагом, только для того,
                    # что Tesseract-перечит не подтвердил — не на каждое слабое слово
                    # подряд, он на порядок медленнее, экономим время намеренно.
                    if px_scale and weak_words:
                        still_weak = []
                        for w in weak_words:
                            orig = w["text"].strip(_STRIP)
                            arr = _crop_region(doc[page_no], w, px_scale)
                            confirmed = False
                            if arr is not None:
                                rt = run_tesseract(arr, lang=LANG, psm="7")
                                rc_text = rt["text"].strip()
                                if rc_text and rc_text.strip(_STRIP) == orig and rt["conf"] >= RECHECK_CONFIRM_CONF:
                                    confirmed_weak_words += 1
                                    confirmed = True
                                elif (rc_text and rc_text.strip(_STRIP) not in ("", orig)
                                        and rt["conf"] > w["conf"] and rt["conf"] >= RECHECK_HINT_CONF):
                                    w["recheck_text"] = rc_text
                                    w["recheck_conf"] = rt["conf"]

                                if not confirmed and EASYOCR_ENABLED:
                                    eo = recheck_weak_word_easyocr(arr)
                                    if eo:
                                        eo_norm = eo["text"].strip(_STRIP)
                                        if eo_norm == orig and eo["conf"] >= RECHECK_CONFIRM_CONF:
                                            confirmed_weak_words += 1
                                            confirmed = True
                                        elif eo_norm not in ("", orig) and eo["conf"] >= RECHECK_HINT_CONF:
                                            w["easyocr_text"] = eo["text"]
                                            w["easyocr_conf"] = eo["conf"]

                                # Два независимо устроенных движка сами, порознь, пришли
                                # к одному и тому же варианту — самое сильное подтверждение,
                                # какое тут вообще можно получить без человека. Текст всё
                                # равно не трогаем — только выделяем эту находку в отчёте.
                                if (w.get("recheck_text") and w.get("easyocr_text")
                                        and w["recheck_text"].strip(_STRIP) == w["easyocr_text"].strip(_STRIP)):
                                    w["engines_agree"] = True
                            if not confirmed:
                                still_weak.append(w)
                        weak_words = still_weak

                    for w in weak_words:
                        w["page"] = page_no + 1
                    weak_words_all.extend(weak_words)

                    pages.append({
                        "page": page_no + 1,
                        "text": page_text,
                        "chars": len(page_text),
                        "conf": best["conf"],
                        "words": best["words"],
                        "preset": best_preset,
                        "origin": "ocr",
                        "hazards": {
                            "table_like": table["table_like"],
                            "formula_like": formula,
                        },
                    })
                    done += 1
        finally:
            if pool is not None:
                pool.shutdown()

        text = "\n\n".join(p["text"] for p in pages if p["text"])

        # у скана нет текстового слоя, поэтому название титульного листа
        # становится известно только сейчас — после распознавания
        title = tri.get("title")
        title_source = tri.get("title_source")
        if title_source in (None, "filename"):
            by_ocr = core.title_from_boxes(first_boxes, first_text)
            if by_ocr:
                title, title_source = by_ocr, "ocr"

        confs = [p["conf"] for p in pages if p["words"] >= MIN_WORDS]
        weak = [p["page"] for p in pages if p["conf"] < RETRY_CONF]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        record = {
            "schema_version": core.SCHEMA_VERSION,
            "doc_id": tri["sha256"][:16],
            "source": {
                "filename": tri["filename"],
                "sha256": tri["sha256"],
                "size_bytes": path.stat().st_size,
                "source_url": None,
                "ingested_at": now,
            },
            "rights": {"holder": core.RIGHTS_HOLDER, "license": None, "access": "machine-readable"},
            "bibliographic": {
                "title": title,
                "title_source": title_source,
                "author": tri.get("author"),
                "publisher": None, "year": None,
                "isbn": core.find_isbn(text),
                "language": "ru",
            },
            "pipeline": {
                "stage": "ocr_heavy" if heavy else "ocr",
                "method": "ocr",
                "ocr": True,
                "engine": "tesseract",
                "lang": LANG,
                "dpi": OCR_DPI,
                "preset": preset,
                "preset_label": PRESET_LABELS[preset],
                "calibration": calibration,
                "processed_at": now,
                "searchable_pdf": False,       # подтверждается ниже, после успешной записи
                "searchable_pdf_incomplete_pages": [],
            },
            "structure": {"toc": [], "has_toc": False},
            "stats": {
                "pages": doc.page_count,
                "content_pages": len(content),
                "skipped_pages": tri.get("skipped_pages"),
                "chars": len(text),
                "words": len(text.split()),
                "mean_conf": round(float(np.mean(confs)), 1) if confs else 0.0,
                "retried_pages": retried,
                "homoglyph_fixes": fixes_total,
                "roman_numeral_fixes": roman_fixes,
                "confusable_fixes": confusable_fixes,
                "weak_words": weak_words_all[:50],  # ограничиваю, чтобы не раздувать документ
                "confirmed_weak_words": confirmed_weak_words,  # перечитаны отдельно и подтверждены — тревога снята
                "table_pages": [p["page"] for p in pages if p["hazards"]["table_like"]],
                "formula_pages": [p["page"] for p in pages if p["hazards"]["formula_like"]],
                "weak_pages": weak,
                "dict_check": core.dictionary_check(pages),
            },
            "pages": pages,
            "entities": [],
            "links": [],
        }

        out_dir.mkdir(parents=True, exist_ok=True)

        # текстовый слой обратно в PDF — доступность для незрячих (CLAUDE.md, п.1):
        # незрячий читатель открывает сам PDF, а не TXT. Одна испорченная книга
        # не должна ронять весь проход: если сборка PDF не удалась, это только
        # значит, что PDF-версии не будет — TXT/MD/JSON всё равно записываются.
        try:
            pages_text = {p["page"] - 1: p["text"] for p in pages if p["text"]}
            incomplete = build_searchable_pdf(path, out_dir / "book_searchable.pdf", pages_text, pages_layout)
            record["pipeline"]["searchable_pdf"] = True
            record["pipeline"]["searchable_pdf_incomplete_pages"] = incomplete
        except Exception as e:
            record["pipeline"]["searchable_pdf_error"] = f"{type(e).__name__}: {e}"

        core.add_book_extras(path, out_dir, tri, record, pages)
        review = core.build_review_report(record)
        record["review"] = {"needs_review": review["needs_review"], "tier": review["tier"], "reasons": review["reasons"]}

        (out_dir / "document.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "book.txt").write_text(text, encoding="utf-8")
        (out_dir / "book.md").write_text(
            "\n\n".join(f"<!-- страница {p['page']} -->\n\n{p['text']}" for p in pages if p["text"]),
            encoding="utf-8")
        (out_dir / "review.md").write_text(review["markdown"], encoding="utf-8")
        return record
    finally:
        doc.close()
