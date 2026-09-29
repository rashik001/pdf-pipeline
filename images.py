"""
Картинки из PDF: достаются как отдельные файлы, с номером страницы и описанием.

Что берём: растровые изображения, вложенные в PDF (фотографии, иллюстрации,
логотипы, вставки-схемы). Что НЕ берём и не притворяемся, что берём:
  * векторную графику (линии, диаграммы, нарисованные фигуры) — это не картинки,
    а команды рисования; вырезать их можно только снимком области;
  * иллюстрации внутри скана — у скана вся страница одна большая картинка,
    отдельных вложенных иллюстраций в нём нет. Такие страницы записываются
    в images.json как «скан страницы» и файлом не выдаются.

Результат в папке книги:
  images/            — файлы, имя str-0012_01.jpg = страница 12, картинка 1
  images.json        — полный перечень (страница, размер, цвет, где на странице)
  images.md          — то же для чтения человеком
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pymupdf

# Доля площади страницы, по которой картинка считается «на всю страницу» и т. д.
FULL_PAGE = 0.85
LARGE = 0.25
MEDIUM = 0.03

# Цвет: разброс каналов RGB, ниже которого пиксель считается серым.
GRAY_SPREAD = 8
# Чёрно-белое: доля пикселей, лежащих у самых краёв яркости.
BW_SHARE = 0.97
BW_EDGE = 24
FLAT_STD = 2.0

VERDICTS_SCAN = ("SCAN", "SCAN_HARD", "TEXT_BROKEN")
SIZE_LABELS = {"full": "на всю страницу", "large": "крупная", "medium": "средняя", "small": "малая"}


def _size_class(share: float) -> str:
    if share >= FULL_PAGE:
        return "full"
    if share >= LARGE:
        return "large"
    return "medium" if share >= MEDIUM else "small"


def _color_mode(pix: "pymupdf.Pixmap") -> tuple[str, bool]:
    """
    (цветность, однотонная ли). Цветность: «цветное» | «оттенки серого» |
    «чёрно-белое». Считается по самим пикселям, а не по названию цветового
    пространства: серая фотография часто лежит в PDF как RGB.
    """
    n = pix.n - (1 if pix.alpha else 0)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[..., :n]
    step = max(1, max(pix.h, pix.w) // 600)
    arr = arr[::step, ::step]
    if n >= 3:
        spread = arr.max(axis=2).astype(np.int16) - arr.min(axis=2)
        if np.percentile(spread, 98) > GRAY_SPREAD:
            return "цветное", False
        luma = arr.mean(axis=2)
    else:
        luma = arr[..., 0].astype(np.float32)
    flat = float(luma.std()) < FLAT_STD
    edge = ((luma <= BW_EDGE) | (luma >= 255 - BW_EDGE)).mean()
    return ("чёрно-белое" if edge >= BW_SHARE else "оттенки серого"), flat


def _pixmap_for(doc, xref: int) -> "pymupdf.Pixmap":
    """Пикселы картинки в RGB/серый с учётом маски прозрачности; CMYK приводится к RGB."""
    pix = pymupdf.Pixmap(doc, xref)
    smask = (doc.extract_image(xref) or {}).get("smask", 0)
    if pix.colorspace is not None and pix.colorspace.n == 4:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if smask and not pix.alpha:
        mask = pymupdf.Pixmap(doc, smask)
        if (mask.w, mask.h) != (pix.w, pix.h):
            mask = pymupdf.Pixmap(mask, pix.w, pix.h)   # маска бывает другого разрешения
        pix = pymupdf.Pixmap(pix, mask)
    return pix


def _save(doc, xref: int, path_stem: Path) -> tuple[Path, dict]:
    """
    Сохранить картинку. JPEG кладётся как есть, байт в байт, — без повторного
    сжатия и потерь; всё остальное (маски, CMYK, JPEG 2000, битовые) — в PNG.
    """
    info = doc.extract_image(xref) or {}
    passthrough = (info.get("ext") in ("jpeg", "jpg") and info.get("colorspace") in (1, 3)
                   and not info.get("smask"))
    if passthrough:
        path = path_stem.with_suffix(".jpg")
        path.write_bytes(info["image"])
        pix = pymupdf.Pixmap(info["image"])
    else:
        pix = _pixmap_for(doc, xref)
        path = path_stem.with_suffix(".png")
        pix.save(str(path))
    return path, {"pix": pix}


def _save_clip(page, rect, path_stem: Path) -> tuple[Path, dict]:
    """Картинка без собственного номера в файле (встроенная в поток страницы): снимок области."""
    pix = page.get_pixmap(clip=rect, dpi=200, alpha=False)
    path = path_stem.with_suffix(".png")
    pix.save(str(path))
    return path, {"pix": pix}


# ---------- картинки на сканах ----------
#
# У скана вложенных картинок нет: вся страница — один снимок. Иллюстрацию на нём
# можно только найти по виду: текст даёт много тонких штрихов на бумаге, а
# фотография или рисунок — большое сплошное пятно, отличающееся от бумаги.
# Находится это без распознавания слов, только по яркости и цвету пикселей.

MAX_TEXT_COVER = 0.15        # доля области, занятая распознанными словами: больше — это текст/форма, не иллюстрация
MAX_REGION_SHARE = 0.85      # область на всю страницу — это сама страница-скан
MIN_STRIP_RATIO = 2.8        # вытянутая полоска (подпись, линейка, штамп) — не иллюстрация
STRIP_MAX_HEIGHT = 0.12
DETECT_DPI = 72              # плотные пятна ищутся на мелком снимке,
INK_DPI = 150                # а рисунки на белом поле — на более крупном: на мелком буквы слипаются в пятна
BLOCK = 8                    # пикселей на блок при DETECT_DPI
DIFF_FROM_PAPER = 28         # насколько пиксель должен отличаться от бумаги
BLOCK_DENSITY = 0.65         # доля «небумажных» пикселей в блоке-кандидате
MIN_AREA_SHARE = 0.025       # меньше этой доли страницы — не картинка
MIN_FILL = 0.55              # насколько пятно должно заполнять свой прямоугольник
MIN_SIDE_SHARE = 0.08        # узкие полосы (край скана, линейка) — не картинка
# Однотонная страница с текстом (красная, зелёная, синяя обложка) тоже «не бумага»,
# но фотографией не является: почти все её блоки одного цвета. У найденных на
# корпусе фотографий доля блоков, близких к среднему цвету области, 0.09–0.53, у
# однотонных страниц и заливок — 0.80–1.00.
FLAT_SHARE = 0.75
FLAT_TOLERANCE = 25


def _dense_regions(rgb: "np.ndarray", diff: int = DIFF_FROM_PAPER) -> list[tuple[float, float, float, float]]:
    """
    Плотные пятна: фотографии и цветные вставки, целиком закрашивающие свой прямоугольник. Возвращает прямоугольники
    в долях страницы (x0, y0, x1, y1). Бумага определяется по самым светлым
    пикселям страницы, поэтому пожелтевшая бумага не принимается за картинку.
    """
    from scipy import ndimage as ndi
    h, w, _ = rgb.shape
    luma = rgb.mean(axis=2)
    light = luma >= np.percentile(luma, 95) - 10
    paper = np.median(rgb[light], axis=0)
    nonpaper = np.abs(rgb.astype(np.int16) - paper).max(axis=2) > diff

    bh, bw = h // BLOCK, w // BLOCK
    if bh < 4 or bw < 4:
        return []
    dens = nonpaper[:bh * BLOCK, :bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK).mean(axis=(1, 3))
    mask = dens >= BLOCK_DENSITY
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))      # тонкие линии, рамки, жирные строки
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)))
    labels, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        comp = labels[sl] == i
        area = comp.sum() / (bh * bw)
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if area < MIN_AREA_SHARE or comp.mean() < MIN_FILL:
            continue
        if min(x1 - x0, y1 - y0) < MIN_SIDE_SHARE * min(bh, bw):
            continue
        blocks = rgb[:bh * BLOCK, :bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK, 3).mean(axis=(1, 3))
        cell = blocks[y0:y1, x0:x1][comp].reshape(-1, 3)
        flat = (np.abs(cell - np.median(cell, axis=0)).max(axis=1) <= FLAT_TOLERANCE).mean()
        if flat >= FLAT_SHARE:
            continue
        out.append((x0 / bw, y0 / bh, x1 / bw, y1 / bh))
    return out


GLYPH_SIDE = 0.02            # компонент меньше этой доли высоты страницы считается буквой
MERGE_GAP = 0.012            # зазор (доля высоты), через который куски рисунка склеиваются
MIN_INK = 0.10               # доля «небумажных» пикселей в найденном прямоугольнике


def _ink_regions(rgb: "np.ndarray", diff: int = DIFF_FROM_PAPER) -> list[tuple[float, float, float, float]]:
    """
    Иллюстрации на белом поле (акварель, рисунок): пятно занимает не весь свой
    прямоугольник, поэтому плотными блоками их не взять. Здесь буквы отбрасываются
    по размеру — каждая отдельная связная фигурка мельче GLYPH_SIDE страницы, —
    а оставшееся склеивается в пятна. Таблицы (тонкая решётка) и строки текста
    отсеиваются размером и малой долей закрашенного.
    """
    from scipy import ndimage as ndi
    h, w, _ = rgb.shape
    luma = rgb.mean(axis=2)
    light = luma >= np.percentile(luma, 95) - 10
    paper = np.median(rgb[light], axis=0)
    ink = np.abs(rgb.astype(np.int16) - paper).max(axis=2) > diff

    labels, n = ndi.label(ink, structure=np.ones((3, 3)))
    if n == 0:
        return []
    keep = np.zeros(n + 1, dtype=bool)
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        side = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        keep[i] = side >= GLYPH_SIDE * h
    big = keep[labels]
    gap = max(3, int(MERGE_GAP * h))
    merged = ndi.binary_dilation(big, structure=np.ones((3, 3)), iterations=gap)
    labels2, n2 = ndi.label(merged)
    out = []
    for i, sl in enumerate(ndi.find_objects(labels2), start=1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if (x1 - x0) < MIN_SIDE_SHARE * w or (y1 - y0) < MIN_SIDE_SHARE * w:
            continue
        if (x1 - x0) * (y1 - y0) < MIN_AREA_SHARE * w * h:
            continue
        cell = big[y0:y1, x0:x1]
        if cell.mean() < MIN_INK:
            continue
        px = rgb[y0:y1, x0:x1][cell].astype(np.float32)
        if (np.abs(px - np.median(px, axis=0)).max(axis=1) <= FLAT_TOLERANCE).mean() >= FLAT_SHARE:
            continue                                  # однотонная заливка или чёрная плашка
        out.append((x0 / w, y0 / h, x1 / w, y1 / h))
    return out


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def detect_picture_regions(page, words: list[tuple[float, float, float, float]]) -> list[tuple[tuple[float, float, float, float], str]]:
    """Два детектора вместе; если прямоугольники накрывают друг друга — остаётся больший."""
    def render(dpi):
        pm = page.get_pixmap(dpi=dpi, alpha=False)
        return np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.h, pm.w, 3)
    coarse = render(DETECT_DPI)
    if (coarse.mean(axis=2) < COVER_LUMA).mean() > COVER_SHARE:
        return []      # страница почти целиком тёмная/цветная (обложка, фотоплёнка): картинка — сама страница
    paper = _paper_color(coarse)
    ink_img = render(min(INK_DPI, int(MAX_INK_SIDE / max(page.rect.width, page.rect.height) * 72)))
    found = sorted(_dense_regions(coarse) + _ink_regions(ink_img) + _ink_regions(ink_img, PALE_DIFF),
                   key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))
    out: list[tuple[float, float, float, float]] = []
    for r in found:
        w, h = r[2] - r[0], r[3] - r[1]
        pw, ph = page.rect.width, page.rect.height
        if w * h > MAX_REGION_SHARE:
            continue
        if h * ph > 0 and (w * pw) / (h * ph) > MIN_STRIP_RATIO and h < STRIP_MAX_HEIGHT:
            continue
        if _text_cover(r, words) > MAX_TEXT_COVER:
            continue
        if _looks_like_table(page, r):
            continue
        r = _trim_captions(r, words)
        r, how = _refine_region(page, r, words, paper)
        if all(_overlap(r, o) < 0.5 for o, _h in out):
            out.append((r, how))
    out.sort(key=lambda t: (t[0][1], t[0][0]))
    return out


MAX_INK_SIDE = 2000          # большие форматы: снимок для поиска рисунков не длиннее 2000 px по стороне
PALE_DIFF = 12               # второй проход для бледных рисунков (карандаш, светлые окна программ)
COVER_LUMA = 190             # пиксель темнее этого — не бумага
COVER_SHARE = 0.6            # больше такой доли страницы — страница не на бумаге, отдельных иллюстраций на ней не ищем
REFINE_DPI = 150             # уточнение краёв идёт на более крупном снимке, чем поиск
REFINE_PAD = 0.03            # окно уточнения шире найденной области (доля страницы) — чтобы найти настоящий край
REFINE_DIFF = 12             # порог отличия от бумаги при уточнении: ниже, чтобы брать светлые края (небо, виньетка)
EDGE_MIN_COVER = 0.35        # строка/столбец на краю считается частью картинки, если закрашена хотя бы на эту долю от типичной
TRIM_MIN_FILL = 0.7          # подрезка хвостов только у почти сплошных пятен (фото); у рисунков с выступами — нет
REFINE_MIN_KEEP = 0.5        # уточнённая область меньше половины найденной — уточнению не верим


def _paper_color(rgb):
    luma = rgb.mean(axis=2)
    return np.median(rgb[luma >= np.percentile(luma, 95) - 10], axis=0)


def _refine_region(page, r, words, paper):
    """
    Подгонка краёв под настоящую границу картинки. Грубый поиск на мелком снимке
    даёт запас в несколько пунктов со всех сторон; здесь область перерисовывается в
    REFINE_DPI с полями, слова выбрасываются из маски, берётся связное пятно, лежащее
    в найденной области, и края подрезаются до строк/столбцов, которые действительно
    закрашены. Возвращает (прямоугольник, «уточнено» или «грубо»).
    """
    from scipy import ndimage as ndi
    W, H = page.rect.width, page.rect.height
    wx0, wy0 = max(r[0] - REFINE_PAD, 0.0), max(r[1] - REFINE_PAD, 0.0)
    wx1, wy1 = min(r[2] + REFINE_PAD, 1.0), min(r[3] + REFINE_PAD, 1.0)
    clip = pymupdf.Rect(page.rect.x0 + wx0 * W, page.rect.y0 + wy0 * H, page.rect.x0 + wx1 * W, page.rect.y0 + wy1 * H)
    pm = page.get_pixmap(clip=clip, dpi=REFINE_DPI, alpha=False)
    img = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.h, pm.w, 3)
    h, w = img.shape[:2]
    sm = ndi.uniform_filter(img.astype(np.float32), size=(3, 3, 1))
    mask = np.abs(sm - paper).max(axis=2) > REFINE_DIFF
    for a, b, c, d in words:                                   # текст (подписи) — не часть картинки
        x0 = int((a - wx0) / (wx1 - wx0) * w) - 2
        x1 = int((c - wx0) / (wx1 - wx0) * w) + 2
        y0 = int((b - wy0) / (wy1 - wy0) * h) - 2
        y1 = int((d - wy0) / (wy1 - wy0) * h) + 2
        if x1 > 0 and y1 > 0 and x0 < w and y0 < h:
            mask[max(y0, 0):y1, max(x0, 0):x1] = False
    k = max(3, int(0.004 * max(h, w)))
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=k)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)), iterations=1)
    # компонента, больше всего лежащая внутри найденной области
    ix0, iy0 = int((r[0] - wx0) / (wx1 - wx0) * w), int((r[1] - wy0) / (wy1 - wy0) * h)
    ix1, iy1 = int((r[2] - wx0) / (wx1 - wx0) * w), int((r[3] - wy0) / (wy1 - wy0) * h)
    labels, n = ndi.label(mask)
    if n == 0:
        return r, "грубо"
    inside = np.bincount(labels[iy0:iy1, ix0:ix1].ravel(), minlength=n + 1)
    inside[0] = 0
    best = int(inside.argmax())
    if inside[best] < 0.3 * (ix1 - ix0) * (iy1 - iy0):
        return r, "грубо"
    comp = labels == best
    ys, xs = np.where(comp)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # подрезка хвостов: край считается картинкой, только если строка/столбец закрашены достаточно полно
    sub = comp[y0:y1, x0:x1]
    if sub.mean() < TRIM_MIN_FILL:      # рисунок неправильной формы (крыло, ветка, хвост): выступы — тоже рисунок
        ry, cx = np.arange(sub.shape[0]), np.arange(sub.shape[1])
        new = (wx0 + x0 / w * (wx1 - wx0), wy0 + y0 / h * (wy1 - wy0),
               wx0 + x1 / w * (wx1 - wx0), wy0 + y1 / h * (wy1 - wy0))
        if (new[2] - new[0]) * (new[3] - new[1]) < REFINE_MIN_KEEP * (r[2] - r[0]) * (r[3] - r[1]):
            return r, "грубо"
        return new, "уточнено"
    row, col = sub.mean(axis=1), sub.mean(axis=0)
    rt, ct = max(np.median(row), 1e-6) * EDGE_MIN_COVER, max(np.median(col), 1e-6) * EDGE_MIN_COVER
    ry, cx = np.where(row >= rt)[0], np.where(col >= ct)[0]
    if len(ry) == 0 or len(cx) == 0:
        return r, "грубо"
    y0, y1, x0, x1 = y0 + ry.min(), y0 + ry.max() + 1, x0 + cx.min(), x0 + cx.max() + 1
    new = (wx0 + x0 / w * (wx1 - wx0), wy0 + y0 / h * (wy1 - wy0),
           wx0 + x1 / w * (wx1 - wx0), wy0 + y1 / h * (wy1 - wy0))
    if (new[2] - new[0]) * (new[3] - new[1]) < REFINE_MIN_KEEP * (r[2] - r[0]) * (r[3] - r[1]):
        return r, "грубо"
    return new, "уточнено"


def _trim_captions(r, words):
    """Срезать с верхнего и нижнего края строки текста (подпись, кусок соседнего абзаца), задевшие область."""
    x0, y0, x1, y1 = r
    mid = (y0 + y1) / 2
    for a, b, c, d in words:
        cx = (a + c) / 2
        if not (x0 <= cx <= x1):
            continue
        if b >= mid and b < y1 and d > y1 - 0.02:
            y1 = max(min(y1, b), mid)
        elif d <= mid and d > y0 and b < y0 + 0.02:
            y0 = min(max(y0, d), mid)
    return (x0, y0, x1, y1)


def _looks_like_table(page, r) -> bool:
    """Таблица: не меньше трёх тонких линий на всю ширину области (у рисунков и логотипов таких нет)."""
    clip = pymupdf.Rect(page.rect.x0 + r[0] * page.rect.width, page.rect.y0 + r[1] * page.rect.height,
                        page.rect.x0 + r[2] * page.rect.width, page.rect.y0 + r[3] * page.rect.height)
    pm = page.get_pixmap(clip=clip, dpi=100, colorspace=pymupdf.csGRAY, alpha=False)
    g = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.h, pm.w)
    full = (g < 140).mean(axis=1) >= 0.7
    runs, n = 0, 0
    for v in list(full) + [False]:
        if v:
            n += 1
        else:
            if 0 < n <= 4:
                runs += 1
            n = 0
    return runs >= 3


def _text_cover(r, words) -> float:
    """Какая доля области закрыта рамками распознанных слов (в долях страницы)."""
    area = max((r[2] - r[0]) * (r[3] - r[1]), 1e-9)
    n = 400
    x0, y0, x1, y1 = r
    mask = np.zeros((40, 40), dtype=bool)
    for a, b, c, d in words:
        ix0, iy0, ix1, iy1 = max(a, x0), max(b, y0), min(c, x1), min(d, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        mask[int((iy0 - y0) / (y1 - y0) * 40):max(int((iy1 - y0) / (y1 - y0) * 40 + 0.999), 1),
             int((ix0 - x0) / (x1 - x0) * 40):max(int((ix1 - x0) / (x1 - x0) * 40 + 0.999), 1)] = True
    return float(mask.mean())


def _extract_scan_pictures(page, words, page_no: int, img_dir: Path, start_k: int) -> list[dict]:
    """Найти и вырезать иллюстрации со страницы-снимка в родном разрешении скана."""
    regions = detect_picture_regions(page, words)
    recs = []
    if not regions:
        return recs
    # родное разрешение: у страницы-снимка берём dpi самой картинки
    info = page.get_image_info()
    native = 200
    if info:
        big = max(info, key=lambda i: i["width"] * i["height"])
        native = int(min(max(big["width"] / max(page.rect.width, 1) * 72, 72), 400))
    for k, ((fx0, fy0, fx1, fy1), precision) in enumerate(regions, start=start_k):
        r = pymupdf.Rect(page.rect.x0 + fx0 * page.rect.width, page.rect.y0 + fy0 * page.rect.height,
                         page.rect.x0 + fx1 * page.rect.width, page.rect.y0 + fy1 * page.rect.height)
        share = r.get_area() / max(page.rect.width * page.rect.height, 1.0)
        img_dir.mkdir(parents=True, exist_ok=True)
        path = img_dir / f"str-{page_no:04d}_{k:02d}.jpg"
        crop = page.get_pixmap(clip=r, dpi=native, alpha=False)
        crop.save(str(path), jpg_quality=92)
        color, _flat = _color_mode(crop)
        recs.append({
            "page": page_no, "file": f"images/{path.name}",
            "width_px": crop.w, "height_px": crop.h, "color": color,
            "size_class": SIZE_LABELS[_size_class(share)], "page_share": round(share, 3),
            "bbox": [round(v, 1) for v in r], "how": "вырезано из снимка страницы по виду", "bbox_precision": precision,
            "bytes": path.stat().st_size,
        })
    return recs


def _layer_words(layer_doc, pno: int, page) -> list[tuple[float, float, float, float]]:
    """Рамки слов распознанного слоя страницы в долях страницы."""
    if layer_doc is None or pno >= len(layer_doc):
        return []
    lp = layer_doc[pno]
    W, H = max(lp.rect.width, 1), max(lp.rect.height, 1)
    return [(w[0] / W, w[1] / H, w[2] / W, w[3] / H) for w in lp.get_text("words")]


def extract_images(pdf_path: Path, out_dir: Path, tri: dict, layer_pdf: Path | None = None) -> dict:
    """Достаёт картинки в out_dir/images и пишет images.json + images.md. Не бросает исключений наружу."""
    img_dir = out_dir / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    for name in ("images.json", "images.md"):
        (out_dir / name).unlink(missing_ok=True)

    items: list[dict] = []
    scan_pages: list[int] = []
    cut_pages: list[int] = []
    no_layer: list[int] = []
    layer_doc = None
    flat_skipped: list[int] = []
    scan_reason = ""
    problems: list[str] = []
    by_xref: dict[int, dict] = {}
    doc = None
    try:
        doc = pymupdf.open(str(pdf_path))
        if layer_pdf is not None and Path(layer_pdf).exists():
            layer_doc = pymupdf.open(str(layer_pdf))
        elif sum(1 for pg in doc if pg.get_text("words")) >= 0.5 * max(len(doc), 1):
            layer_doc = pymupdf.open(str(pdf_path))       # собственный текстовый слой книги
        # Книга-скан: вся страница — одна картинка. Тогда картинка «на всю страницу» —
        # это сама страница, а не иллюстрация в ней.
        with_full = 0
        for pg in doc:
            area = max(pg.rect.width * pg.rect.height, 1.0)
            if any((pymupdf.Rect(i["bbox"]) & pg.rect).get_area() / area >= FULL_PAGE
                   for i in pg.get_image_info()):
                with_full += 1
        if tri.get("verdict") in VERDICTS_SCAN:
            scan_reason = "по заключению триажа книга — скан"
        elif with_full >= 0.5 * max(len(doc), 1):
            scan_reason = f"на {with_full} страницах из {len(doc)} картинка занимает всю страницу"
        is_scan = bool(scan_reason)
        counter_on_page: dict[int, int] = {}
        for pno in range(len(doc)):
            page = doc[pno]
            page_no = pno + 1
            page_area = max(page.rect.width * page.rect.height, 1.0)
            for info in page.get_image_info(xrefs=True):
                bbox = pymupdf.Rect(info["bbox"]) & page.rect
                if bbox.is_empty:
                    continue                      # целиком за краем страницы — на ней не видна
                share = bbox.get_area() / page_area
                cls = _size_class(share)
                xref = info.get("xref") or 0

                if is_scan and cls == "full":
                    if page_no not in scan_pages:
                        scan_pages.append(page_no)    # это сама страница-скан, а не иллюстрация
                        try:
                            if layer_doc is None:
                                no_layer.append(page_no)
                                continue
                            found = _extract_scan_pictures(page, _layer_words(layer_doc, pno, page), page_no,
                                                           img_dir, counter_on_page.get(page_no, 0) + 1)
                            counter_on_page[page_no] = counter_on_page.get(page_no, 0) + len(found)
                            items.extend(found)
                            if found:
                                cut_pages.append(page_no)
                        except Exception as e:
                            problems.append(f"стр. {page_no}: поиск иллюстраций на скане не удался ({type(e).__name__}: {e})")
                    continue

                if xref and xref in by_xref:
                    prev = by_xref[xref]
                    items.append({**prev, "page": page_no, "bbox": [round(v, 1) for v in bbox],
                                  "page_share": round(share, 3), "size_class": SIZE_LABELS[cls],
                                  "repeat_of_page": prev["page"]})
                    prev["repeats"] = prev.get("repeats", 0) + 1
                    continue

                k = counter_on_page.get(page_no, 0) + 1
                counter_on_page[page_no] = k
                stem = img_dir / f"str-{page_no:04d}_{k:02d}"
                img_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if xref:
                        path, extra = _save(doc, xref, stem)
                        how = "вложенный файл" if path.suffix == ".jpg" else "перекодирован в PNG"
                    else:
                        path, extra = _save_clip(page, bbox, stem)
                        how = "снимок области страницы"
                    pix = extra["pix"]
                    color, flat = _color_mode(pix)
                    w, h = pix.w, pix.h
                    if flat:                      # сплошная заливка: маска, подложка, разделитель
                        pix = extra = None
                        path.unlink(missing_ok=True)
                        counter_on_page[page_no] = k - 1
                        flat_skipped.append(page_no)
                        continue
                    pix = None
                    extra = None
                    # проверка: файл открывается и размеры те, что записаны
                    check = pymupdf.Pixmap(str(path))
                    if (check.w, check.h) != (w, h):
                        raise ValueError(f"размер файла {check.w}×{check.h} не совпал с {w}×{h}")
                except Exception as e:
                    problems.append(f"стр. {page_no}: не извлеклась ({type(e).__name__}: {e})")
                    counter_on_page[page_no] = k - 1
                    continue

                rec = {
                    "page": page_no, "file": f"images/{path.name}",
                    "width_px": w, "height_px": h,
                    "color": color,
                    "size_class": SIZE_LABELS[cls], "page_share": round(share, 3),
                    "bbox": [round(v, 1) for v in bbox], "how": how,
                    "bytes": path.stat().st_size,
                }
                items.append(rec)
                if xref:
                    by_xref[xref] = rec
    except Exception as e:
        problems.append(f"извлечение прервано: {type(e).__name__}: {e}")
    finally:
        if doc is not None:
            doc.close()
        if layer_doc is not None:
            layer_doc.close()

    for it in items:
        it.pop("repeats", None)
    record = {
        "count": len(items),
        "files": sum(1 for _ in img_dir.glob("*")) if img_dir.exists() else 0,
        "scan_reason": scan_reason,
        "scan_pages_skipped": scan_pages,
        "scan_pages_with_cutouts": cut_pages,
        "scan_pages_without_text_layer": no_layer,
        "flat_skipped_pages": flat_skipped,
        "problems": problems,
        "items": items,
        "note": ("Достаются растровые картинки, вложенные в PDF. На сканах иллюстрации "
                 "ищутся по виду страницы (плотные пятна и крупные рисунки) и вырезаются с приблизительными "
                 "границами; бледные и контурные рисунки, иллюстрации на белом поле и фото на однотонном "
                 "фоне могут не находиться. Векторная графика отдельными файлами не выдаётся."),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_record(out_dir, record)
    return record


def write_record(out_dir: Path, record: dict) -> None:
    (out_dir / "images.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "images.md").write_text(render_markdown(record), encoding="utf-8")


def render_markdown(record: dict) -> str:
    lines = ["# Картинки", ""]
    if not record["items"]:
        lines.append("Растровых картинок в этом PDF не найдено.")
    else:
        lines += [f"Картинок на страницах: **{record['count']}**, файлов: **{record['files']}**."
                  + (" Файлов меньше, потому что одна и та же картинка стоит на нескольких страницах."
                     if record["files"] < record["count"] else ""), "",
                  "| Страница | Файл | Размер, px | Цвет | Размер на странице | Где на странице (pt) |",
                  "|---|---|---|---|---|---|"]
        for it in record["items"]:
            rep = f" (та же картинка, что на стр. {it['repeat_of_page']})" if it.get("repeat_of_page") else ""
            lines.append(f"| {it['page']} | {it['file']}{rep} | {it['width_px']}×{it['height_px']} | "
                         f"{it['color']} | "
                         f"{it['size_class']} ({round(it['page_share'] * 100)}%) | "
                         f"{', '.join(str(round(v)) for v in it['bbox'])} |")
    described = [it for it in record["items"] if it.get("alt") and not it.get("repeat_of_page")]
    if described:
        lines += ["", "## Описания для незрячих читателей", "",
                  "_Описания написал ИИ по самой картинке, человек их не проверял: они могут ошибаться. "
                  "Подписи из самой книги здесь не приведены._", ""]
        for it in described:
            lines += [f"### Страница {it['page']} — {Path(it['file']).name}", "", it["alt"], "",
                      f"_{it['alt_source']}_", ""]
    ds = record.get("describe") or {}
    if ds.get("state") == "on":
        note = f"Описаний написано: {ds['described']}"
        if ds.get("failed"):
            note += f"; не удалось: {ds['failed']}"
        if ds.get("skipped_over_limit"):
            note += f"; не описано из-за лимита на книгу: {ds['skipped_over_limit']}"
        if ds.get("fatal"):
            note += f"; остановлено: {ds['fatal']}"
        lines += ["", note + "."]
    elif record["items"]:
        lines += ["", "Описания картинок не составлялись: ИИ не подключён (раздел «Настройки»)."]
    if record["scan_pages_skipped"]:
        pages = record["scan_pages_skipped"]
        lines += ["", f"Страниц-сканов, где вся страница — одна картинка: **{len(pages)}**. "
                      f"Причина: {record['scan_reason']}. Сами страницы книги файлами не выданы; "
                      f"иллюстрации на них вырезаны по виду там, где найдены (страницы: "
                      f"{', '.join(map(str, record.get('scan_pages_with_cutouts', []))) or 'нет'}), "
                      f"границы приблизительные, часть иллюстраций могла не найтись."]
        if record.get("scan_pages_without_text_layer"):
            lines += ["", f"На {len(record['scan_pages_without_text_layer'])} страницах-сканах иллюстрации не искались: "
                          f"нет распознанного текстового слоя (запустите распознавание), без него нельзя отличить рисунок от текста."]
    if record["flat_skipped_pages"]:
        lines += ["", f"Пропущено сплошных заливок (маски, подложки): {len(record['flat_skipped_pages'])}."]
    if record["problems"]:
        lines += ["", "## Не удалось", ""] + [f"- {p}" for p in record["problems"]]
    lines += ["", "_Номера страниц — номера страниц PDF (с первой), а не напечатанные на листе._",
              "_Векторная графика (линии, диаграммы) и иллюстрации на сканах ищутся по виду и могут быть найдены не все._"]
    return "\n".join(lines) + "\n"
