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


def extract_images(pdf_path: Path, out_dir: Path, tri: dict) -> dict:
    """Достаёт картинки в out_dir/images и пишет images.json + images.md. Не бросает исключений наружу."""
    img_dir = out_dir / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    for name in ("images.json", "images.md"):
        (out_dir / name).unlink(missing_ok=True)

    items: list[dict] = []
    scan_pages: list[int] = []
    flat_skipped: list[int] = []
    scan_reason = ""
    problems: list[str] = []
    by_xref: dict[int, dict] = {}
    doc = None
    try:
        doc = pymupdf.open(str(pdf_path))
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
                    scan_pages.append(page_no)    # это сама страница-скан, а не иллюстрация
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

    for it in items:
        it.pop("repeats", None)
    record = {
        "count": len(items),
        "files": sum(1 for _ in img_dir.glob("*")) if img_dir.exists() else 0,
        "scan_reason": scan_reason,
        "scan_pages_skipped": scan_pages,
        "flat_skipped_pages": flat_skipped,
        "problems": problems,
        "items": items,
        "note": ("Достаются растровые картинки, вложенные в PDF. Векторная графика "
                 "и иллюстрации внутри скана отдельными файлами не выдаются."),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "images.md").write_text(render_markdown(record), encoding="utf-8")
    return record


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
    if record["scan_pages_skipped"]:
        pages = record["scan_pages_skipped"]
        lines += ["", f"Страниц-сканов, где вся страница — одна картинка: **{len(pages)}**. "
                      f"Причина: {record['scan_reason']}. Это сами страницы книги, файлами они не выданы."]
    if record["flat_skipped_pages"]:
        lines += ["", f"Пропущено сплошных заливок (маски, подложки): {len(record['flat_skipped_pages'])}."]
    if record["problems"]:
        lines += ["", "## Не удалось", ""] + [f"- {p}" for p in record["problems"]]
    lines += ["", "_Номера страниц — номера страниц PDF (с первой), а не напечатанные на листе._",
              "_Векторная графика (линии, диаграммы) и иллюстрации внутри сканов отдельными файлами не выдаются._"]
    return "\n".join(lines) + "\n"
