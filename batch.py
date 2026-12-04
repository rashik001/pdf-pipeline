"""
Пакетный прогон по папке и реестр изданий.

    python batch.py ~/books                 триаж всех PDF + извлечение текста
    python batch.py ~/books --ocr           плюс распознавание сканов (долго)
    python batch.py ~/books --force         обработать заново даже то, что уже есть
    python batch.py --registry              только пересобрать реестр, ничего не обрабатывая

Работает добавлением: файл узнаётся по контрольной сумме, поэтому повторный
запуск обрабатывает только то, чего ещё не было. Положил новую книгу в папку,
запустил снова — она встанет в реестр, остальные не трогаются.

Реестр собирается по всему, что лежит в data/out, а не только по этому запуску,
и пишется в два вида: CSV — чтобы открыть в таблице и показать человеку,
JSON — чтобы читала программа.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import core

BASE = Path(__file__).parent
UPLOADS = BASE / "data" / "uploads"
OUT = BASE / "data" / "out"

VERDICT_LABELS = {
    "TEXT": "текстовый PDF",
    "TEXT_BROKEN": "текст повреждён",
    "SCAN": "обычный скан",
    "SCAN_HARD": "тяжёлый скан",
    "IMAGES_ONLY": "только изображения",
    "ERROR": "ошибка",
}

TITLE_SOURCE_LABELS = {
    "metadata": "метаданные файла",
    "layout": "титульный лист",
    "ocr": "распознано с титула",
    "filename": "имя файла",
}


def find_pdfs(folder: Path) -> list[Path]:
    """
    Все PDF в папке и подпапках, по алфавиту. Служебные файлы пропускаем.

    Отдельно пропускаем собственное хранилище конвейера: если папку с книгами
    указали так, что внутри неё оказался и сам проект, обход добирался до
    data/uploads и начинал обрабатывать наши же копии как новые издания.
    Они узнаются по контрольной сумме и в реестр не попадают дважды, но время
    на них тратится, а в журнале появляются файлы с именами вида a0df4983.pdf.
    """
    own_data = (BASE / "data").resolve()
    found = []
    for p in sorted(folder.rglob("*.pdf")):
        if not p.is_file() or p.name.startswith((".", "_tmp_")):
            continue
        if own_data in p.resolve().parents:
            continue
        found.append(p)
    return found


def process_one(path: Path, doc_id: str, do_ocr: bool, force: bool,
                verify_layer: bool = True) -> tuple[str, dict]:
    """
    Обработать один файл. Возвращает (что сделали, паспорт триажа).
    Что сделали: "пропущен" | "триаж" | "текст" | "распознан" | "ошибка".
    """
    out_dir = OUT / doc_id
    triage_file = out_dir / "triage.json"

    if triage_file.is_file() and not force:
        tri = json.loads(triage_file.read_text(encoding="utf-8"))
        # если распознавание просили, а его ещё не было — доделаем
        need_ocr = (do_ocr and tri.get("verdict") in ("SCAN", "SCAN_HARD", "TEXT_BROKEN")
                    and not (out_dir / "document.json").is_file())
        if not need_ocr:
            return "пропущен", tri
    else:
        tri = core.triage(path, original_name=path.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        triage_file.write_text(json.dumps(tri, ensure_ascii=False, indent=2), encoding="utf-8")

    # исходник кладём рядом, чтобы работать всегда с одной копией
    stored = UPLOADS / f"{doc_id}.pdf"
    if not stored.is_file():
        UPLOADS.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(path.read_bytes())

    verdict = tri.get("verdict")

    if verdict == "TEXT":
        core.extract_text(stored, out_dir, tri, verify_layer=verify_layer)
        return "текст", tri

    if verdict in ("SCAN", "SCAN_HARD", "TEXT_BROKEN") and tri.get("content_pages"):
        if not do_ocr:
            return "триаж", tri
        import ocr
        heavy = verdict in ("SCAN_HARD", "TEXT_BROKEN")
        ocr.ocr_document(stored, out_dir, tri, heavy=heavy)
        return "распознан", tri

    return "триаж", tri


def final_title(doc_id: str, tri: dict) -> tuple[str, str]:
    """Название и его источник — из паспорта документа, если он уже есть."""
    doc_file = OUT / doc_id / "document.json"
    if doc_file.is_file():
        try:
            bib = json.loads(doc_file.read_text(encoding="utf-8")).get("bibliographic") or {}
            if bib.get("title"):
                return bib["title"], bib.get("title_source") or ""
        except Exception:
            pass
    return tri.get("title") or "", tri.get("title_source") or ""


def collect_registry() -> list[dict]:
    """Реестр по всему, что обработано, — свежее сверху."""
    rows = []
    if not OUT.is_dir():
        return rows
    for d in sorted(OUT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        tri_file = d / "triage.json"
        if not tri_file.is_file():
            continue
        tri = json.loads(tri_file.read_text(encoding="utf-8"))
        doc_file = d / "document.json"
        doc = json.loads(doc_file.read_text(encoding="utf-8")) if doc_file.is_file() else {}
        bib = doc.get("bibliographic") or {}
        stats = doc.get("stats") or {}
        pipe = doc.get("pipeline") or {}
        review = doc.get("review") or {}

        rows.append({
            "doc_id": d.name,
            "файл": tri.get("filename"),
            "название": bib.get("title") or tri.get("title"),
            "откуда_название": TITLE_SOURCE_LABELS.get(
                bib.get("title_source") or tri.get("title_source"), ""),
            "isbn": bib.get("isbn") or "",
            "страниц": tri.get("pages"),
            "размер_мб": tri.get("size_mb"),
            "вердикт": VERDICT_LABELS.get(tri.get("verdict"), tri.get("verdict")),
            "содержательных_страниц": tri.get("content_pages"),
            "текстовый_слой_%": (round((tri.get("text_ratio") or 0) * 100)
                                 if tri.get("text_ratio") is not None else ""),
            "dpi": tri.get("dpi") or "",
            "распознавание": "да" if pipe.get("ocr") else ("нет" if pipe else ""),
            "символов": stats.get("chars", ""),
            "уверенность_%": stats.get("mean_conf", ""),
            "страниц_с_таблицами": len(stats.get("table_pages") or []),
            "страниц_с_формулами": len(stats.get("formula_pages") or []),
            "слов_под_вопросом": len(stats.get("weak_words") or []),
            "текст_готов": "да" if (d / "book.txt").is_file() else "нет",
            "уровень_проверки": review.get("tier") or ("" if not doc else "чисто"),
            "причины_проверки": "; ".join(review.get("reasons") or []),
            "sha256": tri.get("sha256"),
            "обработано": pipe.get("processed_at") or "",
        })
    return rows


def write_review_queue(rows: list[dict]) -> Path:
    """
    Единый список приоритетов по всему корпусу — не тысяча отдельных
    review.md, которые никто не откроет по одному, а один ранжированный
    список: сначала «срочно», по нему работать в первую очередь; «стоит
    посмотреть» — россыпью, когда будет время, не обязательно всё подряд;
    «чисто» — просто число, спорить не с чем.
    """
    reviewed = [r for r in rows if r.get("уровень_проверки")]
    urgent = [r for r in reviewed if r["уровень_проверки"] == "срочно"]
    minor = [r for r in reviewed if r["уровень_проверки"] == "стоит_посмотреть"]
    clean = [r for r in reviewed if r["уровень_проверки"] == "чисто"]

    lines = [f"# Очередь на проверку — {len(reviewed)} изданий", "",
             f"🔴 срочно: {len(urgent)}  ·  🟡 стоит посмотреть: {len(minor)}  ·  🟢 чисто: {len(clean)}", ""]

    if urgent:
        lines += ["## 🔴 Срочно — начать отсюда", ""]
        for r in urgent:
            lines.append(f"- **{r['название'] or r['файл']}** (`{r['doc_id']}`) — {r['причины_проверки']}")
        lines.append("")

    if minor:
        lines += ["## 🟡 Стоит посмотреть — не горит, можно выборочно", ""]
        for r in minor:
            lines.append(f"- {r['название'] or r['файл']} (`{r['doc_id']}`) — {r['причины_проверки']}")
        lines.append("")

    if clean:
        lines += [f"## 🟢 Чисто — {len(clean)} изданий, без явных поводов для проверки", ""]

    path = BASE / "data" / "review_queue.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_registry(rows: list[dict]) -> tuple[Path, Path]:
    data_dir = BASE / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "registry.csv"
    json_path = data_dir / "registry.json"

    if rows:
        # utf-8-sig — иначе Excel открывает кириллицу кракозябрами
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
            w.writeheader()
            w.writerows(rows)

    json_path.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "schema_version": core.SCHEMA_VERSION,
        "count": len(rows),
        "items": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Пакетная обработка PDF и реестр изданий",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="папка с PDF (ищет и в подпапках)")
    ap.add_argument("--ocr", action="store_true",
                    help="распознавать сканы (долго: порядка 70 страниц в минуту)")
    ap.add_argument("--force", action="store_true",
                    help="обработать заново даже то, что уже в data/out")
    ap.add_argument("--registry", action="store_true",
                    help="только пересобрать реестр, ничего не обрабатывая")
    ap.add_argument("--no-layer-check", action="store_true",
                    help="не сверять текстовый слой с напечатанным на странице "
                         "(сверка требует Tesseract и добавляет секунды 3-5 на книгу)")
    ap.add_argument("--no-index", action="store_true",
                    help="не обновлять поисковый индекс после прогона")
    args = ap.parse_args()

    if args.registry:
        rows = collect_registry()
        csv_path, json_path = write_registry(rows)
        queue_path = write_review_queue(rows)
        print(f"Реестр пересобран: {len(rows)} изданий")
        print(f"  {csv_path}")
        print(f"  {json_path}")
        print(f"  {queue_path}")
        return 0

    if not args.folder:
        ap.error("укажите папку с PDF или --registry")

    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"Папка не найдена: {folder}", file=sys.stderr)
        return 1

    pdfs = find_pdfs(folder)
    if not pdfs:
        print(f"В папке {folder} нет PDF")
        return 1

    if args.ocr:
        import ocr
        ok, why = ocr.tesseract_available()
        if not ok:
            print(f"Распознавание запрошено, но недоступно: {why}", file=sys.stderr)
            return 1

    print(f"Файлов найдено: {len(pdfs)}   папка: {folder}")
    print("Распознавание сканов: " + ("включено" if args.ocr else "выключено (--ocr)"))
    print("Сверка текстового слоя с напечатанным: "
          + ("выключена (--no-layer-check)" if args.no_layer_check else "включена"))
    print()

    counters: dict[str, int] = {}
    seen: dict[str, str] = {}
    started = time.time()

    for n, path in enumerate(pdfs, start=1):
        rel = path.relative_to(folder)
        print(f"[{n}/{len(pdfs)}] {str(rel)[:70]}", flush=True)
        t0 = time.time()
        try:
            # контрольную сумму считаем до обработки: копию того же издания
            # нельзя не только записывать в реестр дважды, но и обрабатывать —
            # иначе она перезапишет паспорт оригинала своим именем файла
            doc_id = core.sha256(path)[:16]
            if doc_id in seen:
                action = "дубликат"
                print(f"          тот же файл, что и «{seen[doc_id]}» — пропускаю")
            else:
                action, tri = process_one(path, doc_id, do_ocr=args.ocr, force=args.force,
                                          verify_layer=not args.no_layer_check)
                seen[doc_id] = tri.get("filename", "")
                print(f"          {VERDICT_LABELS.get(tri.get('verdict'), '?')}, "
                      f"{tri.get('pages')} стр. — {action} за {time.time() - t0:.1f}с")
                # у скана название появляется только после распознавания,
                # то есть в паспорте документа, а не в паспорте триажа
                title, source = final_title(doc_id, tri)
                if title:
                    print(f"          «{title[:64]}» ({TITLE_SOURCE_LABELS.get(source, '')})")
        except KeyboardInterrupt:
            print("\nПрервано. Собираю реестр по тому, что успели.")
            break
        except Exception as e:
            action = "ошибка"
            print(f"          ОШИБКА {type(e).__name__}: {e}")
            traceback.print_exc(file=sys.stderr)
        counters[action] = counters.get(action, 0) + 1

    rows = collect_registry()
    csv_path, json_path = write_registry(rows)
    queue_path = write_review_queue(rows)
    urgent = sum(1 for r in rows if r.get("уровень_проверки") == "срочно")
    minor = sum(1 for r in rows if r.get("уровень_проверки") == "стоит_посмотреть")

    print()
    print(f"Готово за {time.time() - started:.0f}с: " +
          ", ".join(f"{k} — {v}" for k, v in sorted(counters.items())))
    print(f"В реестре изданий: {len(rows)}")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    if urgent or minor:
        print(f"\nОчередь на проверку: 🔴 срочно — {urgent}, 🟡 стоит посмотреть — {minor}")
        print(f"  {queue_path}")
    if not args.no_index:
        import search
        print("\nОбновляю поисковый индекс…")
        s = search.update_index(progress=lambda i, n: print(f"\r  документ {i + 1} из {n}", end="", flush=True))
        print(f"\r  добавлено {s['added']}, обновлено {s['updated']}, отрывков {s['chunks']}"
              + ("" if s["vectors"] else f" — только по словам: {s['note']}"))
        print("  Искать: python search.py \"запрос\" или страница /search в программе")
    if not args.ocr and any(r["вердикт"] in ("обычный скан", "тяжёлый скан", "текст повреждён")
                            for r in rows):
        print("\nЧасть изданий — сканы, текста у них пока нет."
              "\nЗапустите с --ocr, когда будет время на распознавание.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
