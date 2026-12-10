"""
Локальный веб-интерфейс конвейера.
Запуск:  python app.py     затем открыть http://127.0.0.1:8000
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
import threading
import traceback
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

import core
import describe
import images
import ocr
import search

BASE = Path(__file__).parent
UPLOADS = BASE / "data" / "uploads"
OUT = BASE / "data" / "out"
_DOC_ID = re.compile(r"[0-9a-f]{16}")
for d in (UPLOADS, OUT):
    d.mkdir(parents=True, exist_ok=True)



def _code_stamp() -> str:
    """Отпечаток кода сервера: имена, размеры и время правки всех .py рядом с app.py."""
    h = hashlib.sha1()
    for f in sorted(BASE.glob("*.py")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()


# Страницы (templates, static) читаются с диска при каждом заходе, а код сервера —
# один раз при запуске. Если программу обновили и не перезапустили, новая страница
# зовёт адреса, которых старый сервер не знает: HTML выдаёт «Неизвестный формат»,
# настройки — «Not Found», кнопки картинок нет. Так и случилось у пользователя.
# Запоминаю отпечаток кода при старте; страница сверяет его через /api/health.
CODE_STAMP = _code_stamp()

app = FastAPI(title="Конвейер машиночитаемых изданий")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response

JOBS: dict[str, dict] = {}     # doc_id -> состояние распознавания

VERDICTS = {
    "TEXT": {"label": "Текстовый PDF", "tone": "ok",
             "next": "Текст извлечён, файлы готовы к скачиванию."},
    "TEXT_BROKEN": {"label": "Текст повреждён", "tone": "warn",
                    "next": "Текстовый слой есть, но нечитаемый. Распознаю заново."},
    "SCAN": {"label": "Обычный скан", "tone": "warn",
             "next": "Текстового слоя нет. Распознаю."},
    "SCAN_HARD": {"label": "Тяжёлый скан", "tone": "hard",
                  "next": "Плохое качество. Подбираю обработку под эту книгу."},
    "IMAGES_ONLY": {"label": "Только изображения", "tone": "warn",
                    "next": "Текстовых страниц нет — обложки, форзацы и иллюстрации. Распознавать нечего."},
    "ERROR": {"label": "Ошибка", "tone": "hard", "next": "Файл обработать не удалось."},
}


@app.get("/api/health")
def health():
    # stale — код на диске уже не тот, что работает в памяти: сервер надо перезапустить
    return {"ok": True, "stale": _code_stamp() != CODE_STAMP}


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "templates" / "index.html").read_text(encoding="utf-8")


@app.post("/api/process")
async def process(file: UploadFile = File(...)):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".pdf"):
        return JSONResponse({"error": "Нужен файл PDF"}, status_code=400)

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=UPLOADS, suffix=".pdf", delete=False) as f:
            tmp = Path(f.name)
            shutil.copyfileobj(file.file, f)

        tri = core.triage(tmp, original_name=filename)
        doc_id = tri["sha256"][:16]
        stored = UPLOADS / f"{doc_id}.pdf"
        tmp.replace(stored)

        info = VERDICTS.get(tri["verdict"], VERDICTS["ERROR"])
        # способ обработки программа выбирает сама, пользователь ничего не выбирает:
        # обычный скан — один проход (M2), тяжёлый или битый текстовый слой — с подбором (M3)
        heavy = tri["verdict"] in ("SCAN_HARD", "TEXT_BROKEN")
        will_ocr = tri["verdict"] in ("SCAN", "SCAN_HARD", "TEXT_BROKEN") and bool(tri.get("content_pages"))

        result = {
            "doc_id": doc_id,
            "verdict": tri["verdict"],
            "label": info["label"],
            "tone": info["tone"],
            "next": info["next"],
            "reason": tri.get("reason", ""),
            "filename": tri["filename"],
            "title": tri.get("title"),
            "pages": tri.get("pages"),
            "size_mb": tri.get("size_mb"),
            "text_ratio": tri.get("text_ratio"),
            "dpi": tri.get("dpi"),
            "midtone": tri.get("midtone"),
            "sample": (tri.get("sample") or "")[:300],
            "extracted": False,
            "content_pages": tri.get("content_pages"),
            "skipped_pages": tri.get("skipped_pages"),
            "ocr_started": False,
            "method": None,
        }

        d = OUT / doc_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "triage.json").write_text(
            json.dumps(tri, ensure_ascii=False, indent=2), encoding="utf-8")

        if tri["verdict"] == "TEXT":
            rec = core.extract_text(stored, d, tri)
            result["extracted"] = True
            result["method"] = "M1"
            result["stats"] = rec["stats"]
            result["review"] = rec.get("review")
            result["html"] = bool(rec.get("html"))
            result["images"] = (rec.get("images") or {}).get("count", 0)
            result["next"] = (
                f"Извлечено {rec['stats']['chars']:,} символов "
                f"с {rec['stats']['pages']} страниц."
            ).replace(",", " ")
        elif will_ocr:
            result["ocr_started"] = True
            result["method"] = "M3" if heavy else "M2"
            result["next"] = (
                "Текстового слоя нет — запускаю распознавание с подбором обработки."
                if heavy else "Текстового слоя нет — запускаю распознавание."
            )
            JOBS[doc_id] = {"state": "work", "msg": "запускаю", "done": 0, "total": 0}
            threading.Thread(target=_run_ocr, args=(doc_id, heavy), daemon=True).start()

        return result
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@app.get("/api/ocr-ready")
def ocr_ready():
    ok, why = ocr.tesseract_available()
    return {"ok": ok, "why": why}


def _run_ocr(doc_id: str, heavy: bool):
    job = JOBS[doc_id]
    try:
        tri = json.loads((OUT / doc_id / "triage.json").read_text(encoding="utf-8"))
        pdf = UPLOADS / f"{doc_id}.pdf"

        def progress(msg, done, total):
            job.update(state="work", msg=msg, done=done, total=total)

        rec = ocr.ocr_document(pdf, OUT / doc_id, tri, heavy=heavy, progress=progress)
        job.update(state="done", msg="готово", done=job.get("total", 0),
                   stats=rec["stats"], review=rec.get("review"), pipeline={
                       "preset_label": rec["pipeline"]["preset_label"],
                       "calibration": rec["pipeline"]["calibration"],
                       "searchable_pdf": rec["pipeline"]["searchable_pdf"],
                   }, images=(rec.get("images") or {}).get("count", 0))
    except Exception as e:
        traceback.print_exc()
        job.update(state="error", msg=f"{type(e).__name__}: {e}")


@app.post("/api/ocr/{doc_id}")
def start_ocr(doc_id: str, heavy: bool = True):
    if not _DOC_ID.fullmatch(doc_id):
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    if not (OUT / doc_id / "triage.json").is_file():
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    job = JOBS.get(doc_id)
    if job and job.get("state") == "work":
        return job
    JOBS[doc_id] = {"state": "work", "msg": "запускаю", "done": 0, "total": 0}
    threading.Thread(target=_run_ocr, args=(doc_id, heavy), daemon=True).start()
    return JOBS[doc_id]


@app.get("/api/ocr/{doc_id}")
def ocr_status(doc_id: str):
    return JOBS.get(doc_id, {"state": "idle"})


HISTORY_LIMIT = 40

# Список читается интерфейсом раз в пару секунд, а document.json у толстой книги
# весит под мегабайт. Разбирать их все каждый раз незачем: помню ответ по метке
# времени файла, и перечитываю только изменившиеся.
_DOC_FLAGS: dict[str, tuple[float, int, dict]] = {}


@app.get("/settings", response_class=HTMLResponse)
def settings_page():
    return (BASE / "templates" / "settings.html").read_text(encoding="utf-8")


@app.get("/api/settings")
def get_settings():
    return describe.public_settings()


@app.post("/api/settings")
async def put_settings(request: Request):
    describe.save_settings(await request.json())
    return describe.public_settings()


@app.post("/api/settings/test")
def test_settings():
    return describe.test_connection()


DESC_JOBS: dict[str, dict] = {}


def _run_describe(doc_id: str):
    d = OUT / doc_id
    job = DESC_JOBS[doc_id]
    try:
        rec = json.loads((d / "images.json").read_text(encoding="utf-8"))
        rec["describe"] = describe.describe_items(d, rec, progress=lambda n, t: job.update(done=n, total=t))
        images.write_record(d, rec)
        job.update(state="done", result=rec["describe"])
    except Exception as e:
        job.update(state="error", error=f"{type(e).__name__}: {e}")


@app.post("/api/describe/{doc_id}")
def start_describe(doc_id: str):
    if not _DOC_ID.fullmatch(doc_id):
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    if not (OUT / doc_id / "images.json").is_file():
        return JSONResponse({"error": "У этой книги нет перечня картинок"}, status_code=404)
    if not describe.is_configured():
        return JSONResponse({"error": "ИИ не подключён: откройте «Настройки»"}, status_code=400)
    if DESC_JOBS.get(doc_id, {}).get("state") == "running":
        return DESC_JOBS[doc_id]
    DESC_JOBS[doc_id] = {"state": "running", "done": 0, "total": 0}
    threading.Thread(target=_run_describe, args=(doc_id,), daemon=True).start()
    return DESC_JOBS[doc_id]


@app.get("/api/describe/{doc_id}")
def describe_status(doc_id: str):
    return DESC_JOBS.get(doc_id, {"state": "idle"})


@app.get("/api/history")
def history():
    items = []
    # Папок может быть много, а отдаём сорок — беру только отметку времени,
    # читаю содержимое лишь у тех, что попадут в ответ. Сортирую по тому же
    # файлу, чью дату показываю в колонке «Добавлено»: раньше порядок считался
    # по времени папки, а дата бралась из triage.json, и после повторного
    # прогона список шёл не в том порядке, что показанные в нём даты.
    dated = []
    for d in OUT.iterdir():
        f = d / "triage.json"
        try:
            dated.append((f.stat().st_mtime, d, f))
        except OSError:
            continue
    dated.sort(key=lambda x: x[0], reverse=True)

    for mtime, d, f in dated[:HISTORY_LIMIT]:
        tri = json.loads(f.read_text(encoding="utf-8"))
        info = VERDICTS.get(tri.get("verdict"), VERDICTS["ERROR"])
        flags = _doc_flags(d)
        items.append({
            "doc_id": d.name,
            "filename": tri.get("filename"),
            "title": flags["title"] or tri.get("title"),
            "pages": tri.get("pages"),
            "verdict": tri.get("verdict"),
            "label": info["label"],
            "tone": info["tone"],
            "extracted": (d / "book.txt").is_file(),
            "ocr": flags["ocr"],
            "html": (d / "book.html").is_file(),
            "images": flags["images"],
            "images_checked": flags.get("images_checked", False),
            "pdf": (d / "book_searchable.pdf").is_file(),
            "needs_review": flags["needs_review"],
            "review_tier": flags["review_tier"],
            "conf": flags["conf"],
            "conf_kind": flags["conf_kind"],
            "added_at": datetime.fromtimestamp(mtime).strftime("%d.%m.%Y %H:%M"),
        })
    return {"items": items}


def _doc_flags(d: Path) -> dict:
    """ocr / review / название из document.json — читается один раз и кешируется по метке файла."""
    empty = {"ocr": False, "needs_review": False, "review_tier": "чисто", "title": None,
             "images": 0, "conf": None, "conf_kind": None}
    f = d / "document.json"
    try:
        st = f.stat()
    except OSError:
        return empty
    # перечень картинок images.json может переписываться отдельно от document.json
    # (повторное извлечение), и тогда счётчик в document.json устаревает: в списке
    # висела кнопка «картинки 9», а архив отвечал «картинок нет». Верю перечню.
    img = d / "images.json"
    img_mtime = img.stat().st_mtime if img.is_file() else None
    cached = _DOC_FLAGS.get(d.name)
    if cached and cached[0] == (st.st_mtime, img_mtime) and cached[1] == st.st_size:
        return cached[2]
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
        review = doc.get("review") or {}
        stats = doc.get("stats") or {}
        conf, conf_kind = stats.get("mean_conf"), "распознавание"
        if conf is None:
            dic = stats.get("dict_check") or {}
            conf, conf_kind = dic.get("rate"), "словарь"
        flags = {
            "ocr": bool((doc.get("pipeline") or {}).get("ocr")),
            "needs_review": bool(review.get("needs_review")),
            "review_tier": review.get("tier") or "чисто",
            "title": (doc.get("bibliographic") or {}).get("title"),
            "images": (doc.get("images") or {}).get("count", 0),
            "images_checked": img_mtime is not None,
            "conf": conf,
            "conf_kind": conf_kind if conf is not None else None,
        }
        if img_mtime is not None:
            flags["images"] = json.loads(img.read_text(encoding="utf-8")).get("count", 0)
    except Exception:
        flags = empty
    _DOC_FLAGS[d.name] = ((st.st_mtime, img_mtime), st.st_size, flags)
    return flags


def _download_images(doc_id: str):
    """Все картинки книги одним архивом; внутри — перечень со страницами (картинки.md)."""
    d = OUT / doc_id
    if not (d / "images").is_dir():
        return JSONResponse({"error": "В этой книге картинок нет"}, status_code=404)
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w") as z:
        for f in sorted((d / "images").iterdir()):
            z.write(f, f"картинки/{f.name}", compress_type=zipfile.ZIP_STORED)
        if (d / "images.md").is_file():
            z.write(d / "images.md", "картинки/картинки.md", compress_type=zipfile.ZIP_DEFLATED)
    return FileResponse(tmp.name, filename=f"{doc_id}_картинки.zip", media_type="application/zip",
                        background=BackgroundTask(os.unlink, tmp.name))


# --- поиск по всем документам: страница для людей и API для программ и ИИ ---




@app.get("/search", response_class=HTMLResponse)
def search_page():
    return (BASE / "templates" / "search.html").read_text(encoding="utf-8")


@app.get("/api/search")
def api_search(q: str = "", mode: str = "smart", limit: int = 20):
    """
    Индекс обновляется здесь же, перед поиском: проверка «что изменилось» —
    это сравнение времени правки файлов, на неизменном корпусе она мгновенна.
    Новая книга векторизуется при первом поиске после её обработки.
    """
    if mode not in ("smart", "words", "meaning"):
        mode = "smart"
    search.update_index(include_vectors=mode != "words")
    r = search.search(q, max(1, min(limit, 50)), mode)
    for x in r["results"]:
        x["local_pdf"] = f"/file/{x['doc_id']}#page={x['page']}"
    return r


@app.get("/api/page/{doc_id}/{page}")
def api_page(doc_id: str, page: int):
    r = search.get_page(doc_id, page)
    return r if r else JSONResponse({"error": "Нет такой страницы"}, status_code=404)


@app.get("/api/index")
def api_index():
    docs = search.list_documents()
    emb = search.embedder()
    return {"documents": len(docs), "smart": emb.available, "model": emb.name if emb.available else None,
            "note": emb.error}


@app.get("/file/{doc_id}")
def original_pdf(doc_id: str):
    """Исходный PDF — открывается в браузере сразу на нужной странице (#page=N)."""
    path = UPLOADS / f"{doc_id}.pdf"
    if not _DOC_ID.fullmatch(doc_id) or not path.is_file():
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{doc_id}.pdf"'})


@app.get("/download/{doc_id}/{fmt}")
def download(doc_id: str, fmt: str):
    if not _DOC_ID.fullmatch(doc_id):
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    names = {"txt": "book.txt", "md": "book.md", "json": "document.json", "triage": "triage.json",
             "pdf": "book_searchable.pdf", "review": "review.md", "html": "book.html"}
    if fmt == "images":
        return _download_images(doc_id)
    if fmt not in names:
        return JSONResponse({"error": "Неизвестный формат"}, status_code=400)
    path = OUT / doc_id / names[fmt]
    if not path.is_file():
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    return FileResponse(path, filename=f"{doc_id}_{names[fmt]}", media_type="application/octet-stream")


if __name__ == "__main__":
    print("\n  Конвейер запущен:  http://127.0.0.1:8000\n  Остановить: Ctrl+C\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
