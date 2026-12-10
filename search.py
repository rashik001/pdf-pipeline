"""
Поиск по всем обработанным документам (M5) — по словам и по смыслу.

    python search.py index                 обновить индекс (только изменившееся)
    python search.py index --rebuild       собрать заново
    python search.py "двигатель внутреннего сгорания"
    python search.py "машина" --mode words  только по словам, без смысла

Как устроено — подробно в docs/ПОИСК.md. Коротко:

1. Каждая страница документа режется на отрывки по ~700 знаков по абзацам.
   Отрывок — то, что находится и показывается: у него есть документ и страница.
2. Поиск по словам — SQLite FTS5 (встроен в Python, ничего ставить не нужно)
   по **леммам**: «машину», «машины», «машинами» превращаются в «машина» и до
   индекса, и в запросе. Без этого русский поиск теряет большую часть совпадений.
3. Поиск по смыслу — каждый отрывок превращается в вектор моделью-эмбеддером,
   запрос тоже; ближайшие векторы — отрывки «про то же самое», даже если слова
   другие («машина» находит «автомобиль», «легковой транспорт»). Модель
   работает локально на процессоре, данные никуда не уходят. Если пакет
   fastembed не установлен — поиск остаётся только по словам и честно это пишет.
4. Два списка сводятся в один методом RRF (Reciprocal Rank Fusion): отрывок,
   высоко стоящий в обоих, поднимается выше всех. Простой и устойчивый способ,
   не требующий подбирать веса.

Индекс — один файл data/index.sqlite. Обновляется добавлением: документ
переиндексируется, только если его document.json изменился.
"""

from __future__ import annotations

import argparse
import functools
import html
import json
import os
import re
import sqlite3
import sys
import threading
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent
OUT = BASE / "data" / "out"
DB_PATH = BASE / "data" / "index.sqlite"
MODELS_DIR = BASE / "data" / "models"

CHUNK_CHARS = 700
RRF_K = 60
CANDIDATES = 100

# Модель по умолчанию выбрана сравнением на русском тестовом наборе
# (docs/ПОИСК.md, раздел «Какая модель»). Меняется переменной окружения.
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
MODEL_NAME = os.environ.get("PDF_PIPELINE_EMBED_MODEL", DEFAULT_MODEL)

_WORD = re.compile(r"[А-Яа-яЁёA-Za-z0-9]+")
_LOCK = threading.Lock()


# ------------------------------------------------------------------ леммы

@functools.lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    w = word.lower().replace("ё", "е")
    if re.search(r"[а-я]", w):
        import core
        return core._get_morph().parse(w)[0].normal_form.replace("ё", "е")
    return w


def lemmas(text: str) -> list[str]:
    return [lemma(w) for w in _WORD.findall(text)]


# ------------------------------------------------------------------ отрывки

def split_chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """По абзацам; абзац длиннее size режется по предложениям."""
    paras = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= size * 1.5:
            paras.append(para)
            continue
        cur = ""
        for sent in re.split(r"(?<=[.!?…])\s+", para):
            if cur and len(cur) + len(sent) > size:
                paras.append(cur)
                cur = ""
            cur = (cur + " " + sent).strip()
        if cur:
            paras.append(cur)
    out, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > size:
            out.append(cur)
            cur = ""
        cur = (cur + "\n\n" + p).strip()
    if cur:
        out.append(cur)
    return out


def _plain(md: str) -> str:
    """Отрывок для поиска и показа — без разметки Markdown и служебных вставок."""
    import core
    return core.strip_markup(md)


# ------------------------------------------------------------------ эмбеддер

class Embedder:
    """Локальная модель через fastembed (ONNX, без PyTorch). Грузится один раз, лениво."""

    def __init__(self, name: str = MODEL_NAME):
        self.name = name
        self._model = None
        self.error = None

    @property
    def available(self) -> bool:
        if self._model is not None:
            return True
        if self.error:
            return False
        try:
            from fastembed import TextEmbedding
            _register_custom_models()
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(self.name, cache_dir=str(MODELS_DIR))
            return True
        except ImportError:
            self.error = "не установлен пакет fastembed (pip install fastembed) — поиск только по словам"
        except Exception as e:
            self.error = f"модель {self.name} не загрузилась: {type(e).__name__}: {e}"
        return False

    def _prefix(self, kind: str) -> str:
        # модели семейства e5 обучены с подсказками «query:» / «passage:»
        return f"{kind}: " if "e5" in self.name.lower() else ""

    def passages(self, texts: list[str]) -> np.ndarray:
        vecs = list(self._model.embed([self._prefix("passage") + t for t in texts], batch_size=32))
        return _normalize(np.array(vecs, dtype=np.float32))

    def query(self, text: str) -> np.ndarray:
        vec = next(iter(self._model.embed([self._prefix("query") + text])))
        return _normalize(np.array([vec], dtype=np.float32))[0]


# Модели, которых нет во встроенном списке fastembed, но у которых в репозитории
# лежит готовый ONNX. multilingual-e5-small — лучшая по русскому тестовому набору
# при размере ~470 МБ (сравнение — docs/ПОИСК.md).
_CUSTOM = {
    "intfloat/multilingual-e5-small": {"dim": 384, "model_file": "onnx/model.onnx",
                                       "additional_files": ["onnx/sentencepiece.bpe.model"]},
}


def _register_custom_models() -> None:
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType
    known = {m["model"] for m in TextEmbedding.list_supported_models()}
    for name, spec in _CUSTOM.items():
        if name in known:
            continue
        TextEmbedding.add_custom_model(model=name, pooling=PoolingType.MEAN, normalization=True,
                                       sources=ModelSource(hf=name), dim=spec["dim"],
                                       model_file=spec["model_file"],
                                       additional_files=spec.get("additional_files", []))


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


_EMBEDDER: Embedder | None = None


def embedder() -> Embedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = Embedder()
    return _EMBEDDER


# ------------------------------------------------------------------ индекс

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS docs(
    doc_id TEXT PRIMARY KEY, title TEXT, author TEXT, year TEXT, pages INTEGER,
    source_url TEXT, landing_url TEXT, ocr INTEGER, filename TEXT, mtime REAL);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY, doc_id TEXT, page INTEGER, text TEXT, vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(lemmas, tokenize='unicode61 remove_diacritics 2');
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


def _doc_row(doc: dict, mtime: float) -> tuple:
    src, bib = doc.get("source") or {}, doc.get("bibliographic") or {}
    return (doc["doc_id"], bib.get("title") or src.get("filename") or doc["doc_id"], bib.get("author"),
            str(bib["year"]) if bib.get("year") else None, (doc.get("stats") or {}).get("pages"),
            src.get("source_url"), src.get("landing_url"), int(bool((doc.get("pipeline") or {}).get("ocr"))),
            src.get("filename"), mtime)


def update_index(rebuild: bool = False, progress=None, *, include_vectors: bool = True) -> dict:
    """
    Добавляет новые и изменившиеся документы, убирает удалённые. Векторы
    считаются, только если доступна модель; если модель другая, чем у
    существующего индекса, векторы пересчитываются целиком — иначе векторы
    разных моделей смешались бы и сравнение потеряло смысл.
    """
    with _LOCK:
        con = connect()
        emb = embedder()
        use_vec = include_vectors and emb.available
        old_model = (con.execute("SELECT value FROM meta WHERE key='model'").fetchone() or [None])[0]
        if rebuild:
            con.executescript("DELETE FROM docs; DELETE FROM chunks; DELETE FROM chunks_fts;")
        if use_vec and old_model and old_model != emb.name:
            rebuild_vecs = True
        else:
            rebuild_vecs = False

        known = {r[0]: r[1] for r in con.execute("SELECT doc_id, mtime FROM docs")}
        present = {}
        for f in sorted(OUT.glob("*/document.json")) if OUT.is_dir() else []:
            present[f.parent.name] = f
        stats = {"added": 0, "updated": 0, "removed": 0, "chunks": 0, "vectors": use_vec,
                 "model": emb.name if use_vec else None, "note": emb.error}

        for doc_id in set(known) - set(present):
            _drop(con, doc_id)
            stats["removed"] += 1

        todo = [(d, f) for d, f in present.items() if known.get(d) != f.stat().st_mtime]
        for i, (doc_id, f) in enumerate(todo):
            if progress:
                progress(i, len(todo))
            doc = json.loads(f.read_text(encoding="utf-8"))
            if doc_id in known:
                _drop(con, doc_id)
                stats["updated"] += 1
            else:
                stats["added"] += 1
            rows = []
            for p in doc.get("pages") or []:
                text = _plain(p.get("text") or "")
                for ch in split_chunks(text):
                    if len(ch) >= 20:
                        rows.append((p["page"], ch))
            title = _doc_row(doc, 0)[1]
            vecs = emb.passages([_with_context(title, t) for _, t in rows]) if (use_vec and rows) else None
            con.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?)", _doc_row(doc, f.stat().st_mtime))
            for j, (page, ch) in enumerate(rows):
                blob = vecs[j].astype(np.float16).tobytes() if vecs is not None else None
                cur = con.execute("INSERT INTO chunks(doc_id, page, text, vec) VALUES (?,?,?,?)",
                                  (doc_id, page, ch, blob))
                con.execute("INSERT INTO chunks_fts(rowid, lemmas) VALUES (?,?)",
                            (cur.lastrowid, " ".join(lemmas(ch))))
            stats["chunks"] += len(rows)
            con.commit()

        if use_vec:
            missing = con.execute("SELECT c.id, d.title, c.text FROM chunks c JOIN docs d USING(doc_id)"
                                  + ("" if rebuild_vecs else " WHERE c.vec IS NULL")).fetchall()
            missing = [(cid, _with_context(title, t)) for cid, title, t in missing]
            for k in range(0, len(missing), 256):
                part = missing[k:k + 256]
                vecs = emb.passages([t for _, t in part])
                con.executemany("UPDATE chunks SET vec=? WHERE id=?",
                                [(v.astype(np.float16).tobytes(), cid) for (cid, _), v in zip(part, vecs)])
            con.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (emb.name,))
        con.commit()
        _VEC_CACHE.clear()
        con.close()
        return stats


def _with_context(title: str, chunk: str) -> str:
    """
    Отрывок векторизуется вместе с названием своего документа. Без этого
    модель видит кусок без темы: отрывок «паровая машина приводит в движение…»
    из статьи про паровоз ближе к запросу «машина», чем отрывок про кузов из
    статьи «Автомобиль», где самого слова «машина» нет. С названием отрывок
    несёт тему всего документа. Показывается и ищется по словам — сам отрывок.
    """
    return f"{title}\n{chunk}" if title else chunk


def _drop(con, doc_id: str) -> None:
    ids = [r[0] for r in con.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
    con.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in ids])
    con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
    con.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))


# ------------------------------------------------------------------ поиск

_VEC_CACHE: dict = {}


def _vectors(con) -> tuple[np.ndarray, np.ndarray]:
    """Все векторы в памяти: сотни книг — это десятки мегабайт, перебор быстрее любой базы."""
    if "m" not in _VEC_CACHE:
        rows = con.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL").fetchall()
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r[1], dtype=np.float16) for r in rows]).astype(np.float32)
        _VEC_CACHE["m"] = (ids, mat)
    return _VEC_CACHE["m"]


def _fts_query(q: str) -> str | None:
    terms = [t for t in dict.fromkeys(lemmas(q)) if len(t) > 1 or t.isdigit()]
    return " OR ".join(f'"{t}"' for t in terms) if terms else None


def search(q: str, limit: int = 10, mode: str = "smart") -> dict:
    """
    mode: «smart» — слова + смысл (если модель есть), «words» — только слова,
    «meaning» — только смысл. Возвращает отрывки, лучшие сверху.
    """
    q = (q or "").strip()
    out = {"query": q, "mode": mode, "results": [], "note": None}
    if not q:
        return out
    con = connect()
    try:
        ranks: dict[int, dict] = {}
        fq = _fts_query(q)
        if mode in ("smart", "words") and fq:
            rows = con.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                               (fq, CANDIDATES)).fetchall()
            for r, (cid,) in enumerate(rows):
                ranks.setdefault(cid, {})["words"] = r
        emb = embedder()
        if mode in ("smart", "meaning"):
            if emb.available:
                ids, mat = _vectors(con)
                if len(ids):
                    sims = mat @ emb.query(q)
                    top = np.argsort(-sims)[:CANDIDATES]
                    for r, i in enumerate(top):
                        ranks.setdefault(int(ids[i]), {})["meaning"] = r
                        ranks[int(ids[i])]["sim"] = float(sims[i])
            else:
                out["note"] = emb.error
        scored = sorted(ranks.items(), key=lambda kv: -sum(1 / (RRF_K + v) for k, v in kv[1].items() if k != "sim"))
        terms = set(lemmas(q))
        for cid, info in scored[:limit]:
            row = con.execute("SELECT c.doc_id, c.page, c.text, d.title, d.author, d.year, d.source_url, "
                              "d.landing_url, d.ocr FROM chunks c JOIN docs d USING(doc_id) WHERE c.id=?",
                              (cid,)).fetchone()
            if not row:
                continue
            doc_id, page, text, title, author, year, src, landing, is_ocr = row
            why = [k for k in ("words", "meaning") if k in info]
            out["results"].append({
                "doc_id": doc_id, "page": page, "title": title, "author": author, "year": year,
                "text": text, "snippet_html": snippet_html(text, terms),
                "found_by": why, "similarity": round(info["sim"], 3) if "sim" in info else None,
                "source_url": src, "landing_url": landing, "ocr": bool(is_ocr),
                "original": f"{src}#page={page}" if src else landing,
                "citation": citation(title, author, year, page, src, landing, bool(is_ocr)),
            })
        return out
    finally:
        con.close()


def citation(title, author, year, page, src, landing, is_ocr) -> str:
    who = ", ".join(x for x in [author, f"«{title}»", str(year) if year else None] if x)
    orig = f"{src}#page={page}" if src else landing
    s = f"{who}, с. {page}." + (f" Оригинал: {orig}" if orig else "")
    return s + (" Текст распознан автоматически — сверяйте с оригиналом." if is_ocr else "")


def snippet_html(text: str, terms: set[str], width: int = 320) -> str:
    """Кусок отрывка вокруг первого совпадения, совпавшие слова — в <mark>. Всё экранировано."""
    words = list(_WORD.finditer(text))
    hits = [m for m in words if lemma(m.group(0)) in terms]
    start = max(0, hits[0].start() - width // 3) if hits else 0
    end = min(len(text), start + width)
    if start:
        start = text.find(" ", start) + 1 or start
    piece = text[start:end]
    res, last = [], 0
    for m in _WORD.finditer(piece):
        if lemma(m.group(0)) in terms:
            res.append(html.escape(piece[last:m.start()]))
            res.append(f"<mark>{html.escape(m.group(0))}</mark>")
            last = m.end()
    res.append(html.escape(piece[last:]))
    return ("…" if start else "") + "".join(res) + ("…" if end < len(text) else "")


def get_page(doc_id: str, page: int) -> dict | None:
    """Полный текст одной страницы документа — для ИИ-клиента, который хочет прочитать всё вокруг отрывка."""
    f = OUT / doc_id / "document.json"
    if not re.fullmatch(r"[0-9a-f]{16}", doc_id) or not f.is_file():
        return None
    doc = json.loads(f.read_text(encoding="utf-8"))
    for p in doc.get("pages") or []:
        if p.get("page") == page:
            _, title, author, year, _, src, landing, is_ocr, _, _ = _doc_row(doc, 0)
            return {"doc_id": doc_id, "page": page, "title": title, "text": _plain(p.get("text") or ""),
                    "pages_total": len(doc.get("pages") or []),
                    "citation": citation(title, author, year, page, src, landing, bool(is_ocr))}
    return None


def list_documents() -> list[dict]:
    con = connect()
    try:
        return [{"doc_id": r[0], "title": r[1], "author": r[2], "year": r[3], "pages": r[4], "source_url": r[5]}
                for r in con.execute("SELECT doc_id, title, author, year, pages, source_url FROM docs ORDER BY title")]
    finally:
        con.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Поиск по обработанным документам")
    ap.add_argument("query", nargs="?", help="запрос или слово index")
    ap.add_argument("--rebuild", action="store_true", help="с index: собрать заново")
    ap.add_argument("--mode", default="smart", choices=["smart", "words", "meaning"])
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    if not a.query:
        ap.print_help()
        return 1
    if a.query == "index":
        s = update_index(a.rebuild, progress=lambda i, n: print(f"\r  документ {i + 1} из {n}", end="", flush=True))
        print(f"\nДобавлено {s['added']}, обновлено {s['updated']}, убрано {s['removed']}, отрывков {s['chunks']}.")
        print(f"Смысловой поиск: {'да, модель ' + s['model'] if s['vectors'] else 'нет — ' + str(s['note'])}")
        return 0
    update_index(include_vectors=a.mode != "words")
    r = search(a.query, a.n, a.mode)
    if r["note"]:
        print(f"⚠ {r['note']}\n")
    for i, x in enumerate(r["results"], 1):
        how = " + ".join({"words": "по словам", "meaning": "по смыслу"}[k] for k in x["found_by"])
        snippet = re.sub(r"</?mark>", "**", html.unescape(x["snippet_html"]))
        print(f"{i}. {x['title']} — с. {x['page']}  [{how}]\n   {snippet}\n")
    if not r["results"]:
        print("Ничего не найдено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
