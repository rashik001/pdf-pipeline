"""
Раздел сайта «для машин» (M6, статическая часть): из готовых data/out/<doc_id>
собирает папку, которую можно выложить на сайт как есть.

    python webout.py --base-url https://example.org/machine
    python webout.py --base-url https://example.org/machine --sources sources.csv
    python webout.py --base-url ... --out /путь/к/папке

Зачем так, а не одним book.html на книгу, — подробно в КАК_ИИ_ЧИТАЕТ_САЙТ.md.
Коротко:

- ИИ-поиск режет страницу на куски (по нескольку абзацев) и в ответ кладёт
  кусок вместе с адресом страницы. Ссылка на книгу в 200 страниц не ведёт
  никуда конкретно, поэтому каждая страница издания — свой адрес (p12.html).
- Кусок теряет шапку, меню и подвал: их вычищают как «обвязку». Поэтому
  подпись «откуда это» стоит внутри самого текста — в начале и в конце
  каждой страницы, обычными словами, со ссылкой на оригинал #page=N.
- Краулеры ИИ не выполняют JavaScript: здесь его нет совсем, всё — готовый HTML.
- Машинные метаданные дублируют подпись для тех, кто их читает: JSON-LD
  (Schema.org), citation_* (их понимают научные поисковики), canonical.

sources.csv — откуда взят каждый PDF, по строке на файл:

    файл;оригинал;страница_издания
    Каталог.pdf;https://example.org/files/catalog.pdf;https://example.org/books/catalog

«файл» — имя PDF или doc_id. Разделитель — точка с запятой или запятая.
Найденный адрес записывается в document.json (source.source_url,
source.landing_url) — поле для него было в схеме с самого начала.
Книга без адреса оригинала всё равно выкладывается, но программа об этом
говорит и в подписи так и пишет: «адрес оригинала не указан».
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import htmlout

BASE = Path(__file__).parent
OUT = BASE / "data" / "out"
SITE = BASE / "data" / "site"

# Издатель для подписи и разметки: --publisher, переменная окружения или
# rights.holder из document.json. Не указан — подпись обходится без него.
PUBLISHER = os.environ.get("PDF_PIPELINE_PUBLISHER") or os.environ.get("PDF_PIPELINE_RIGHTS_HOLDER") or ""
SITE_TITLE = "Документы в машиночитаемом виде"

# Кому явно разрешено. Строка «User-agent: *» и так пускает всех, но список
# нужен, когда этот файл вливают в общий robots.txt сайта, где кого-то из них
# могли закрыть раньше: тогда видно, какие именно имена открыть для раздела.
AI_AGENTS = [
    "GPTBot", "OAI-SearchBot", "ChatGPT-User",           # OpenAI
    "ClaudeBot", "Claude-SearchBot", "Claude-User",      # Anthropic
    "PerplexityBot", "Perplexity-User",                   # Perplexity
    "Google-Extended", "Applebot-Extended",              # Gemini, Apple
    "YandexBot", "Googlebot", "Bingbot",                   # обычные поисковики: на них опираются ИИ-ответы
]

_CYR = re.compile(r"[а-яё]", re.IGNORECASE)
_LAT = re.compile(r"[a-z]", re.IGNORECASE)

_CSS = """
:root { color-scheme: light dark; --bg:#fff; --fg:#1f1f1f; --dim:#6b6b6b; --line:#e2e2e2; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1b1b; --fg:#e6e6e6; --dim:#9a9a9a; --line:#333; } }
body { margin:0; background:var(--bg); color:var(--fg); font:18px/1.65 Georgia,"Times New Roman",serif; }
main { max-width:44rem; margin:0 auto; padding:2rem 1.2rem 4rem; }
h1 { font-size:1.4rem; line-height:1.3; }
.src { overflow-wrap:anywhere; color:var(--dim); font:14px/1.5 system-ui,sans-serif; border-left:3px solid var(--line); padding-left:.8em; }
.nav { font:14px/1.5 system-ui,sans-serif; display:flex; justify-content:space-between; margin:2rem 0 1rem; }
table { border-collapse:collapse; display:block; overflow-x:auto; font-size:.9em; }
th,td { border:1px solid var(--line); padding:.3em .6em; vertical-align:top; }
ol.pages { columns:6rem; font:14px/1.7 system-ui,sans-serif; }
"""


# ---------------------------------------------------------------- данные книги

def guess_language(text: str) -> str:
    """В document.json язык пока всегда «ru» — для разметки страницы считаем по буквам."""
    cyr, lat = len(_CYR.findall(text[:20000])), len(_LAT.findall(text[:20000]))
    return "en" if lat > cyr * 2 else "ru"


def load_sources(path: Path | None) -> dict[str, dict]:
    """Ключ — имя файла или doc_id (оба в нижнем регистре)."""
    if not path:
        return {}
    raw = path.read_text(encoding="utf-8-sig")
    delim = ";" if raw.count(";") >= raw.count(",") else ","
    rows = list(csv.reader(raw.splitlines(), delimiter=delim))
    out = {}
    for row in rows:
        row = [c.strip() for c in row]
        if len(row) < 2 or not row[0] or row[0].lower() in ("файл", "file", "filename"):
            continue
        out[row[0].lower()] = {"source_url": row[1] or None,
                               "landing_url": (row[2] if len(row) > 2 else "") or None}
    return out


def book_info(doc: dict, sources: dict[str, dict]) -> dict:
    """Всё, что нужно для подписи и разметки, в одном месте."""
    src = doc.get("source") or {}
    bib = doc.get("bibliographic") or {}
    found = sources.get(doc["doc_id"].lower()) or sources.get((src.get("filename") or "").lower()) or {}
    pages = [p for p in doc.get("pages") or [] if (p.get("text") or "").strip()]
    pipe = doc.get("pipeline") or {}
    return {
        "id": doc["doc_id"],
        "title": bib.get("title") or src.get("filename") or doc["doc_id"],
        "author": bib.get("author"),
        "year": bib.get("year"),
        "isbn": bib.get("isbn"),
        "publisher": PUBLISHER or (doc.get("rights") or {}).get("holder") or None,
        "source_url": found.get("source_url") or src.get("source_url"),
        "landing_url": found.get("landing_url") or src.get("landing_url"),
        "ocr": bool(pipe.get("ocr")),
        "page_total": (doc.get("stats") or {}).get("pages") or len(doc.get("pages") or []),
        "pages": pages,
        "toc": (doc.get("structure") or {}).get("toc") or [],
        "lang": guess_language(" ".join(p["text"] for p in pages[:30])),
        "updated": (pipe.get("processed_at") or "")[:10],
    }


def save_source(doc_dir: Path, doc: dict, info: dict) -> bool:
    """Адрес оригинала — в document.json, чтобы его знали и будущие API/MCP, а не только этот раздел."""
    src = doc.setdefault("source", {})
    if (src.get("source_url"), src.get("landing_url")) == (info["source_url"], info["landing_url"]):
        return False
    src["source_url"], src["landing_url"] = info["source_url"], info["landing_url"]
    (doc_dir / "document.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


# ------------------------------------------------------------------- подписи

def cite_line(info: dict, page: int | None) -> str:
    """
    Подпись обычными словами. Она — часть текста, а не подвал: кусок страницы,
    который ИИ вставит себе в ответ, должен сам говорить, откуда он.
    """
    who = ", ".join(x for x in [info["author"], f"«{info['title']}»", info["publisher"],
                                str(info["year"]) if info["year"] else None] if x)
    where = f", страница {page} (по PDF)" if page else ""
    orig = original_url(info, page)
    tail = f" Оригинал: {orig}" if orig else " Адрес оригинала не указан."
    return f"Источник: {who}{where}.{tail}"


def original_url(info: dict, page: int | None) -> str | None:
    """#page=N открывает PDF сразу на нужной странице в браузерах и большинстве читалок."""
    if not info["source_url"]:
        return info["landing_url"]
    return f"{info['source_url']}#page={page}" if page else info["source_url"]


def ocr_note(info: dict) -> str:
    return ("Текст получен автоматическим распознаванием скана и может содержать ошибки — "
            "цитируйте по оригиналу.") if info["ocr"] else ""


def _a(href: str | None, text: str) -> str:
    if not href:
        return html.escape(text)
    return f'<a href="{html.escape(href, quote=True)}">{html.escape(text)}</a>'


def _cite_html(info: dict, page: int | None) -> str:
    who = ", ".join(html.escape(x) for x in [info["author"], f"«{info['title']}»", info["publisher"],
                                              str(info["year"]) if info["year"] else None] if x)
    where = f", страница {page} (по PDF)" if page else ""
    orig = original_url(info, page)
    tail = f" Оригинал: {_a(orig, orig)}" if orig else " Адрес оригинала не указан."
    note = f" {html.escape(ocr_note(info))}" if info["ocr"] else ""
    return f'<p class="src">Источник: {who}{where}.{tail}{note}</p>'


# ------------------------------------------------------------------ разметка

def _jsonld(obj: dict) -> str:
    # «</» внутри строки закрыл бы <script> раньше времени
    return ('<script type="application/ld+json">'
            + json.dumps(obj, ensure_ascii=False).replace("</", "<\\/") + "</script>")


def book_jsonld(info: dict, url: str) -> dict:
    book = {"@type": "Book", "name": info["title"], "url": url, "inLanguage": info["lang"],
            "numberOfPages": info["page_total"]}
    if info["publisher"]:
        book["publisher"] = {"@type": "Organization", "name": info["publisher"]}
    if info["author"]:
        book["author"] = {"@type": "Person", "name": info["author"]}
    if info["year"]:
        book["datePublished"] = str(info["year"])
    if info["isbn"]:
        book["isbn"] = info["isbn"]
    if info["source_url"]:
        book["encoding"] = {"@type": "MediaObject", "contentUrl": info["source_url"],
                            "encodingFormat": "application/pdf"}
    if info["landing_url"]:
        book["sameAs"] = info["landing_url"]
    return book


def citation_meta(info: dict, page: int | None) -> str:
    """Теги citation_* (Highwire): их читают Google Scholar и научные агрегаторы."""
    tags = [("citation_title", info["title"]), ("citation_author", info["author"]),
            ("citation_publisher", info["publisher"]),
            ("citation_publication_date", str(info["year"]) if info["year"] else None),
            ("citation_isbn", info["isbn"]), ("citation_language", info["lang"]),
            ("citation_pdf_url", info["source_url"]),
            ("citation_firstpage", str(page) if page else None)]
    return "".join(f'<meta name="{k}" content="{html.escape(v, quote=True)}">' for k, v in tags if v)


def head(title: str, lang: str, canonical: str, description: str, extra: str = "") -> str:
    return (f'<!DOCTYPE html>\n<html lang="{lang}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title>"
            f'<meta name="description" content="{html.escape(description, quote=True)}">'
            f'<link rel="canonical" href="{html.escape(canonical, quote=True)}">'
            f"{extra}<style>{_CSS}</style></head><body><main>")


def snippet(text: str, n: int = 150) -> str:
    plain = " ".join(re.sub(r"[#*_|>`\[\]]", " ", text).split())
    return plain if len(plain) <= n else plain[:n].rsplit(" ", 1)[0] + "…"


# Через сколько знаков текста повторять короткую подпись. Кусок для поиска —
# обычно 500–1500 знаков; при 700 любой кусок захватит подпись целиком или
# хотя бы её начало с названием издания.
MARK_EVERY = 700


def _short_mark(info: dict, page: int) -> str:
    orig = original_url(info, page)
    tail = f" Оригинал: {_a(orig, orig)}" if orig else ""
    who = ", ".join(html.escape(x) for x in [f"«{info['title']}»", info["publisher"]] if x)
    return f'<p class="src">— {who}, с. {page}.{tail}</p>'


def body_with_marks(info: dict, text: str, page: int) -> str:
    """
    Длинная страница делится по абзацам на отрезки ~MARK_EVERY знаков, между
    ними — короткая подпись. Иначе кусок из середины страницы (между верхней
    и нижней подписью) попадает к ИИ без указания источника: на тестовой
    книге так было с 3 страницами из 208, а у монографий страницы вдвое длиннее.
    Абзац не разрезается, даже если он сам длиннее порога.
    """
    paras = [x for x in re.split(r"\n\s*\n", text) if x.strip()]
    groups, cur, size = [], [], 0
    for para in paras:
        if cur and size + len(para) > MARK_EVERY:
            groups.append(cur)
            cur, size = [], 0
        cur.append(para)
        size += len(para)
    if cur:
        groups.append(cur)
    return _short_mark(info, page).join(htmlout.markdown_to_body("\n\n".join(g)) for g in groups)


def page_html(info: dict, i: int, book_url: str) -> str:
    p = info["pages"][i]
    n = p["page"]
    url = f"{book_url}p{n}.html"
    title = f"{info['title']} — страница {n}" + (f" | {info['publisher']}" if info["publisher"] else "")
    extra = citation_meta(info, n)
    orig = original_url(info, n)
    if orig and info["source_url"]:
        extra += f'<link rel="alternate" type="application/pdf" href="{html.escape(orig, quote=True)}">'
    nav_prev = info["pages"][i - 1]["page"] if i > 0 else None
    nav_next = info["pages"][i + 1]["page"] if i + 1 < len(info["pages"]) else None
    if nav_prev:
        extra += f'<link rel="prev" href="p{nav_prev}.html">'
    if nav_next:
        extra += f'<link rel="next" href="p{nav_next}.html">'
    ld = {"@context": "https://schema.org", "@type": "WebPage", "name": title, "url": url,
          "inLanguage": info["lang"], "isPartOf": book_jsonld(info, book_url),
          "position": n, "isAccessibleForFree": True}
    if orig:
        ld["isBasedOn"] = orig
    extra += _jsonld(ld)

    body = body_with_marks(info, p["text"], n)
    nav = ('<nav class="nav">'
           + (f'<a href="p{nav_prev}.html" rel="prev">← стр. {nav_prev}</a>' if nav_prev else "<span></span>")
           + '<a href="./">все страницы издания</a>'
           + (f'<a href="p{nav_next}.html" rel="next">стр. {nav_next} →</a>' if nav_next else "<span></span>")
           + "</nav>")
    return (head(title, info["lang"], url, snippet(p["text"]), extra)
            + "<article>"
            + f"<h1>{html.escape(info['title'])} — страница {n}</h1>"
            + _cite_html(info, n)
            + body
            + _cite_html(info, n)
            + "</article>" + nav + "</main></body></html>\n")


def book_index_html(info: dict, book_url: str) -> str:
    title = info["title"] + (f" | {info['publisher']}" if info["publisher"] else "")
    extra = citation_meta(info, None) + _jsonld({"@context": "https://schema.org", **book_jsonld(info, book_url)})
    first = info["pages"][0]["text"] if info["pages"] else ""
    parts = [head(title, info["lang"], book_url, snippet(first), extra),
             f"<h1>{html.escape(info['title'])}</h1>", _cite_html(info, None)]
    links = []
    if info["source_url"]:
        links.append(_a(info["source_url"], "оригинал в PDF"))
    if info["landing_url"]:
        links.append(_a(info["landing_url"], "страница издания на сайте"))
    links += ['<a href="book.md">весь текст (Markdown)</a>', '<a href="book.txt">весь текст (TXT)</a>']
    parts.append("<p>" + " · ".join(links) + "</p>")
    known = {p["page"] for p in info["pages"]}
    if info["toc"]:
        parts.append("<h2>Оглавление</h2><ul>")
        for t in info["toc"]:
            label = html.escape(str(t.get("title") or ""))
            pg = t.get("page")
            parts.append(f'<li><a href="p{pg}.html">{label}</a> — стр. {pg}</li>' if pg in known
                         else f"<li>{label}</li>")
        parts.append("</ul>")
    parts.append("<h2>Страницы</h2><ol class=\"pages\">")
    parts += [f'<li value="{p["page"]}"><a href="p{p["page"]}.html">стр. {p["page"]}</a></li>'
              for p in info["pages"]]
    parts.append("</ol></main></body></html>\n")
    return "".join(parts)


def text_with_header(info: dict, body: str, markdown_head: bool) -> str:
    """book.md / book.txt для сайта: та же подпись первой строкой, текст — без изменений."""
    lines = [f"# {info['title']}" if markdown_head else info["title"], "", cite_line(info, None)]
    if info["ocr"]:
        lines.append(ocr_note(info))
    lines.append("Ссылка на страницу N оригинала: добавьте к адресу #page=N." if info["source_url"] else "")
    return "\n".join(lines).rstrip() + "\n\n" + body


# ---------------------------------------------------------------- весь раздел

def build(base_url: str, out: Path, sources: dict[str, dict]) -> dict:
    base_url = base_url.rstrip("/") + "/"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    books, urls, report = [], [], {"books": 0, "pages": 0, "no_source": [], "source_saved": 0}

    for doc_dir in sorted(OUT.iterdir()) if OUT.is_dir() else []:
        f = doc_dir / "document.json"
        if not f.is_file():
            continue
        doc = json.loads(f.read_text(encoding="utf-8"))
        info = book_info(doc, sources)
        if not info["pages"]:
            continue
        report["source_saved"] += save_source(doc_dir, doc, info)
        if not info["source_url"] and not info["landing_url"]:
            report["no_source"].append(f"{info['title']} ({info['id']})")

        book_url = f"{base_url}{info['id']}/"
        d = out / info["id"]
        d.mkdir()
        (d / "index.html").write_text(book_index_html(info, book_url), encoding="utf-8")
        for i, p in enumerate(info["pages"]):
            (d / f"p{p['page']}.html").write_text(page_html(info, i, book_url), encoding="utf-8")
            urls.append((f"{book_url}p{p['page']}.html", info["updated"]))
        for name, md_head in (("book.md", True), ("book.txt", False)):
            src = doc_dir / name
            if src.is_file():
                (d / name).write_text(text_with_header(info, src.read_text(encoding="utf-8"), md_head),
                                      encoding="utf-8")
        urls.append((book_url, info["updated"]))
        books.append(info)
        report["books"] += 1
        report["pages"] += len(info["pages"])

    write_root(out, base_url, books, urls)
    return report


def write_root(out: Path, base_url: str, books: list[dict], urls: list[tuple[str, str]]) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # llms.txt — по предложению llmstxt.org. Читают его пока в основном агенты и
    # инструменты разработчиков, а не поисковые краулеры (см. КАК_ИИ_ЧИТАЕТ_САЙТ.md),
    # но стоит он одну страницу текста.
    llms = [f"# {SITE_TITLE}" + (f" — {PUBLISHER}" if PUBLISHER else ""), "",
            "> Тексты, извлечённые из PDF-документов. У каждой страницы "
            "свой адрес и подпись с источником; при цитировании указывайте издание и страницу, "
            "ссылка на оригинал PDF есть в каждой странице.", "", "## Издания", ""]
    for b in books:
        meta = ", ".join(x for x in [b["author"], str(b["year"]) if b["year"] else None,
                                     f"{b['page_total']} с."] if x)
        orig = f"; оригинал: {b['source_url'] or b['landing_url']}" if (b["source_url"] or b["landing_url"]) else ""
        llms.append(f"- [{b['title']}]({base_url}{b['id']}/book.md): {meta}{orig}")
    (out / "llms.txt").write_text("\n".join(llms) + "\n", encoding="utf-8")

    rows = "".join(f'<li><a href="{b["id"]}/">{html.escape(b["title"])}</a>'
                   f'{" — " + html.escape(b["author"]) if b["author"] else ""}</li>' for b in books)
    (out / "index.html").write_text(
        head(SITE_TITLE + (f" | {PUBLISHER}" if PUBLISHER else ""), "ru", base_url,
             "Тексты PDF-документов постранично, с источником на каждой странице.")
        + f"<h1>{SITE_TITLE}</h1><p class=\"src\">" + (f"{html.escape(PUBLISHER)}. " if PUBLISHER else "")
        + "Каждая страница документа — отдельный адрес с подписью и ссылкой на оригинал. "
        + f'Список для ИИ-агентов: <a href="llms.txt">llms.txt</a>.</p><ul>{rows}</ul></main></body></html>\n',
        encoding="utf-8")

    sm = ['<?xml version="1.0" encoding="UTF-8"?>',
          '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
          f"<url><loc>{html.escape(base_url)}</loc><lastmod>{now}</lastmod></url>"]
    sm += [f"<url><loc>{html.escape(u)}</loc>" + (f"<lastmod>{d}</lastmod>" if d else "") + "</url>"
           for u, d in urls]
    sm.append("</urlset>")
    (out / "sitemap.xml").write_text("\n".join(sm) + "\n", encoding="utf-8")

    path = "/" + base_url.split("://", 1)[-1].split("/", 1)[-1] if "://" in base_url else "/"
    robots = ["# Фрагмент для общего robots.txt сайта: этот файл действует, только если",
              "# лежит в корне домена. Открывает раздел всем, включая ИИ-поиск и обучение.", ""]
    for a in AI_AGENTS:
        robots += [f"User-agent: {a}", f"Allow: {path}", ""]
    robots += ["User-agent: *", f"Allow: {path}", "", f"Sitemap: {base_url}sitemap.xml"]
    (out / "robots.txt").write_text("\n".join(robots) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Раздел сайта для машин из готовых data/out")
    ap.add_argument("--base-url", required=True, help="адрес, по которому раздел будет лежать на сайте")
    ap.add_argument("--sources", type=Path, help="CSV: файл;оригинал;страница_издания")
    ap.add_argument("--out", type=Path, default=SITE, help=f"куда собрать (по умолчанию {SITE})")
    ap.add_argument("--publisher", help="издатель/правообладатель для подписи на каждой странице")
    a = ap.parse_args()
    if a.publisher:
        globals()["PUBLISHER"] = a.publisher
    if a.sources and not a.sources.is_file():
        print(f"Нет файла {a.sources}", file=sys.stderr)
        return 1
    r = build(a.base_url, a.out, load_sources(a.sources))
    print(f"Собрано: изданий {r['books']}, страниц {r['pages']} → {a.out}")
    if r["source_saved"]:
        print(f"Адрес оригинала записан в document.json: {r['source_saved']}")
    if r["no_source"]:
        print(f"Без адреса оригинала ({len(r['no_source'])}) — ИИ сможет процитировать, "
              "но человек не дойдёт до PDF. Добавьте их в --sources:")
        for t in r["no_source"]:
            print(f"  · {t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
