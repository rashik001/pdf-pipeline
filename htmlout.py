"""
Книга в формате HTML — один самодостаточный файл: открывается двойным щелчком
в любом браузере, без интернета и без соседних файлов.

Делается из book.md, то есть из того же текста, что и остальные форматы, —
отдельного «второго» текста здесь нет.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

_PAGE_MARK = re.compile(r"<!--\s*страница\s+(\d+)\s*-->")
_ANY_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SAFE_TAG = re.compile(r"&lt;(/?)(u|sup|sub|b|i|em|strong)&gt;", re.IGNORECASE)

_PAGE_TOKEN = "QQPAGEMARK{}QQ"
_BR_TOKEN = "QQLINEBREAKQQ"

_CSS = """
:root { color-scheme: light dark; --bg:#fff; --fg:#1f1f1f; --dim:#7a7a7a; --line:#e2e2e2; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1b1b; --fg:#e6e6e6; --dim:#8c8c8c; --line:#333; } }
body { margin:0; background:var(--bg); color:var(--fg);
       font:18px/1.65 Georgia,"Times New Roman",serif; }
main { max-width:44rem; margin:0 auto; padding:2rem 1.2rem 5rem; }
h1,h2,h3,h4 { line-height:1.3; margin:1.8em 0 .6em; }
p { margin:.9em 0; }
table { border-collapse:collapse; margin:1.2em 0; font-size:.9em; display:block; overflow-x:auto; }
th,td { border:1px solid var(--line); padding:.35em .7em; vertical-align:top; }
.page { display:block; margin:2.2em 0 .4em; padding-top:.5em; border-top:1px solid var(--line);
        color:var(--dim); font:13px/1 system-ui,sans-serif; text-align:right; }
.page a, p a { overflow-wrap:anywhere; }
.title { color:var(--dim); font:14px/1.4 system-ui,sans-serif; margin-bottom:2rem; }
"""


def markdown_to_body(md: str) -> str:
    """
    Только тело страницы, без <html>/<head>: общее для book.html и для раздела
    сайта «для машин» (webout.py).

    Весь текст экранируется до разметки: в PDF может лежать что угодно, в том
    числе <script>, и HTML-файл нельзя превращать в исполняемый.
    Остаются только две наши конструкции — отметка страницы и перенос строки.
    Ссылки из текста книги остаются только http(s) и mailto: адрес вида
    javascript: из PDF не должен стать кликабельным.
    """
    md = _PAGE_MARK.sub(lambda m: f"\n\n{_PAGE_TOKEN.format(m.group(1))}\n\n", md)
    md = _ANY_COMMENT.sub("", md)
    md = _BR.sub(_BR_TOKEN, md)
    md = html.escape(md, quote=False)

    body = markdown.markdown(md, extensions=["tables", "sane_lists"])
    body = re.sub(r"QQPAGEMARK(\d+)QQ",
                  lambda m: f'<span class="page" id="p{m.group(1)}">страница {m.group(1)}</span>', body)
    body = body.replace(_BR_TOKEN, "<br>")
    # отметка страницы, попавшая в <p>…</p>, должна стоять отдельно
    body = re.sub(r'<p>(<span class="page"[^>]*>[^<]*</span>)</p>', r"\1", body)
    body = re.sub(r'href="(?!https?:|mailto:|#)[^"]*"', 'href="#"', body, flags=re.IGNORECASE)
    # Разметчик PDF вставляет в текст простые теги: <u> вокруг ссылок, <sup> у
    # степеней и сносок. После экранирования они печатались буквами
    # («<u>Фердинанд Порше</u>», «см<sup>3</sup>»). Возвращаем только эти теги
    # и только без атрибутов — <script>, <img onerror=…> и всё прочее
    # остаются текстом.
    body = _SAFE_TAG.sub(lambda m: f"<{m.group(1)}{m.group(2).lower()}>", body)
    return body


def markdown_to_html(md: str, title: str = "") -> str:
    body = markdown_to_body(md)
    safe_title = html.escape(title or "Книга", quote=True)
    return (f'<!DOCTYPE html>\n<html lang="ru"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{safe_title}</title><style>{_CSS}</style></head><body><main>"
            f'<div class="title">{safe_title}</div>{body}</main></body></html>\n')


def write_book_html(out_dir: Path, title: str, pages: list[dict]) -> Path:
    """Страницы — те же, что пошли в book.md/book.txt; номера страниц печатаются в тексте."""
    md = "\n\n".join(f"<!-- страница {p['page']} -->\n\n{p['text']}" for p in pages if p.get("text"))
    dst = out_dir / "book.html"
    dst.write_text(markdown_to_html(md, title), encoding="utf-8")
    return dst
