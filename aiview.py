"""
Как страницу видит ИИ: грубая модель того, что делают краулеры и ИИ-поиск.

    python aiview.py https://example.org/статья
    python aiview.py data/site/<doc_id>/p12.html          (локальный файл)
    python aiview.py URL --source hermitagemuseum.org     (что считать «указанием источника»)

Что делает, по шагам — так же, как это описано в КАК_ИИ_ЧИТАЕТ_САЙТ.md:

1. Берёт HTML ровно как его отдаёт сервер, без выполнения JavaScript —
   GPTBot, ClaudeBot, PerplexityBot JavaScript не запускают.
2. Выкидывает «обвязку»: script, style, nav, header, footer, aside, form —
   это и делают извлекатели основного текста перед тем, как отдать его модели.
3. Режет оставшийся текст на куски примерно по 1000 знаков — так текст
   кладут в поисковый индекс, и в ответ модели попадает кусок, а не страница.
4. Для каждого куска проверяет: можно ли по нему самому понять, откуда он
   (есть ли в нём ссылка/название источника). Это и есть вопрос «поймёт ли
   человек по кусочку, где оригинал».

Это модель, а не копия чьего-то конвейера: у каждой компании свои извлекатели
и свой размер кусков. Но направление ошибок у всех одно и то же.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

UA = "Mozilla/5.0 (compatible; aiview/1.0; +model of an AI crawler, no JavaScript)"  # заголовок — только латиница
DROP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "template", "svg"}
BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "section", "article",
         "main", "blockquote", "pre", "table", "ul", "ol"}
CHUNK = 1000


class Reader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.text: list[str] = []
        self.meta: dict[str, list[str]] = {}
        self.links: dict[str, str] = {}
        self.jsonld: list[str] = []
        self.title = ""
        self._in_title = self._in_ld = False
        self.scripts = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script":
            if (a.get("type") or "").lower() == "application/ld+json":
                self._in_ld = True
                self.jsonld.append("")
            else:
                self.scripts += 1
        if tag in DROP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta" and (a.get("name") or a.get("property")):
            self.meta.setdefault(a.get("name") or a.get("property"), []).append(a.get("content") or "")
        if tag == "link" and a.get("rel") and a.get("href"):
            self.links.setdefault(a["rel"].lower(), a["href"])
        if tag in BLOCK:
            self.text.append("\n")

    def handle_endtag(self, tag):
        if tag in DROP and self.skip:
            self.skip -= 1
        if tag == "script":
            self._in_ld = False
        if tag == "title":
            self._in_title = False
        if tag in BLOCK:
            self.text.append("\n")

    def handle_data(self, data):
        if self._in_ld:
            self.jsonld[-1] += data
        elif self._in_title:
            self.title += data
        elif not self.skip:
            self.text.append(data)


def fetch(target: str) -> tuple[str, str]:
    if re.match(r"https?://", target):
        req = urllib.request.Request(target, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            ctype = r.headers.get("Content-Type", "")
            raw = r.read()
        charset = (re.search(r"charset=([\w-]+)", ctype) or [None, "utf-8"])[1]
        return raw.decode(charset, errors="replace"), ctype
    return Path(target).read_text(encoding="utf-8", errors="replace"), "text/html (файл)"


def chunks(text: str, size: int = CHUNK) -> list[str]:
    """По абзацам, не разрывая абзац без нужды — как обычно и режут для поиска."""
    out, cur = [], ""
    for para in [p.strip() for p in text.split("\n") if p.strip()]:
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = ""
        cur = (cur + "\n" + para).strip()
    if cur:
        out.append(cur)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Как страницу видит ИИ-краулер")
    ap.add_argument("target", help="адрес страницы или путь к HTML-файлу")
    ap.add_argument("--source", action="append", default=[],
                    help="что в тексте считать указанием источника (домен, название); можно несколько")
    ap.add_argument("--show", type=int, default=2, help="сколько кусков напечатать целиком")
    a = ap.parse_args()

    html_text, ctype = fetch(a.target)
    r = Reader()
    r.feed(html_text)
    text = re.sub(r"[ \t ]+", " ", "".join(r.text))
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    parts = chunks(text)

    markers = [m.lower() for m in a.source] or ["источник:", "source:", "оригинал:"]

    print(f"Адрес:            {a.target}")
    print(f"Тип:              {ctype}")
    print(f"<title>:          {r.title.strip() or '— нет —'}")
    print(f"canonical:        {r.links.get('canonical', '— нет —')}")
    print(f"Скриптов JS:      {r.scripts}  (ИИ-краулеры их не выполняют)")
    print(f"Текста без JS:    {len(text)} знаков, {len(text.split())} слов")
    if len(text) < 300:
        print("  ⚠ почти пусто: содержимое, похоже, дорисовывает JavaScript — краулер его не увидит")
    cit = {k: v for k, v in r.meta.items() if k.startswith("citation_")}
    print(f"citation_*:       {', '.join(cit) if cit else '— нет —'}")
    types = []
    for raw in r.jsonld:
        try:
            obj = json.loads(raw)
            for o in obj if isinstance(obj, list) else [obj]:
                types.append(str(o.get("@type")))
        except json.JSONDecodeError:
            types.append("ошибка разбора")
    print(f"JSON-LD:          {', '.join(types) if types else '— нет —'}")

    marked = [i for i, c in enumerate(parts) if any(m in c.lower() for m in markers)]
    print(f"\nКусков по ~{CHUNK} знаков: {len(parts)}; с указанием источника внутри: {len(marked)}")
    if parts:
        share = len(marked) / len(parts)
        verdict = ("каждый кусок сам говорит, откуда он" if share == 1 else
                   "часть кусков оторвана от источника — процитируют без ссылки на оригинал" if share else
                   "ни один кусок не несёт источник: ссылка будет только на адрес страницы")
        print(f"Итог:             {verdict}")
    for i, c in enumerate(parts[:a.show]):
        flag = "есть источник" if i in marked else "нет источника"
        print(f"\n── кусок {i + 1} ({len(c)} зн., {flag}) " + "─" * 20)
        print(c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
