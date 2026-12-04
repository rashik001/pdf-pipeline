"""
MCP-сервер: поиск по документам как инструмент для ИИ-клиентов
(Claude Desktop, Claude Code, Cursor и любых других, кто понимает MCP).

    python mcp_server.py            запуск по stdio — так его запускает ИИ-клиент

Подключение к Claude Desktop — в его файле настроек (claude_desktop_config.json):

    "mcpServers": {
      "pdf-pipeline": {
        "command": "/путь/к/pdf-pipeline/.venv/bin/python",
        "args": ["/путь/к/pdf-pipeline/mcp_server.py"]
      }
    }

К Claude Code:  claude mcp add pdf-pipeline -- /путь/.venv/bin/python /путь/mcp_server.py

Сервер ничего не отправляет наружу: ИИ-клиент спрашивает — сервер ищет в
локальном индексе (data/index.sqlite) и отдаёт отрывки. Каждый отрывок несёт
готовую ссылку на источник: документ, страница, адрес оригинала. Инструменты
только читают — изменить или удалить через них ничего нельзя.
"""

from __future__ import annotations

import sys

import search

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    print("Нужен пакет mcp: pip install 'mcp>=2'", file=sys.stderr)
    raise SystemExit(1)

server = MCPServer(
    name="pdf-pipeline",
    instructions=(
        "Поиск по локальной коллекции документов, извлечённых из PDF. "
        "Сначала search_documents, затем, если нужен контекст, get_page. "
        "Отвечая, указывай источник из поля citation: документ и страницу. "
        "Если у результата ocr=true, текст распознан со скана и может содержать ошибки."
    ),
)


@server.tool(description="Найти отрывки по запросу — по словам и по смыслу. "
                         "Возвращает до limit отрывков: документ, страница, текст, ссылка на источник.")
def search_documents(query: str, limit: int = 8) -> list[dict]:
    search.update_index()
    r = search.search(query, max(1, min(limit, 30)), "smart")
    return [{"doc_id": x["doc_id"], "title": x["title"], "page": x["page"], "text": x["text"],
             "citation": x["citation"], "original": x["original"], "ocr": x["ocr"],
             "found_by": x["found_by"]} for x in r["results"]]


@server.tool(description="Полный текст одной страницы документа (doc_id из search_documents).")
def get_page(doc_id: str, page: int) -> dict:
    r = search.get_page(doc_id, page)
    return r or {"error": "Нет такой страницы"}


@server.tool(description="Список всех документов в коллекции.")
def list_documents() -> list[dict]:
    search.update_index()
    return search.list_documents()


if __name__ == "__main__":
    server.run("stdio")
