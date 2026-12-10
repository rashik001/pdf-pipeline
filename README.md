<div align="center">

# PDF Pipeline

**Turn scanned collections into searchable, citable documents.**

Extract text from PDFs, OCR scans, and search across a local collection.
Built for archives, libraries, museums, and anyone working with digitized books.

[**Download ZIP**](https://github.com/rashik001/pdf-pipeline/archive/refs/heads/main.zip) · [**Quick start**](#quick-start) · [**Русский**](README.ru.md) · [**Releases**](https://github.com/rashik001/pdf-pipeline/releases)

macOS · Windows · English and Russian OCR · Local web app

<img src="docs/img/poisk.png" width="840" alt="Semantic search in the local web app. A Russian query for passenger car finds a page titled Automobile.">

<sub>Search by meaning, jump to the original page, and copy a citation. The app interface is in Russian.</sub>

</div>

## Quick start

1. **[Download the ZIP](https://github.com/rashik001/pdf-pipeline/archive/refs/heads/main.zip) and extract it.**
2. **Install.** On macOS, open Terminal in the extracted folder and run `bash setup-mac.command`. On Windows, double-click `setup-windows.bat`. The scripts set up an isolated Python environment and check Tesseract. Use Python **3.12** for the recommended setup.
3. **Run.** On macOS, run `bash run.command`. On Windows, double-click `run.bat`. Open **<http://127.0.0.1:8000>** and drop in a PDF. Select **Поиск** to search processed documents. Select **Только по словам** to search without downloading the semantic model.

Start with a PDF that already has selectable text. For scanned pages, install Tesseract with both `rus` and `eng` language data. Keep the terminal window open while you use the app.

## What you get

| From a PDF | What you can do with it |
| --- | --- |
| **Text per page** | Export TXT, Markdown, HTML, and structured JSON. |
| **OCR for scans** | Add a searchable text layer to recognized scans and review flagged content in `review.md`. |
| **Search across documents** | Find Russian word forms or related concepts, then open the source page. |
| **Sources for AI tools** | Query the collection through MCP or generate static HTML pages with source references. |

The web app listens on your machine. Extraction, OCR, and search run locally. Dependencies and the semantic model are downloaded the first time they are needed. Optional AI image descriptions send images to the endpoint you configure. A connected MCP client receives the excerpts it requests. Publish exported pages only when you intend to share their contents.

<details>
<summary><b>Batch processing and static export</b></summary>

With the project's virtual environment active, run these from the project folder.

```bash
python batch.py ./pdfs --ocr
python search.py "historic architecture"
python webout.py --base-url https://example.org/documents
```

</details>

## Documentation

| Guide | Covers |
| --- | --- |
| [Русская версия](README.ru.md) | Russian overview and quick start |
| [Installation and troubleshooting (RU)](docs/УСТАНОВКА.md) | Setup, missing OCR languages, and launching from the terminal |
| [User guide (RU)](docs/РУКОВОДСТВО.md) | Formats, batch processing, and settings |
| [Search and MCP (RU)](docs/ПОИСК.md) | Search modes, model, API, and client configuration |
| [Architecture (RU)](docs/ARCHITECTURE.md) | Processing stages and exports |
| [Changelog (RU)](CHANGELOG.md) | Version history |

The project is in the 0.x series. Review OCR output before publishing.

PDF Pipeline source code is licensed under the [GNU Affero General Public License v3.0](LICENSE). The bundled DejaVu Sans font has its [own license](static/fonts/DejaVuSans-LICENSE.txt).

If PDF Pipeline helps with your collection, give it a star on GitHub.
