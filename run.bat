@echo off
chcp 65001 >nul
cd /d "%~dp0"

REM Установщик Tesseract часто не прописывает себя в PATH, а распознавание ищет
REM его именно там. Добавляю стандартные папки установки в PATH на время работы
REM программы — системный PATH при этом не меняется.
if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" set "PATH=%PATH%;C:\Program Files\Tesseract-OCR"
if exist "C:\Program Files (x86)\Tesseract-OCR\tesseract.exe" set "PATH=%PATH%;C:\Program Files (x86)\Tesseract-OCR"
if exist "%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe" set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Tesseract-OCR"

REM Ищу подходящий интерпретатор. В PATH может оказаться слишком старый Python:
REM код требует 3.10 или новее (аннотации вида `list[dict] | None`).
REM Поэтому проверяю версию, а не просто наличие команды.
set "PY="
call :try_py "py -3.12"
if not defined PY call :try_py "py -3.13"
if not defined PY call :try_py "py -3.11"
if not defined PY call :try_py "py -3.10"
if not defined PY call :try_py "py -3"
if not defined PY call :try_py "python"

if not defined PY (
    echo.
    echo  Не нашёл Python 3.10 или новее. Установите:
    echo    winget install -e --id Python.Python.3.12
    echo  и обязательно отметьте галочку "Add python.exe to PATH".
    pause
    exit /b 1
)

REM Окружение могло остаться от старого Python — проверяю версию внутри .venv,
REM а не только то, что папка есть.
if exist ".venv" (
    .venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo  Окружение .venv собрано старым Python — пересоздаю.
        rmdir /s /q .venv
    )
)

if not exist ".venv" (
    echo  Готовлю окружение.
    %PY% -m venv .venv
    if errorlevel 1 (
        echo.
        echo  Не удалось создать окружение .venv.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

REM проверяю не наличие папки, а то, что библиотеки реально стоят -
REM папка .venv могла создаться, а установка прерваться на середине
python -c "import fastapi, uvicorn, pymupdf, pymupdf4llm, mcp" 2>nul
if errorlevel 1 (
    echo.
    echo  Ставлю недостающие библиотеки, это пара минут.
    echo.
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo  Библиотеки поставить не удалось - смотрите сообщение выше.
        pause
        exit /b 1
    )
)

echo.
echo  Открываю http://127.0.0.1:8000
echo  Чтобы остановить - закройте это окно или нажмите Ctrl+C
echo.
start "" http://127.0.0.1:8000
python app.py
pause
exit /b 0

:try_py
%~1 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b 0
