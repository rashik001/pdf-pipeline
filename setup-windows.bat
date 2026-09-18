@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Установка в один клик — Windows 10 и 11.
REM
REM Ставит всё, что нужно программе, и проверяет результат:
REM   1. Python 3.10 или новее,
REM   2. Tesseract с русским и английским языками (нужен для сканов),
REM   3. библиотеки Python в локальном окружении .venv внутри этой папки.
REM
REM Ничего не ставится «молча»: перед каждой установкой скрипт спрашивает,
REM а в конце печатает, что реально получилось, а что нет. Если что-то не
REM встало — так и будет написано, вместо бодрого «готово».

set "PY="
set "TESS_OK=0"
set "LIBS_OK=0"
set "TESSEXE="

echo.
echo   Конвейер машиночитаемых изданий — установка на Windows
echo   Папка: %cd%

REM ── 1. Python ───────────────────────────────────────────────────────────
echo.
echo ── 1 из 3. Python ──
echo.

call :find_python
if defined PY goto py_found

echo   [нет]  Python 3.10 или новее не найден
echo.
where winget >nul 2>nul
if errorlevel 1 (
    echo   Нет и winget — встроенного установщика программ Windows.
    echo   Тогда поставьте Python вручную: откройте python.org/downloads,
    echo   скачайте Windows installer 3.12 и при установке обязательно
    echo   отметьте галочку "Add python.exe to PATH".
    echo   После этого запустите этот скрипт ещё раз.
    goto fail
)
set "a="
set /p a=  Поставить Python 3.12 через winget? [Д/н] 
if /i "%a%"=="n" goto py_skipped
if /i "%a%"=="н" goto py_skipped
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements

REM winget только что дописал Python в PATH, но текущее окно про это не знает —
REM ищу интерпретатор ещё и в стандартной папке установки.
call :find_python
if not defined PY call :find_python_installed
if defined PY goto py_found

echo.
echo   [нет]  Python поставился, но текущее окно его ещё не видит.
echo   Закройте это окно и запустите setup-windows.bat ещё раз — тогда найдётся.
goto fail

:py_skipped
echo   Без Python программа не запустится.
goto fail

:py_found
for /f "tokens=2" %%v in ('%PY% --version 2^>^&1') do set "PYVER=%%v"
echo   [да]   Python %PYVER%

REM ── 2. Tesseract ────────────────────────────────────────────────────────
echo.
echo ── 2 из 3. Tesseract — распознавание сканов ──
echo.

call :find_tesseract
if "%TESS_OK%"=="1" goto tess_done

echo   Без него работают триаж и текстовые PDF, но не распознавание
echo   сканов (модули M2 и M3). Занимает около 100 МБ.
echo.
where winget >nul 2>nul
if errorlevel 1 (
    echo   [!]    winget недоступен — поставьте Tesseract вручную со страницы
    echo          github.com/UB-Mannheim/tesseract и отметьте Russian
    echo          в разделе Additional language data.
    goto tess_done
)
set "a="
set /p a=  Поставить Tesseract через winget? [Д/н] 
if /i "%a%"=="n" goto tess_done
if /i "%a%"=="н" goto tess_done
winget install -e --id UB-Mannheim.TesseractOCR --accept-source-agreements --accept-package-agreements

call :find_tesseract
if "%TESS_OK%"=="1" goto tess_done

REM Установщик по умолчанию кладёт только английский. Русский словарь —
REM отдельный файл в официальном хранилище проекта Tesseract; беру тот же
REM набор tessdata, что ставится на macOS, чтобы распознавание на двух
REM системах давало одинаковый результат, а не «почти такой же».
if not defined TESSEXE goto tess_done
for %%d in ("%TESSEXE%") do set "TESSDIR=%%~dpd"
echo.
echo   Tesseract есть, но без русского языка. Догружаю словарь
echo   (~15 МБ, с github.com/tesseract-ocr/tessdata).
curl -L --fail -o "%TESSDIR%tessdata\rus.traineddata" "https://github.com/tesseract-ocr/tessdata/raw/main/rus.traineddata"
if errorlevel 1 (
    echo.
    echo   [нет]  Не удалось записать словарь в папку Tesseract.
    echo          Обычно это значит, что не хватает прав: закройте окно,
    echo          щёлкните по setup-windows.bat правой кнопкой и выберите
    echo          «Запуск от имени администратора».
    goto tess_done
)
call :find_tesseract

:tess_done

REM ── 3. Библиотеки Python ────────────────────────────────────────────────
echo.
echo ── 3 из 3. Библиотеки ──
echo.

REM Окружение могло остаться от старого (слишком старого) Python — проверяю
REM версию внутри самой .venv, а не только то, что папка есть.
if exist ".venv" (
    .venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo   [!]    Окружение .venv собрано старым Python — пересоздаю
        rmdir /s /q .venv
    )
)

if not exist ".venv" (
    echo   Создаю окружение на %PYVER%
    %PY% -m venv .venv
    if errorlevel 1 (
        echo   [нет]  Не удалось создать окружение .venv
        goto fail
    )
)

echo   Ставлю библиотеки, это пара минут и около 200 МБ загрузки.
echo.
.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
.venv\Scripts\pip.exe install -r requirements.txt
if errorlevel 1 (
    echo.
    echo   [нет]  Библиотеки поставить не удалось — смотрите сообщение выше
    goto fail
)

REM Проверяю не «pip сказал успешно», а что всё это реально импортируется:
REM установка могла оборваться на середине, а папка .venv остаться.
.venv\Scripts\python.exe -c "import fastapi, uvicorn, pymupdf, pymupdf4llm, numpy, scipy, PIL, pymorphy3; pymorphy3.MorphAnalyzer()" >nul 2>nul
if not errorlevel 1 set "LIBS_OK=1"

REM ── Итог ────────────────────────────────────────────────────────────────
echo.
echo ── Что получилось ──
echo.
echo   [да]   Python %PYVER%
if "%LIBS_OK%"=="1" (echo   [да]   Библиотеки Python) else (echo   [нет]  Библиотеки Python)
if "%TESS_OK%"=="1" (
    echo   [да]   Tesseract с русским языком — распознавание сканов доступно
) else (
    echo   [!]    Tesseract с русским языком — нет. Триаж и текстовые PDF
    echo          работать будут, распознавание сканов — нет.
)
echo.

if not "%LIBS_OK%"=="1" (
    echo   Запускать пока нельзя — сначала разберитесь с библиотеками.
    goto fail
)

echo   Готово. Дальше запускать программу двойным кликом по run.bat
echo.
set "a="
set /p a=  Запустить прямо сейчас? [Д/н] 
if /i "%a%"=="n" goto done
if /i "%a%"=="н" goto done
endlocal
call run.bat
exit /b 0

:done
echo.
pause
exit /b 0

:fail
echo.
pause
exit /b 1

REM ── Подпрограммы ────────────────────────────────────────────────────────

REM В PATH может оказаться слишком старый Python: коду нужен 3.10 или новее
REM (аннотации вида `list[dict] | None`). Поэтому проверяю версию, а не
REM просто наличие команды.
:find_python
call :try_py "py -3.13"
if not defined PY call :try_py "py -3.12"
if not defined PY call :try_py "py -3.11"
if not defined PY call :try_py "py -3.10"
if not defined PY call :try_py "py -3"
if not defined PY call :try_py "python"
exit /b 0

:try_py
%~1 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b 0

REM Сразу после установки winget'ом PATH в текущем окне ещё старый —
REM смотрю в стандартные папки установки Python напрямую.
:find_python_installed
for %%v in (313 312 311 310) do (
    if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%v\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python%%v\python.exe""
    if not defined PY if exist "C:\Program Files\Python%%v\python.exe" set "PY="C:\Program Files\Python%%v\python.exe""
)
exit /b 0

REM Распознавание идёт с языком «rus+eng» (в русских книгах сплошь латинские
REM аббревиатуры, ISBN и адреса сайтов), поэтому нужны оба словаря, не только
REM rus. Установщик Tesseract часто не прописывает себя в PATH, поэтому кроме
REM PATH проверяю стандартные папки установки.
:find_tesseract
set "TESSEXE="
for /f "delims=" %%p in ('where tesseract 2^>nul') do if not defined TESSEXE set "TESSEXE=%%p"
if not defined TESSEXE if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" set "TESSEXE=C:\Program Files\Tesseract-OCR\tesseract.exe"
if not defined TESSEXE if exist "C:\Program Files (x86)\Tesseract-OCR\tesseract.exe" set "TESSEXE=C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
if not defined TESSEXE if exist "%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe" set "TESSEXE=%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"
if not defined TESSEXE (
    echo   [нет]  Tesseract не найден
    exit /b 0
)
set "HAS_RUS="
set "HAS_ENG="
for /f "delims=" %%l in ('"%TESSEXE%" --list-langs 2^>nul') do (
    if /i "%%l"=="rus" set "HAS_RUS=1"
    if /i "%%l"=="eng" set "HAS_ENG=1"
)
if defined HAS_RUS if defined HAS_ENG (
    for /f "tokens=2" %%v in ('"%TESSEXE%" --version 2^>^&1 ^| findstr /b tesseract') do set "TESSVER=%%v"
    echo   [да]   Tesseract !TESSVER! с русским языком
    set "TESS_OK=1"
    exit /b 0
)
echo   [!]    Tesseract есть, но не хватает языка (нужны rus и eng)
exit /b 0
