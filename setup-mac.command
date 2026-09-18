#!/bin/bash
# Установка в один клик — macOS.
#
# Ставит всё, что нужно программе, и проверяет результат:
#   1. Python 3.10 или новее,
#   2. Tesseract с русским языком (нужен для распознавания сканов),
#   3. библиотеки Python в локальном окружении .venv внутри этой папки.
#
# Ничего не ставится «молча»: перед каждой установкой скрипт спрашивает,
# а в конце печатает, что реально получилось, а что нет. Если что-то не
# встало — так и будет написано, вместо бодрого «готово».

cd "$(dirname "$0")"

GREEN=$'\033[32m'; RED=$'\033[31m'; YELL=$'\033[33m'; OFF=$'\033[0m'

ok()   { echo "  ${GREEN}✓${OFF}  $1"; }
bad()  { echo "  ${RED}✗${OFF}  $1"; }
warn() { echo "  ${YELL}!${OFF}  $1"; }
head_() { echo ""; echo "── $1 ──"; echo ""; }

finish() {
  echo ""
  echo "  Нажмите любую клавишу, чтобы закрыть окно."
  read -n 1 -s -r
  exit "$1"
}

echo ""
echo "  Конвейер машиночитаемых изданий — установка на macOS"
echo "  Папка: $(pwd)"

# Файлы, скачанные браузером, macOS помечает «карантином» и отказывается
# запускать двойным кликом. Раз этот скрипт уже запустился — снимаю метку
# со всей папки, чтобы потом run.command открылся без ругани, и возвращаю
# право на запуск: при распаковке ZIP оно теряется.
xattr -dr com.apple.quarantine . 2>/dev/null
chmod +x run.command setup-mac.command 2>/dev/null

# ── 1. Python ────────────────────────────────────────────────────────────
head_ "1 из 3. Python"

# Системный python3 в macOS может быть 3.9 — на нём код падает при импорте:
# аннотации вида `list[dict] | None` появились только в 3.10. Поэтому
# проверяю версию, а не просто наличие команды.
find_python() {
  PY=""
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1 &&
       "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$cand"
      return 0
    fi
  done
  return 1
}

# Homebrew на Apple Silicon живёт в /opt/homebrew, на Intel — в /usr/local,
# и сразу после установки его нет в PATH текущего окна.
load_brew() {
  command -v brew >/dev/null 2>&1 && return 0
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    [ -x "$b" ] && eval "$("$b" shellenv)" && return 0
  done
  return 1
}
load_brew

if find_python; then
  ok "Python $($PY --version 2>&1 | awk '{print $2}') — уже есть"
else
  bad "Python 3.10 или новее не найден"
  if load_brew; then
    echo ""
    read -p "  Поставить Python через Homebrew? [Д/н] " a
    case "$a" in
      [nNнН]*) ;;
      *) brew install python@3.12 && load_brew ;;
    esac
  else
    echo ""
    echo "  Нет и Homebrew — менеджера программ, через который ставится всё"
    echo "  остальное. Установка идёт с сайта brew.sh и спросит пароль от"
    echo "  вашей учётной записи Mac (это нормально, пароль нужен системе,"
    echo "  а не скрипту)."
    echo ""
    read -p "  Поставить Homebrew? [Д/н] " a
    case "$a" in
      [nNнН]*)
        echo ""
        echo "  Тогда поставьте Python вручную: откройте python.org/downloads,"
        echo "  скачайте macOS installer версии 3.12 и запустите его."
        echo "  После этого запустите этот скрипт ещё раз."
        finish 1
        ;;
      *)
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        load_brew && brew install python@3.12 && load_brew
        ;;
    esac
  fi
  if find_python; then
    ok "Python $($PY --version 2>&1 | awk '{print $2}') — поставлен"
  else
    bad "Python поставить не вышло — смотрите сообщения выше"
    finish 1
  fi
fi

# ── 2. Tesseract ─────────────────────────────────────────────────────────
head_ "2 из 3. Tesseract — распознавание сканов"

# Распознавание идёт с языком «rus+eng» (в русских книгах сплошь латинские
# аббревиатуры, ISBN и адреса сайтов), поэтому нужны оба словаря, не только rus.
has_langs() {
  local l; l=$(tesseract --list-langs 2>/dev/null) || return 1
  grep -qx "rus" <<<"$l" && grep -qx "eng" <<<"$l"
}

TESS_OK=0
if command -v tesseract >/dev/null 2>&1 && has_langs; then
  ok "Tesseract $(tesseract --version 2>&1 | head -1 | awk '{print $2}') с русским языком — уже есть"
  TESS_OK=1
else
  if command -v tesseract >/dev/null 2>&1; then
    warn "Tesseract есть, но без русского языка"
  else
    warn "Tesseract не найден"
  fi
  echo ""
  echo "  Без него работают триаж и текстовые PDF, но не распознавание"
  echo "  сканов (модули M2 и M3). Занимает около 120 МБ вместе с языками."
  echo ""
  if load_brew; then
    read -p "  Поставить Tesseract с языками через Homebrew? [Д/н] " a
    case "$a" in
      [nNнН]*) ;;
      *) brew install tesseract tesseract-lang ;;
    esac
  else
    warn "Homebrew нет — поставить Tesseract автоматически не могу"
  fi
  if command -v tesseract >/dev/null 2>&1 && has_langs; then
    ok "Tesseract $(tesseract --version 2>&1 | head -1 | awk '{print $2}') с русским языком — поставлен"
    TESS_OK=1
  else
    bad "Tesseract с русским языком так и не появился"
  fi
fi

# ── 3. Библиотеки Python ─────────────────────────────────────────────────
head_ "3 из 3. Библиотеки"

# Окружение могло остаться от старого (слишком старого) Python — проверяю
# версию внутри самой .venv, а не только то, что папка есть.
if [ -d ".venv" ] && ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  warn "Окружение .venv собрано старым Python — пересоздаю"
  rm -rf .venv
fi

if [ ! -d ".venv" ]; then
  echo "  Создаю окружение на $($PY --version 2>&1 | awk '{print $2}')"
  if ! "$PY" -m venv .venv; then
    bad "Не удалось создать окружение .venv"
    finish 1
  fi
fi

echo "  Ставлю библиотеки, это пара минут и около 200 МБ загрузки."
echo ""
.venv/bin/python -m pip install --upgrade pip --quiet
if ! .venv/bin/pip install -r requirements.txt; then
  echo ""
  bad "Библиотеки поставить не удалось — смотрите сообщение выше"
  finish 1
fi

# Проверяю не «pip сказал успешно», а что всё это реально импортируется:
# установка могла оборваться на середине, а папка .venv остаться.
LIBS_OK=0
if .venv/bin/python -c "import fastapi, uvicorn, pymupdf, pymupdf4llm, numpy, scipy, PIL, pymorphy3; pymorphy3.MorphAnalyzer()" 2>/dev/null; then
  LIBS_OK=1
fi

# ── Итог ─────────────────────────────────────────────────────────────────
head_ "Что получилось"

[ -n "$PY" ] && ok "Python $($PY --version 2>&1 | awk '{print $2}')" || bad "Python"
[ "$LIBS_OK" = 1 ] && ok "Библиотеки Python" || bad "Библиотеки Python"
if [ "$TESS_OK" = 1 ]; then
  ok "Tesseract с русским языком — распознавание сканов доступно"
else
  warn "Tesseract с русским языком — нет. Триаж и текстовые PDF работать будут,"
  echo "     распознавание сканов — нет. Поставить потом: brew install tesseract tesseract-lang"
fi

echo ""
if [ "$LIBS_OK" != 1 ]; then
  bad "Запускать пока нельзя — сначала разберитесь с библиотеками."
  finish 1
fi

echo "  Готово. Дальше запускать программу двойным кликом по run.command"
echo ""
read -p "  Запустить прямо сейчас? [Д/н] " a
case "$a" in
  [nNнН]*) finish 0 ;;
  *) exec ./run.command ;;
esac
