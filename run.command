#!/bin/bash
cd "$(dirname "$0")"

# Homebrew на Apple Silicon живёт в /opt/homebrew, на Intel — в /usr/local.
# При запуске двойным кликом профиль подхватывается не всегда, а без этой
# папки в PATH программа решит, что Tesseract не установлен.
for _b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
  [ -x "$_b" ] && eval "$("$_b" shellenv)" && break
done

# Ищу подходящий интерпретатор. Системный python3 в macOS может быть 3.9 —
# на нём код падает при импорте: аннотации вида `list[dict] | None` появились
# только в 3.10. Поэтому проверяю версию, а не просто наличие python3.
# Порядок: сначала проверенные 3.12/3.13, потом 3.11/3.10, потом что найдётся.
PY=""
for cand in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$cand"
      break
    fi
  fi
done

if [ -z "$PY" ]; then
  echo ""
  echo "  Не нашёл Python 3.10 или новее. Установите:"
  echo "  brew install python@3.12"
  echo ""
  echo "  Нажмите любую клавишу, чтобы закрыть окно."
  read -n 1
  exit 1
fi

# Окружение могло остаться от старого (слишком старого) Python — проверяю
# версию внутри самой .venv, а не только то, что папка есть.
if [ -d ".venv" ]; then
  if ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "  Окружение .venv собрано старым Python — пересоздаю."
    rm -rf .venv
  fi
fi

if [ ! -d ".venv" ]; then
  echo "  Готовлю окружение на $($PY --version)"
  "$PY" -m venv .venv
  if [ $? -ne 0 ]; then
    echo ""
    echo "  Не удалось создать окружение .venv."
    read -n 1
    exit 1
  fi
fi

source .venv/bin/activate

# проверяю не наличие папки, а то, что библиотеки реально стоят —
# папка .venv могла создаться, а установка прерваться на середине
python -c "import fastapi, uvicorn, pymupdf, pymupdf4llm, mcp" 2>/dev/null
if [ $? -ne 0 ]; then
  echo ""
  echo "  Ставлю недостающие библиотеки, это пара минут."
  echo ""
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  if [ $? -ne 0 ]; then
    echo ""
    echo "  Библиотеки поставить не удалось — смотрите сообщение выше."
    read -n 1
    exit 1
  fi
fi

# Если старая копия программы ещё работает (окно не закрыли, а программу
# обновили), новая не сможет занять порт 8000, а браузер откроет старую — с
# ошибками на HTML, картинках и настройках. Останавливаю только наш app.py,
# чужую программу на этом порту не трогаю.
for pid in $(lsof -ti tcp:8000 -sTCP:LISTEN 2>/dev/null); do
  if ps -p "$pid" -o command= | grep -q "app\.py"; then
    echo "  Останавливаю старую копию программы (процесс $pid)."
    kill "$pid"
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      lsof -ti tcp:8000 -sTCP:LISTEN >/dev/null 2>&1 || break
      sleep 0.5
    done
  else
    echo ""
    echo "  Порт 8000 занят другой программой: $(ps -p "$pid" -o comm=)."
    echo "  Закройте её и запустите снова. Нажмите любую клавишу."
    read -n 1
    exit 1
  fi
done

echo ""
echo "  Открываю http://127.0.0.1:8000"
echo "  Чтобы остановить — закройте это окно или нажмите Ctrl+C"
echo ""
sleep 1 && open http://127.0.0.1:8000 &
python app.py
