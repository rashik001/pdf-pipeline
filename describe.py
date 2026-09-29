"""
Описания картинок для незрячих читателей через любой ИИ с OpenAI-совместимым API.

Без настроенного ключа ничего не пишется: ни заглушек, ни выдуманных описаний.
Всё, что написала модель, помечено как сгенерированное и не проверенное человеком.
Картинка уходит на сервер, адрес которого указан в настройках (для локальной
модели вроде Ollama — на этот же компьютер).
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pymupdf

SETTINGS_FILE = Path(__file__).parent / "data" / "settings.json"
DEFAULT_PROMPT = (
    "Опиши это изображение из книги для незрячего читателя, по-русски, подробно и по делу: "
    "что изображено, кто или что на переднем и заднем плане, композиция, цвета, надписи (переписывай их дословно). "
    "Не додумывай того, чего не видно: если что-то неразборчиво — так и скажи. "
    "Не начинай со слов «На изображении»."
)
DEFAULTS = {"base_url": "", "model": "", "api_key": "", "prompt": DEFAULT_PROMPT,
            "max_images": 50, "timeout": 90}
MAX_SIDE = 1568


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return {**DEFAULTS, **(data.get("describe") or {})}


def save_settings(new: dict) -> dict:
    cur = load_settings()
    for k in ("base_url", "model", "prompt"):
        if k in new:
            cur[k] = str(new[k]).strip()
    if new.get("api_key"):                 # пустое поле — «не менять»
        cur["api_key"] = str(new["api_key"]).strip()
    if new.get("clear_key"):
        cur["api_key"] = ""
    for k, lo, hi in (("max_images", 1, 1000), ("timeout", 10, 600)):
        if k in new:
            try:
                cur[k] = max(lo, min(hi, int(new[k])))
            except (TypeError, ValueError):
                pass
    if not cur["prompt"]:
        cur["prompt"] = DEFAULT_PROMPT
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({"describe": cur}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(SETTINGS_FILE, 0o600)
    return cur


def public_settings() -> dict:
    s = load_settings()
    return {**{k: v for k, v in s.items() if k != "api_key"}, "has_key": bool(s["api_key"]),
            "configured": is_configured(s)}


def is_configured(s: dict | None = None) -> bool:
    s = s or load_settings()
    # ключ не обязателен: локальные серверы (Ollama, LM Studio) его не требуют
    return bool(s["base_url"] and s["model"])


def _jpeg_b64(path: Path) -> str:
    pix = pymupdf.Pixmap(str(path))
    if pix.alpha or pix.colorspace is None or pix.colorspace.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix) if not pix.alpha else pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(pix, 0))
    if max(pix.w, pix.h) > MAX_SIDE:
        k = MAX_SIDE / max(pix.w, pix.h)
        pix = pymupdf.Pixmap(pix, max(1, int(pix.w * k)), max(1, int(pix.h * k)))
    return base64.b64encode(pix.tobytes("jpeg", jpg_quality=88)).decode()


class AuthError(Exception):
    pass


def describe_file(path: Path, s: dict) -> str:
    body = {
        "model": s["model"],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": s["prompt"]},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(path)}},
        ]}],
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json"}
    if s["api_key"]:
        headers["Authorization"] = "Bearer " + s["api_key"]
    req = urllib.request.Request(s["base_url"].rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=s["timeout"]) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise AuthError(f"сервер отказал в доступе (HTTP {e.code}) — проверьте ключ")
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
    text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    if isinstance(text, list):
        text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
    text = text.strip()
    if not text:
        raise RuntimeError("модель вернула пустой ответ")
    return text


def test_connection() -> dict:
    """Проверка настроек на крошечной картинке; ничего никуда не записывает."""
    s = load_settings()
    if not is_configured(s):
        return {"ok": False, "error": "Не заданы адрес и модель"}
    import tempfile
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
    pix.set_rect(pix.irect, (200, 30, 30))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t:
        pix.save(t.name)
    try:
        return {"ok": True, "answer": describe_file(Path(t.name), {**s, "prompt": "Какого цвета эта картинка? Ответь одним словом."})}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        os.unlink(t.name)


def describe_items(out_dir: Path, record: dict, progress=None) -> dict:
    """
    Дописывает поле alt каждой картинке перечня. Если ИИ не настроен — возвращает
    {"state": "off"} и ничего не трогает. Одна и та же картинка на нескольких
    страницах описывается один раз.
    """
    s = load_settings()
    if not is_configured(s):
        return {"state": "off"}
    done = failed = skipped = 0
    errors: list[str] = []
    by_file: dict[str, str] = {}
    fatal = None
    for it in record["items"]:
        if it.get("alt"):
            by_file[it["file"]] = it["alt"]
    todo = [f for f in dict.fromkeys(i["file"] for i in record["items"]) if f not in by_file]
    for n, f in enumerate(todo):
        if fatal:
            break
        if n >= s["max_images"]:
            skipped = len(todo) - n
            break
        try:
            by_file[f] = describe_file(out_dir / f, s)
            done += 1
        except AuthError as e:
            fatal = str(e)
        except Exception as e:
            failed += 1
            errors.append(f"{f}: {type(e).__name__}: {e}")
        if progress:
            progress(n + 1, len(todo))
    for it in record["items"]:
        if it["file"] in by_file:
            it["alt"] = by_file[it["file"]]
            it["alt_source"] = f"сгенерировано ИИ ({s['model']}), человеком не проверено"
    return {"state": "on", "model": s["model"], "described": done, "failed": failed,
            "skipped_over_limit": skipped, "errors": errors[:20], "fatal": fatal}
