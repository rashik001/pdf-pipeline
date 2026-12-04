"""
Стенд распознавания: сравнение с эталоном, вычитанным вручную.

    python bench/ocr_bench.py книга.pdf                 Tesseract как есть и с правкой похожих букв
    python bench/ocr_bench.py книга.pdf --rapid         плюс RapidOCR (pip install rapidocr onnxruntime)

Эталоны — bench/gt/<имя-pdf>_p<N>.txt, где N — номер страницы в PDF с нуля.
Для книги из docs/РАСПОЗНАВАНИЕ.md: https://archive.org/details/flittner_pyramids
(«Флиттнер. В стране пирамид.pdf», сохранить как flittner_pyramids.pdf).

CER — доля неверных символов, WER — доля неверных слов. Перед сравнением
переносы склеиваются, кавычки и тире приводятся к одному виду.
"""
import argparse, re, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pymupdf
from PIL import Image

import core

GT = Path(__file__).parent / "gt"


def norm(t):
    t = t.replace("­", "")
    t = re.sub(r"(\w)[-‐]\s*\n\s*(\w)", r"\1\2", t)
    t = re.sub(r"[«»“”„\"]", '"', t)
    t = re.sub(r"[–—]", "—", t)
    return re.sub(r"\s+", " ", t).strip()


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(hyp, ref):
    h, r = norm(hyp), norm(ref)
    return lev(h, r) / len(r), lev(h.split(), r.split()) / len(r.split())


def render(pdf, n, dpi=300):
    pix = pymupdf.open(pdf)[n].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def tesseract(img, lang="rus"):
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name)
        return subprocess.run(["tesseract", f.name, "-", "-l", lang, "--oem", "1"],
                              capture_output=True, text=True).stdout


def rapid(img):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    eng = rapid.__dict__.setdefault("eng", RapidOCR(params={
        "Rec.lang_type": LangRec.ESLAV, "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE, "Det.limit_side_len": 1600, "Det.limit_type": "max",
        "Det.use_dilation": False, "Det.unclip_ratio": 1.2, "Det.thresh": 0.5}))
    res = eng(np.array(img.convert("RGB")))
    boxes = sorted((b[0][1], b[0][0], t) for b, t in zip(res.boxes, res.txts))
    lines, cur, cy = [], [], None
    for y, x, t in boxes:
        if cy is not None and y - cy > 25:
            lines.append(" ".join(t for _, t in sorted(cur)))
            cur, cy = [], y
        cy = y if cy is None else cy
        cur.append((x, t))
    if cur:
        lines.append(" ".join(t for _, t in sorted(cur)))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--rapid", action="store_true")
    a = ap.parse_args()
    refs = sorted(GT.glob(f"{a.pdf.stem}_p*.txt"))
    if not refs:
        print(f"Нет эталонов bench/gt/{a.pdf.stem}_p*.txt")
        return 1
    for ref_file in refs:
        n = int(ref_file.stem.rsplit("_p", 1)[1])
        ref = ref_file.read_text(encoding="utf-8")
        img = render(a.pdf, n)
        runs = [("Tesseract rus", lambda: tesseract(img))]
        runs.append(("Tesseract + правка букв", lambda: core.fix_confusables(
            core.fix_homoglyphs(core.soft_clean(tesseract(img)))[0])[0]))
        if a.rapid:
            runs.append(("RapidOCR PP-OCRv5 eslav", lambda: rapid(img)))
        for name, fn in runs:
            t = time.time()
            cer, wer = score(fn(), ref)
            print(f"стр. {n:<4} {name:26} CER {cer * 100:5.2f}%  WER {wer * 100:5.2f}%  {time.time() - t:4.1f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
