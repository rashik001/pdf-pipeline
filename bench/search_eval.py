"""
Стенд поиска: запросы с заранее известным правильным документом.

    python bench/search_eval.py --download папка   скачать тестовый корпус (статьи Википедии в PDF)
    python batch.py папка --no-index               обработать его
    python bench/search_eval.py                    сравнить режимы на текущей модели
    PDF_PIPELINE_EMBED_MODEL=... python bench/search_eval.py   на другой модели

Метрики — по документам: top1 — доля запросов, где правильный документ
первый; MRR — средняя обратная позиция правильного документа (1 — всегда
первый, 0,5 — всегда второй). Часть запросов нарочно без слов из статьи
(«легковушка», «огнедышащая гора») — это проверка поиска по смыслу.

Внимание: индекс пересобирается в отдельный файл data/index_eval.sqlite,
рабочий data/index.sqlite не трогается.
"""
import argparse, sys, time, urllib.parse, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import search

ARTICLES = ["Автомобиль", "Паровоз", "Фотосинтез", "Шахматы", "Египетские_пирамиды", "Велосипед",
            "Вулкан", "Медоносная_пчела", "Импрессионизм", "Грипп", "Самолёт", "Хлеб"]

Q = [
    ("машина", "Автомобиль"), ("легковушка", "Автомобиль"), ("двигатель внутреннего сгорания на колёсах", "Автомобиль"),
    ("транспорт с педалями", "Велосипед"), ("двухколёсный", "Велосипед"),
    ("как растения превращают свет в энергию", "Фотосинтез"), ("хлорофилл", "Фотосинтез"),
    ("извержение лавы", "Вулкан"), ("огнедышащая гора", "Вулкан"),
    ("мёд и улей", "Медоносная пчела"), ("насекомые опылители", "Медоносная пчела"),
    ("художники Моне и Ренуар", "Импрессионизм"), ("живопись световых впечатлений", "Импрессионизм"),
    ("болезнь с температурой и кашлем", "Грипп"), ("простуда", "Грипп"), ("вирус эпидемия", "Грипп"),
    ("игра с ферзём и конём", "Шахматы"), ("мат королю", "Шахматы"),
    ("гробницы фараонов", "Египетские пирамиды"),
    ("летательный аппарат с крыльями", "Самолёт"), ("авиация", "Самолёт"),
    ("выпечка из муки и дрожжей", "Хлеб"), ("булка", "Хлеб"),
    ("локомотив на угле", "Паровоз"), ("железная дорога", "Паровоз"),
]


def download(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for t in ARTICLES:
        url = "https://ru.wikipedia.org/api/rest_v1/page/pdf/" + urllib.parse.quote(t)
        req = urllib.request.Request(url, headers={"User-Agent": "pdf-pipeline-bench/1.0"})
        (folder / f"{t}.pdf").write_bytes(urllib.request.urlopen(req, timeout=120).read())
        print("  ", t)


def run(mode):
    top1 = mrr = 0
    misses = []
    for q, exp in Q:
        seen = []
        for x in search.search(q, 30, mode)["results"]:
            if x["title"] not in seen:
                seen.append(x["title"])
        rank = next((i for i, t in enumerate(seen[:10], 1) if exp.lower() in (t or "").lower()), None)
        top1 += rank == 1
        mrr += 1 / rank if rank else 0
        if rank != 1:
            misses.append(f"«{q}» → {seen[0] if seen else '—'}")
    return top1 / len(Q), mrr / len(Q), misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", type=Path)
    a = ap.parse_args()
    if a.download:
        download(a.download)
        return 0
    search.DB_PATH = search.BASE / "data" / "index_eval.sqlite"
    t = time.time()
    s = search.update_index(rebuild=True)
    print(f"Индекс: {s['chunks']} отрывков за {time.time() - t:.0f} с, модель: {s['model'] or 'нет'}")
    for mode in (["words", "meaning", "smart"] if s["vectors"] else ["words"]):
        t1, m, miss = run(mode)
        print(f"  {mode:8} top1 {t1 * 100:5.1f}%  MRR {m:.3f}" + (f"   мимо: {'; '.join(miss)}" if miss else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
