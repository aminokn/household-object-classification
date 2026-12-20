"""Шаг 1. Публичные данные для обучения: Open Images V7 (только нужные классы).
Делим на train/val по ID ИСХОДНОЙ картинки ДО нарезки рамок -> утечки между сплитами нет.
Запуск (Colab):  python src/prepare_public.py --per_class 700
"""
import argparse, csv, hashlib, os, random
from pathlib import Path
from PIL import Image
import fiftyone.zoo as foz

# наш класс -> как он называется в Open Images (названия проверьте в выводе скрипта)
OI = {"book": ["Book"], "bottle": ["Bottle"], "cup": ["Mug", "Coffee cup"],
      "laptop": ["Laptop"], "remote": ["Remote control"]}
OUT = Path("data/public_crops")


def is_val(image_id):
    """20% картинок идут в val; решение зависит только от ID картинки (детерминировано)."""
    return int(hashlib.md5(image_id.encode()).hexdigest(), 16) % 5 == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rows = []
    for cls, names in OI.items():
        for name in names:
            ds = foz.load_zoo_dataset("open-images-v7", split="train", label_types=["detections"],
                                      classes=[name], dataset_name="oi-" + name.replace(" ", "-"), max_samples=int(a.per_class * 1.3 / len(names)),
                                      shuffle=True, seed=a.seed)
            for s in ds:
                dets = [d for d in s.ground_truth.detections
                        if d.label == name and not getattr(d, "IsGroupOf", False)
                        and not getattr(d, "IsDepiction", False)
                        and d.bounding_box[2] >= 0.15 and d.bounding_box[3] >= 0.15]
                if not dets:
                    continue
                d = max(dets, key=lambda d: d.bounding_box[2] * d.bounding_box[3])  # самый крупный объект
                image_id = Path(s.filepath).stem
                split = "val" if is_val(image_id) else "train"
                im = Image.open(s.filepath).convert("RGB")
                W, H = im.size
                x, y, w, h = d.bounding_box
                p = 0.1  # небольшие поля вокруг рамки
                box = (max(0, (x - p * w) * W), max(0, (y - p * h) * H),
                       min(W, (x + w * (1 + p)) * W), min(H, (y + h * (1 + p)) * H))
                dst = OUT / split / cls / f"{image_id}_{cls}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.crop(tuple(int(v) for v in box)).save(dst, quality=92)
                rows.append(dict(cls=cls, split=split, image_id=image_id, oi_label=name,
                                 x=x, y=y, w=w, h=h, file=str(dst)))
    # ограничиваем размер классов: 80% train / 20% val от per_class
    rng = random.Random(a.seed)
    keep = []
    for cls in OI:
        for split, cap in (("train", int(a.per_class * 0.8)), ("val", int(a.per_class * 0.2))):
            part = [r for r in rows if r["cls"] == cls and r["split"] == split]
            rng.shuffle(part)
            for r in part[cap:]:
                os.remove(r["file"])
            keep += part[:cap]
    with open("data/public_manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
        wr.writeheader()
        wr.writerows(keep)
    # контактный лист для ручной проверки кропов (требование задания)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    T, n = 160, 12
    sheet = Image.new("RGB", (n * T, len(OI) * T), "white")
    for i, cls in enumerate(OI):
        sample = rng.sample([r for r in keep if r["cls"] == cls], min(n, len([r for r in keep if r["cls"] == cls])))
        for j, r in enumerate(sample):
            im = Image.open(r["file"]).convert("RGB")
            im.thumbnail((T - 4, T - 4))
            sheet.paste(im, (j * T + 2, i * T + 2))
    sheet.save("reports/figures/public_crops_check.jpg", quality=85)
    for cls in OI:
        print(cls, {s: sum(r["cls"] == cls and r["split"] == s for r in keep) for s in ("train", "val")})
    print("Просмотрите reports/figures/public_crops_check.jpg и удалите неверные кропы.")


if __name__ == "__main__":
    main()
