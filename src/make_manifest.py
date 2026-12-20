"""Удаляет GPS из EXIF БЕЗ перекодирования картинки (меняется только блок метаданных) и строит
data/own_test_manifest.csv.   python src/make_manifest.py   (по умолчанию data/own_test)
Колонки photographer / object_id / notes заполните вручную (анонимный код P01, id предмета и т.д.)."""
import csv, hashlib, sys
from pathlib import Path
from PIL import Image

GPS_IFD, EXIF_IFD, MAKERNOTE = 0x8825, 0x8769, 0x927C


def strip_gps(path):
    """Заменяет APP1/EXIF-сегмент JPEG на копию без GPS; сжатые пиксели не трогаем. True, если GPS был."""
    data = path.read_bytes()
    i, out, had_gps = 2, [data[:2]], False
    while data[i] == 0xFF and data[i + 1] != 0xDA:          # идём по сегментам до начала скана (SOS)
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        seg = data[i:i + 2 + seg_len]
        if data[i + 1] == 0xE1 and seg[4:10] == b"Exif\x00\x00":
            ex = Image.Exif(); ex.load(seg[4:])
            if GPS_IFD in ex:
                had_gps = True
                del ex[GPS_IFD]
                new = ex.tobytes()
                seg = b"\xff\xe1" + (len(new) + 2).to_bytes(2, "big") + new
        out.append(seg)
        i += 2 + seg_len
    if had_gps:
        path.write_bytes(b"".join(out) + data[i:])
    return had_gps


root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/own_test")
rows, stripped = [], 0
for p in sorted(root.rglob("*.jpg")):
    stripped += strip_gps(p)
    im = Image.open(p)
    ex = im.getexif()
    rows.append(dict(file=str(p.relative_to(root.parent)), cls=p.parent.name,
                     sha256=hashlib.sha256(p.read_bytes()).hexdigest(), width=im.width, height=im.height,
                     camera_model=ex.get(0x0110, ""), date=str(ex.get_ifd(EXIF_IFD).get(0x9003, ""))[:10].replace(":", "-"),
                     photographer="", object_id="", notes=""))
out = root.parent / "own_test_manifest.csv"
with open(out, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)
print(f"{len(rows)} файлов, GPS удалён у {stripped}; манифест: {out}")
print("без метаданных камеры:", sum(1 for r in rows if not r["camera_model"]))
