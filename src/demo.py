"""One-command demo: python src/demo.py path/to/photo.jpg
Печатает класс, уверенность после temperature scaling и решение «отвечать / воздержаться»."""
import json, sys
import torch
from PIL import Image, ImageOps
from train import build_model, tfms, CLASSES

img, seed = sys.argv[1], "42"
cal = json.load(open("reports/results.json"))["resnet18"]["calib"][seed]
m = build_model("resnet18", pretrained=False)
m.load_state_dict(torch.load(f"models/resnet18_seed{seed}.pt", map_location="cpu")); m.eval()
im = Image.open(img); im.draft("RGB", (640, 640))
x = tfms(224, False)(ImageOps.exif_transpose(im.convert("RGB")))[None]
with torch.no_grad():
    p = torch.softmax(m(x) / cal["T"], 1)[0].numpy()
print(f"{CLASSES[p.argmax()]}  confidence {p.max():.2f}  ->", "ABSTAIN (unsure)" if p.max() < cal["tau"] else "answer")
