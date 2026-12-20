"""Обучение одной модели (scratch CNN или дообученный ResNet-18) с одним seed.
Модель выбирается по macro-F1 на VAL. Тест считается ОДИН раз в конце.
python src/train.py --model scratch  --seed 42 --epochs 25 --lr 1e-3
python src/train.py --model resnet18 --seed 42 --epochs 8  --lr 1e-4
"""
import argparse, copy, csv, platform, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

CLASSES = ["book", "bottle", "cup", "laptop", "remote"]  # алфавитный порядок, везде один и тот же
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def list_split(root):
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((Path(root) / c).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(str(p)); labels.append(i)
    return paths, labels


def tfms(img, train):
    if train:  # аугментации только на train
        return T.Compose([T.RandomResizedCrop(img, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])
    return T.Compose([T.Resize(img), T.CenterCrop(img), T.ToTensor(), NORM])


class Imgs(torch.utils.data.Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i])
        im.draft("RGB", (640, 640))  # быстро читаем огромные JPEG с телефона
        im = ImageOps.exif_transpose(im.convert("RGB"))
        return self.tf(im), self.labels[i]


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """4 блока Conv-BN-ReLU-MaxPool + глобальный пуллинг + линейный классификатор."""
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.f(x))


def build_model(name, pretrained=True):
    if name == "scratch":
        return SmallCNN(len(CLASSES))
    w = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    return torch.cat([model(x.to(dev)).float().cpu() for x, _ in loader]).numpy()


def save_preds(path, paths, y, logits):
    df = pd.DataFrame(logits, columns=[f"logit_{c}" for c in CLASSES])
    df.insert(0, "y_pred", logits.argmax(1)); df.insert(0, "y_true", y); df.insert(0, "path", paths)
    Path(path).parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["scratch", "resnet18"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_p, tr_y = list_split("data/public_crops/train")
    va_p, va_y = list_split("data/public_crops/val")
    te_p, te_y = list_split("data/own_test")
    g = torch.Generator().manual_seed(a.seed)
    mk = lambda p, y, train, sh: torch.utils.data.DataLoader(
        Imgs(p, y, tfms(a.img, train)), batch_size=a.bs, shuffle=sh, num_workers=2, generator=g)
    dl_tr, dl_va, dl_te = mk(tr_p, tr_y, True, True), mk(va_p, va_y, False, False), mk(te_p, te_y, False, False)

    model = build_model(a.model, not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    lossf = nn.CrossEntropyLoss()
    best_f1, best_ep, best_state = -1, 0, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        for x, y in dl_tr:
            opt.zero_grad()
            lossf(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        sched.step()
        f1 = f1_score(va_y, predict(model, dl_va, dev).argmax(1), average="macro")  # выбор эпохи ТОЛЬКО по val
        print(f"epoch {ep:2d}  val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_ep, best_state = f1, ep, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    name = f"{a.model}_seed{a.seed}"
    Path("models").mkdir(exist_ok=True)
    torch.save(best_state, f"models/{name}.pt")
    val_logits = predict(model, dl_va, dev)
    test_logits = predict(model, dl_te, dev)  # тест: один раз, после выбора эпохи
    save_preds(f"predictions/{name}_val.csv", va_p, va_y, val_logits)
    save_preds(f"predictions/{name}_test.csv", te_p, te_y, test_logits)
    test_f1 = f1_score(te_y, test_logits.argmax(1), average="macro")
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    notes = f"torch {torch.__version__}; tv {torchvision.__version__}; py {platform.python_version()}; {gpu}; img {a.img}; {a.notes}"
    with open("experiment_log.csv", "a", newline="") as f:
        csv.writer(f).writerow([name, a.model, a.seed, "OpenImagesV7 crops", a.epochs, a.bs, a.lr,
                                best_ep, round(best_f1, 4), round(test_f1, 4), notes])
    print(f"{name}: best epoch {best_ep}, val F1 {best_f1:.4f}, test F1 {test_f1:.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
