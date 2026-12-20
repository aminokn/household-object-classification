"""Анализ по СОХРАНЁННЫМ предсказаниям (predictions/*.csv): F1, домен-дроп с CI, парный bootstrap,
калибровка + temperature scaling (T подбирается на val), selective prediction, галерея ошибок.
python src/analyze.py
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import classification_report
from metrics import expected_calibration_error  # из вашего src/metrics.py

CLASSES = ["book", "bottle", "cup", "laptop", "remote"]
K = len(CLASSES)
FIG = Path("reports/figures")


def load(model, seed, split):
    df = pd.read_csv(f"predictions/{model}_seed{seed}_{split}.csv")
    return df["path"].values, df["y_true"].values, df[[f"logit_{c}" for c in CLASSES]].values


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def f1m(y, p):
    """macro-F1 через счётчики: F1_c = 2TP / (предсказано_c + истинных_c)."""
    tp = np.bincount(y[y == p], minlength=K).astype(float)
    d = np.bincount(p, minlength=K) + np.bincount(y, minlength=K)
    return float(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean())


def fit_temperature(logits, y):
    """Подбор T минимизацией NLL на val (перебор по сетке). На тесте T НЕ подбирается."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(10), 400))
    nll = [-np.log(softmax(logits, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def pick_threshold(conf, correct, target):
    """Наименьший порог (макс. покрытие), при котором точность на val среди оставшихся >= target."""
    o = np.argsort(-conf)
    cum = np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
    ok = np.where(cum >= target)[0]
    ok = ok[ok >= int(0.2 * len(o))]  # не меньше 20% покрытия
    return float(conf[o][ok.max()]) if len(ok) else 0.0


def cov_acc_curve(conf, correct):
    o = np.argsort(-conf)
    return np.arange(1, len(o) + 1) / len(o), np.cumsum(correct[o]) / np.arange(1, len(o) + 1)


def reliability(ax, probs, y, title, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    xs, accs = [], []
    for l, r in zip(edges[:-1], edges[1:]):
        m = (conf > l) & (conf <= r)
        if m.any():
            xs.append(conf[m].mean()); accs.append((pred[m] == y[m]).mean())
    ax.plot([0, 1], [0, 1], "k--"); ax.plot(xs, accs, "o-")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 2026])
    ap.add_argument("--base", default="scratch")
    ap.add_argument("--main", default="resnet18")
    ap.add_argument("--target_acc", type=float, default=0.95)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    models = [a.base, a.main]
    D = {m: {s: {sp: load(m, s, sp) for sp in ("val", "test")} for s in a.seeds} for m in models}
    out, md = {}, []

    # 1) macro-F1 по сидам: val, телефонный тест, домен-дроп
    md.append("## macro-F1 (среднее ± std по сидам)\n\n| модель | val | phone test | drop (val − test) |\n|---|---|---|---|")
    for m in models:
        v = np.array([f1m(D[m][s]["val"][1], D[m][s]["val"][2].argmax(1)) for s in a.seeds])
        t = np.array([f1m(D[m][s]["test"][1], D[m][s]["test"][2].argmax(1)) for s in a.seeds])
        out[m] = dict(val_f1=v.tolist(), test_f1=t.tolist())
        md.append(f"| {m} | {v.mean():.3f} ± {v.std(ddof=1):.3f} | {t.mean():.3f} ± {t.std(ddof=1):.3f} | {(v - t).mean():.3f} |")

    # 2) bootstrap: (a) домен-дроп, val и test ресэмплим НЕЗАВИСИМО; (b) fine-tuned − scratch на ОДНИХ И ТЕХ ЖЕ фото
    def preds(m, sp):
        return [D[m][s][sp][2].argmax(1) for s in a.seeds]
    yv, yt = D[a.main][a.seeds[0]]["val"][1], D[a.main][a.seeds[0]]["test"][1]
    nv, nt = len(yv), len(yt)
    drop, diff = {m: [] for m in models}, []
    for _ in range(a.boot):
        iv, it = rng.integers(0, nv, nv), rng.integers(0, nt, nt)
        f = {}
        for m in models:
            fv = np.mean([f1m(yv[iv], p[iv]) for p in preds(m, "val")])
            ft = np.mean([f1m(yt[it], p[it]) for p in preds(m, "test")])
            f[m] = ft
            drop[m].append(fv - ft)
        diff.append(f[a.main] - f[a.base])
    ci = lambda x: np.percentile(x, [2.5, 97.5])
    md.append("\n## Доверительные интервалы (95%, bootstrap, 2000 итераций)\n")
    for m in models:
        lo, hi = ci(drop[m]); out[m]["domain_drop_ci"] = [float(lo), float(hi)]
        md.append(f"- domain drop {m}: {np.mean(out[m]['val_f1']) - np.mean(out[m]['test_f1']):.3f}  CI [{lo:.3f}, {hi:.3f}]")
    obs = np.mean(out[a.main]["test_f1"]) - np.mean(out[a.base]["test_f1"])
    lo, hi = ci(diff); out["main_comparison"] = dict(delta=float(obs), ci=[float(lo), float(hi)])
    md.append(f"- ГЛАВНОЕ СРАВНЕНИЕ {a.main} − {a.base} на телефонном тесте: Δ macro-F1 = {obs:.3f}  CI [{lo:.3f}, {hi:.3f}]")

    # 3) калибровка и selective prediction (T и порог — только по val)
    md.append("\n## Калибровка (ECE, среднее по сидам) и selective prediction\n\n"
              "| модель | ECE val до | ECE val после | ECE test до | ECE test после | T | порог | покрытие test | точность test (оставшиеся) |\n|---|---|---|---|---|---|---|---|---|")
    for m in models:
        rows, out[m]["calib"] = [], {}
        for s in a.seeds:
            _, yv_, lv = D[m][s]["val"]; _, yt_, lt = D[m][s]["test"]
            T = fit_temperature(lv, yv_)
            pv0, pv1, pt0, pt1 = softmax(lv), softmax(lv, T), softmax(lt), softmax(lt, T)
            tau = pick_threshold(pv1.max(1), pv1.argmax(1) == yv_, a.target_acc)
            keep = pt1.max(1) >= tau
            cov = keep.mean()
            acc = float((pt1.argmax(1) == yt_)[keep].mean()) if keep.any() else float("nan")
            rows.append([expected_calibration_error(pv0, yv_), expected_calibration_error(pv1, yv_),
                         expected_calibration_error(pt0, yt_), expected_calibration_error(pt1, yt_), T, tau, cov, acc])
            out[m]["calib"][str(s)] = dict(T=T, tau=tau)
        r = np.nanmean(rows, axis=0)
        md.append(f"| {m} | " + " | ".join(f"{x:.3f}" for x in r) + " |")

    # 4) картинки: reliability diagram и coverage-accuracy (первый сид главной модели)
    s0 = a.seeds[0]
    _, yv_, lv = D[a.main][s0]["val"]; _, yt_, lt = D[a.main][s0]["test"]
    T0 = out[a.main]["calib"][str(s0)]["T"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    reliability(ax[0], softmax(lt), yt_, f"{a.main} phone test, до T-scaling")
    reliability(ax[1], softmax(lt, T0), yt_, f"после T-scaling (T={T0:.2f})")
    plt.tight_layout(); plt.savefig(FIG / "reliability.png", dpi=150); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for k, m in enumerate(models):
        T = out[m]["calib"][str(s0)]["T"]
        for sp, c in (("val", "C0"), ("test", "C1")):
            _, y_, l_ = D[m][s0][sp]; p = softmax(l_, T)
            ax[k].plot(*cov_acc_curve(p.max(1), p.argmax(1) == y_), c, label=sp)
        ax[k].set_title(m); ax[k].set_xlabel("coverage"); ax[k].legend()
    ax[0].set_ylabel("accuracy on kept")
    plt.tight_layout(); plt.savefig(FIG / "coverage_accuracy.png", dpi=150); plt.close()

    # 5) галерея ошибок: 16 самых уверенных ошибок на телефонном тесте; причину (cause) вписываете ВЫ вручную
    paths, y_, l_ = D[a.main][s0]["test"]
    p = softmax(l_, T0)
    err = np.where(p.argmax(1) != y_)[0]
    err = err[np.argsort(-p.max(1)[err])][:16]
    fig, ax = plt.subplots(4, 4, figsize=(12, 13))
    for axx in ax.ravel():
        axx.axis("off")
    for axx, i in zip(ax.ravel(), err):
        im = Image.open(paths[i]); im.draft("RGB", (640, 640))
        axx.imshow(ImageOps.exif_transpose(im.convert("RGB")))
        axx.set_title(f"{Path(paths[i]).name}\ntrue {CLASSES[y_[i]]} → {CLASSES[p[i].argmax()]} ({p[i].max():.2f})", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "failure_gallery.png", dpi=110); plt.close()
    pd.DataFrame(dict(path=paths[err], true=[CLASSES[y_[i]] for i in err], pred=[CLASSES[p[i].argmax()] for i in err],
                      confidence=p.max(1)[err].round(3), cause="")).to_csv("reports/failure_cases.csv", index=False)
    md.append(f"\nОшибок на тесте ({a.main}, seed {s0}): {int((p.argmax(1) != y_).sum())} из {len(y_)}. "
              "Заполните колонку cause в reports/failure_cases.csv (light / angle / background / look-alike / label error).\n")
    md.append("```\n" + classification_report(y_, p.argmax(1), target_names=CLASSES, digits=3) + "```")

    Path("reports/results.md").write_text("\n".join(md), encoding="utf-8")
    Path("reports/results.json").write_text(json.dumps(out, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
