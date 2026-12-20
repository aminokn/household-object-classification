#!/usr/bin/env bash
# Весь эксперимент одной командой (Colab/Kaggle GPU): bash run_all.sh
set -e
pip -q install fiftyone scikit-learn pandas matplotlib pillow
python src/prepare_public.py --per_class 700
for s in 17 42 2026; do
  python src/train.py --model scratch  --seed $s --epochs 25 --lr 1e-3
  python src/train.py --model resnet18 --seed $s --epochs 8  --lr 1e-4
done
python src/analyze.py
pip freeze | grep -iE "^(torch|torchvision|numpy|pandas|scikit-learn|matplotlib|pillow|fiftyone)==" > requirements.txt
