# Household Object Classification Under Real-World Domain Shift
 
DSSC5113 Final Project, Option A: *Can you trust your model outside the lab?*
 
## Research question
 
How much does an image classifier lose when it moves from public web images to real smartphone photos of household objects, and can it tell when it is unsure?
 
## Hypothesis (written before any experiment)
 
A fine-tuned pretrained model will reach a higher macro-F1 than a CNN trained from scratch. Both models will lose performance on the smartphone test set compared with the public validation set. Calibration and selective prediction may help to find uncertain examples.
 
The hypothesis is in the first commit of the notebook (`d1ddf90`, `notebooks/01_household_classification.ipynb`), before any model was trained.
 
## Results in short
 
Metric: macro-F1. Mean ± std over 3 seeds (17, 42, 2026). Test = 200 own smartphone photos.
 
| Model | Validation | Phone test | Domain drop (val − test) | 95% CI of the drop |
|---|---|---|---|---|
| CNN from scratch | 0.642 ± 0.008 | 0.556 ± 0.016 | 0.086 | [0.010, 0.161] |
| ResNet-18, fine-tuned | 0.969 ± 0.003 | 0.947 ± 0.005 | 0.022 | [−0.009, 0.056] |
 
- Main comparison (ResNet-18 minus scratch, phone test): Δ macro-F1 = **0.391**, 95% CI **[0.328, 0.457]** (paired bootstrap over the same phone photos, 2000 resamples).
- The fine-tuned model clearly wins. The domain drop is clear for the scratch CNN, but for ResNet-18 the interval includes zero, so a drop is not shown. This only partly supports the hypothesis.
- Temperature scaling did not help on the phone test (negative result, see below).
 
Everything in this table is computed from `predictions/*.csv` by `src/analyze.py`; the full output is in `reports/results.md`.
 
| Model | ECE val before → after | ECE test before → after | T | Threshold | Test coverage | Test accuracy kept |
|---|---|---|---|---|---|---|
| scratch | 0.078 → 0.072 | 0.114 → 0.135 | 0.924 | 0.000 | 1.000 | 0.558 |
| ResNet-18 | 0.015 → 0.016 | 0.037 → 0.035 | 0.907 | 0.434 | 0.978 | 0.956 |
 
Figures: `reports/figures/reliability.png`, `coverage_accuracy.png`, `failure_gallery.png`, `public_crops_check.jpg`.
 
## Classes
 
`book`, `bottle`, `cup`, `laptop`, `remote` (5 classes, fixed in alphabetical order everywhere).
 
## Data
 
### Training and validation: public source
 
- Source: Open Images V7 (images under CC BY 2.0, annotations under CC BY 4.0), downloaded with FiftyOne. The list of used images is in `data/public_manifest.csv` (image id, class, box, crop path).
- Class mapping: Book → `book`; Bottle → `bottle`; Mug and Coffee cup → `cup`; Laptop → `laptop`; Remote control → `remote`.
- Each object box is cropped (10% padding). A box is used only if it is not marked as a group or a depiction and is at least 15% of the image width and height. For each class, one crop per source image (the largest box of that class). An image that contains objects of several classes can give one crop per class.
- **No leakage:** the split is made by the id of the *source image* (hash of the id, 20% to validation) before cropping, so crops of one image never appear in both splits.
- Counts (train / val): book 388 / 89, bottle 412 / 108, cup 475 / 112, laptop 560 / 140, remote 132 / 24.
- The `remote` class is small (Open Images has few remote-control images). Its validation estimate is noisy (24 images). The loss is weighted by inverse class frequency.
- Crops were checked by eye on a contact sheet (`reports/figures/public_crops_check.jpg`). Crops themselves are not in the repository; run `src/prepare_public.py` to rebuild them.
 
### Test: my own smartphone photos
 
- 200 photos, 40 per class, in `data/own_test/<class>/`. Files are `.jpg`; originals (HEIC, PNG, JPG) are kept by the author and are shown at the defense.
- `data/own_test_manifest.csv` has the label, SHA-256 hash, size and camera metadata when it was present.
- The test set was committed to this repository before any model was trained (commit `test set`). The history was rewritten once before training only to remove GPS coordinates from EXIF; image pixels were not changed (`src/make_manifest.py` edits only the metadata block).
- The test set is never used for training, augmentation, model or epoch selection, threshold choice or temperature fitting. It is evaluated once per trained model, at the end.
 
### Labeling rules
 
1. One class per photo: the main object that the photo is about.
2. The main object must be clearly visible.
3. If several target objects are in the frame, the label is the object the photo is taken for.
4. Closed laptops count as `laptop`. Drinking vessels with an open top (mugs, glasses, bowl-like cups) are `cup`. Closed vessels with a neck or a lid, including travel tumblers, are `bottle`.
5. Hands and surroundings may be in the frame.
6. Hard cases were kept, not deleted. They are discussed in the error analysis.
 
Examples of hard cases and their labels:
 
| File | Label | Why |
|---|---|---|
| `bottle/IMG_7471.jpg` | bottle | metal travel tumbler with a lid |
| `bottle/IMG_7473.jpg` | bottle | bottle in front of a laptop keyboard; the bottle is the subject |
| `bottle/IMG_7478.jpg` | bottle | fridge shelf full of bottles (cluttered case) |
| `laptop/IMG_7651.jpg` | laptop | closed laptop lid seen from an angle |
| `cup/IMG_7558.jpg` | cup | bowl-like ceramic cup held in a hand |
 
## Method
 
- **Baseline:** a small CNN trained from scratch: 4 blocks of Conv3×3, BatchNorm, ReLU, MaxPool (32, 64, 128, 256 channels), global average pooling, dropout 0.3, linear layer (about 0.39 M parameters).
- **Main model:** ResNet-18 pretrained on ImageNet, head replaced with a 5-class linear layer, all layers fine-tuned (about 11.2 M parameters).
- **Loss:** cross-entropy with class weights (inverse class frequency in the training set).
- **Training:** AdamW, weight decay 1e-4, cosine learning-rate schedule, batch 64, image size 224. Scratch: lr 1e-3, 25 epochs. ResNet-18: lr 1e-4, 8 epochs. Augmentation only for training: random resized crop (scale 0.5–1), horizontal flip, color jitter 0.2. The best epoch is chosen by validation macro-F1.
- **Seeds:** 17, 42, 2026 for both models.
- **Calibration:** top-label ECE (15 bins) and reliability diagram. Temperature scaling is fitted on validation only (grid search for minimum NLL) and then applied unchanged to the phone test.
- **Selective prediction:** the model abstains if the confidence is below a threshold. The threshold is the lowest confidence for which the accuracy on the kept *validation* images is at least 95% (coverage at least 20%). It is frozen before the test is evaluated.
- **Confidence intervals:** domain drop = validation macro-F1 − phone macro-F1, with the validation set and the phone set resampled independently in every bootstrap iteration. Main comparison = paired bootstrap over the same phone photos. 2000 resamples, percentile interval.
 
## Error analysis (15 images in the gallery)
 
`reports/failure_cases.csv` lists the 15 images that ResNet-18 got wrong, ordered by how many of the 3 seeds got them wrong. The cause column was filled by the author after looking at each photo.
 
| Cause | Count | Examples |
|---|---|---|
| Background or clutter | 5 | remote on a newspaper (7528), fridge full of bottles (7478), TV screen behind a remote (7534) |
| Look-alike or unusual object | 4 | character mug (7576), glass cup (7557), tumbler (7471) |
| Angle | 3 | closed laptop lid (7651), close-up of a remote from above (7516) |
| Several objects in the frame | 2 | bottle in front of a laptop (7473), bottle next to a notebook (7470) |
| Light or transparency | 1 | transparent bottle on a patterned cloth (7469) |
 
Five of the 15 errors are predicted as `book`, which agrees with the low precision of `book` (0.87) and recall 1.0. A possible reason is that Open Images book crops often contain shelves and stacks, so busy flat scenes look like books to the model. This was not tested.
 
## Negative result
 
Temperature scaling did not improve calibration on the phone photos. On the phone test, ECE of ResNet-18 changed only from 0.037 to 0.035, and ECE of the scratch CNN got worse (0.114 to 0.135). The temperature is fitted on validation images, which come from the same source as the training images, and it does not have to fit photos from another domain. A temperature fitted on a few phone photos would likely fit better, but that would need a separate calibration set and is not done here, because the test set must stay clean.
 
Selective prediction also helped only a little for ResNet-18 (mean accuracy 0.947 → 0.956 at 97.8% coverage). For the scratch CNN no threshold on validation reached 95% accuracy, so the threshold is 0 and it never abstains.
 
## Limitations
 
- The `remote` class has only 132 training and 24 validation crops.
- The test set has 200 photos from a small number of places and objects, so the confidence intervals are wide.
- Several test photos contain more than one target object (see the labeling rules).
 
## Reproduce
 
Hardware used: Google Colab, Tesla T4. Library versions are in `requirements.txt` and in the `notes` column of `experiment_log.csv`.
 
```bash
git clone https://github.com/aminokn/household-object-classification.git
cd household-object-classification
pip install -r requirements.txt fiftyone
 
python src/prepare_public.py --per_class 700
 
for s in 17 42 2026; do
  python src/train.py --model scratch  --seed $s --epochs 25 --lr 1e-3
  python src/train.py --model resnet18 --seed $s --epochs 8  --lr 1e-4
done
 
python src/analyze.py
```
 
`src/analyze.py` reads only the saved files in `predictions/`, so every number in `reports/results.md` can be recomputed without the models.
 
### Inference demo (one command)
 
Download the weights (link below) into `models/`, then run:
 
```bash
python src/demo.py path/to/photo.jpg
```
 
It prints the predicted class, the calibrated confidence, and whether the model answers or abstains.
 
### Trained weights
 
[WEIGHTS_LINK_HERE](https://drive.google.com/drive/folders/1lhRrDgby0gBe8a3a0ePI9i6LXRtqHr77?usp=drive_link) (Google Drive folder with `scratch_seed*.pt` and `resnet18_seed*.pt`)
 
## Repository map
 
- `src/prepare_public.py`: download and crop Open Images, split by source image id.
- `src/train.py`: train one model with one seed, save weights and predictions, append to the log.
- `src/analyze.py`: all metrics, confidence intervals, calibration, selective prediction, failure gallery.
- `src/metrics.py`: ECE and bootstrap helper functions.
- `src/make_manifest.py`: remove GPS from test photos and build the test manifest.
- `src/demo.py`: one-command inference demo.
- `predictions/`: saved validation and test predictions of every run (logits).
- `experiment_log.csv`: every run, including the smoke test.
- `reports/`: results, figures, failure cases, report.
- `data/own_test/`, `data/own_test_manifest.csv`: my own test set.
 
## Integrity and privacy
 
- No test image is used for training or tuning. No result was changed after seeing the test set. All numbers come from saved predictions and the experiment log.
- GPS coordinates were removed from the test photos. Screens and photos were checked for faces and personal data before upload.
- The repository contains no access tokens or credentials.
 
## Use of AI tools
 
See the AI-use statement at the end of the report.
 
