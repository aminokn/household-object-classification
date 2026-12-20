# Household Object Classification Under Real-World Domain Shift

**Course:** DSSC5113 Final Project — Individual Deep Learning Project  
**Option:** A — Can you trust your model outside the lab?

## Research question
How much does an image classifier lose when it moves from public web images to real smartphone photos of household objects, and can it recognize when it is uncertain?

## Classes (provisional)
- `bottle`
- `cup`
- `book`
- `remote`
- `laptop`

Confirm that these exact classes are sufficiently represented in the chosen public training source before freezing the taxonomy.

## Experimental design
1. Publicly sourced training images, with source URLs, licenses, and attribution recorded.
2. A validation split created only from the public training source. Split by original image ID before cropping objects.
3. A student-collected smartphone test set: at least 200 original photos, ideally 40 per class. Obtain instructor confirmation that photos taken by friends specifically for this study satisfy the course's "own test set" rule.
4. Train a CNN from scratch and fine-tune a pretrained model (e.g. ResNet-18 or EfficientNet-B0).
5. Evaluate on validation and the frozen smartphone test set.
6. Analyze calibration (reliability diagram, ECE), temperature scaling fitted on validation only, selective prediction, and at least 12 test errors grouped by cause.
7. Run at least 3 random seeds and report mean/spread plus the option-specific paired-bootstrap confidence interval.

## Important integrity rules
- Commit the smartphone test set to this public repository **before training** and do not change it afterward.
- Do not use test images for training, augmentation, model selection, threshold selection, or temperature fitting.
- Keep photos of the same physical object / capture session in one split.
- Keep original files and a collection log. Remove GPS coordinates and personal identifiers before public upload; retain non-identifying camera/image metadata where possible.
- Do not publish faces, addresses, screens with personal data, or private documents.
- Record the source and license/attribution for every public training source.
- Do not fabricate results. Fill report tables only from saved predictions and experiment logs.

## Repository map
- `notebooks/01_household_classification.ipynb`: end-to-end experiment notebook.
- `data/README.md`: data collection, split, and provenance rules.
- `src/metrics.py`: evaluation helpers.
- `reports/`: final 1–2 page report and figures.
- `models/`: model checkpoints (or links if files are too large).
- `predictions/`: saved validation/test predictions for every reported run.
- `experiment_log.csv`: all runs, including failed runs.

## Reproducibility
Record Python/PyTorch/torchvision versions, GPU model, random seed, image size, optimizer, learning rate, batch size, epochs, and exact commands. Pin final package versions in `requirements.txt`.
