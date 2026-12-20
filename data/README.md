# Data protocol

## Public training source
Use a legally reusable public dataset with labels/boxes for the selected classes. One candidate is Open Images V7, which supports partial downloads through FiftyOne. Verify the license and attribution requirements for the specific images you use, and record source image IDs/URLs. For classification, crop the annotated object boxes and manually inspect a sample for bad crops or wrong labels.

Candidate class names to verify in the source: `Bottle`, `Book`, `Cup`, `Remote control`, `Laptop`.

## Validation
Create train/validation splits by **original source image ID before cropping** (for example 80/20). Never place crops from one original image in both splits. Keep class counts balanced where possible.

## Student-collected smartphone test set
Minimum: 200 photos across all classes. Target 40/class for five classes. Friends may help take photos specifically for this project, but ask the instructor to confirm that this meets the course wording ("your own test set"). Keep an acquisition log with:
- anonymized photographer code (P01, P02, ...)
- device make/model if available
- date (not exact location)
- class label
- physical-object/session ID
- lighting / background / angle notes
- original filename and SHA-256 hash

Keep original files locally. Before public upload, remove GPS EXIF fields and any personal identifiers; do not upload photos containing faces, addresses, private screens, or documents. Preserve non-identifying camera and image metadata if possible. Do not edit, replace, or add test images after the initial public commit.

## Labeling rules
- The main object must be clearly visible and occupy a meaningful part of the frame.
- One primary class per image.
- If multiple target objects appear, either retake the photo or apply a written, consistent rule for the dominant object.
- Ambiguous cases go into a quarantine folder and are not included until resolved before the test-set freeze.
- Keep near-duplicate photos and views of the same physical object in the same group; do not split them across train/validation/test.

## Folder layout
Place files under `data/own_test/<class_name>/`. Keep `data/own_test_manifest.csv` with labels and provenance fields. Do not commit private personal metadata.
