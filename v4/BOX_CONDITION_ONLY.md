# V4.1 box-only inspection

The dashboard requests class 0 from the existing V4 detector. Shipping label position is not a condition criterion. Historical dual-mode evaluation code remains available. The default camera/photo/review paths display CLIP appearance estimates as advisory; final verdict is REVIEW until a supervised classifier is available. Robot control remains disabled. A binary classifier cannot identify a specific defect type or damage region.

## Data candidates
- Gabriel8/cardboard-box-anomaly-detection: https://huggingface.co/datasets/Gabriel8/cardboard-box-anomaly-detection — 553 real images of 43 distinct boxes (13 normal, 30 anomalous), filenames encode physical box ID. CC BY-NC-SA 4.0, research/noncommercial only. Review anomaly categories and crop boxes before use. Retain physical ID across every view and split.
- https://huggingface.co/datasets/HassanBinAli/Damaged_Parcel_boxes — 843 rows, but image field is a string pointing to unavailable original Colab/Drive paths; empty README. Excluded unless image bytes, label mapping and rights are independently verified.
- Roboflow Damaged Box Detection: binary classification candidate; check original source, image rights, grouping and near-duplicates before download.
- Parcel3D: synthetic research candidate; confirm licensing of source assets. Synthetic only in training.
- Local Drive: original box photos and box/shipping-label annotations; those annotations are NOT damage ground truth. Use class 0 to crop, manually confirm visible normal/defect and physical box ID. Generated dented data can enter training after review; wet-only examples are excluded from this physical-damage rule. Do not invent tear labels.

Do not combine multiple mirrors of the same images. Do not commit private photos or downloaded datasets. Keep academic/noncommercial datasets and checkpoints separate from commercial artifacts.

## Training and comparison
Create local reviewed CSV (image,class,group,source,split,confirmed,license), with paths relative to CSV. source=real/synthetic; group identifies a physical parcel or original image lineage. Add dataset prefix to each group, but use identical IDs for duplicates across sources. Use box_normal or box_defect. All validation and test groups must be real and disjoint. Use a genuinely new physical-box test set for public-only vs mixed comparisons, not previously inspected development test data. Existing 3 physical boxes are insufficient for robust evaluation. Review exact and perceptual duplicates and class balance. Shipping labels remain visible in local crops as requested; label position is not a condition class.

Run:
```bash
python v4/train_binary_condition.py --manifest /path/to/public.csv --out /path/to/public_run --device mps
python v4/train_binary_condition.py --manifest /path/to/mixed.csv --out /path/to/mixed_run --device mps
```

Both runs use YOLOv8n-cls, seed 42 and default 50 epochs. Do not select thresholds using test outcomes. Use identical fresh external test images for both checkpoints. Report defect recall, normal specificity, precision, F1, accuracy, and coverage; also report group counts. No training, accuracy measurement or Windows device validation is claimed by this change. No original checkpoint overwritten. Existing Windows ZIP must be rebuilt after local verification.

Compare the frozen checkpoints:

```bash
python v4/compare_binary_condition.py --public-manifest /path/to/public.csv --mixed-manifest /path/to/mixed.csv --test-manifest /path/to/fresh_real_test.csv --public-weights /path/to/public_run/runs/binary/weights/best.pt --mixed-weights /path/to/mixed_run/runs/binary/weights/best.pt --out /path/to/comparison.json --device mps
```
The manifests must correspond to the actual training runs; retain their hashes and checkpoint hashes locally. Test group/hash overlap with either training/validation set fails. A minimum of two real groups per class is a smoke-test gate, not evidence of generalization.

## Automated HF research run (new grouped split)
The dataset card explicitly reports the original anomaly-detection split: train 1 good; test 166 good and 386 bad. A supervised binary classifier requires a new physical-box-disjoint partition of all source images; results are not comparable to the original benchmark. Download is approximately 2.04 GB according to the card. Source crop labels are physical-box labels, not necessarily visible defects in each view.

From a local clone of this branch, using the existing ParcelVision virtual environment:
```bash
python -m pip install huggingface_hub
python v4/run_box_experiment.py --detector /path/to/label_detector_best.pt --out /path/to/new_run --device mps --epochs 50 --accept-noncommercial
```
This prepares and trains a public-only binary classifier, evaluates the new held-out split at threshold 0.80, reports coverage and class metrics, stores the best checkpoint and a report with hashes. It does not overwrite any old weights. To include the local Drive data, first download the folder privately and run:
```bash
python v4/prepare_local_box_review.py --drive-dir /path/to/downloaded_drive_folder --out /path/to/local_review --detector /path/to/label_detector_best.pt --include-dented --existing-manifest /path/to/v2_original_manifest.csv
```
The existing manifest flag is optional. Without it, manually supply true physical parcel IDs (local_ prefix). The 2026-12-04 additional photo is prepared with detector cropping when present; synthetic `dented` candidates are included with source lineage groups. `wet` is excluded from automatic inclusion. Shipping labels remain visible in the saved crops; keep the local source photos and checkpoints out of the public repository. Review the private crops, fill class, license/usage authorization, and confirmed=yes only for valid photos. Then run the same experiment command with a NEW output folder and `--local-reviewed /path/to/local_review/local_review.csv`. The public and mixed checkpoints share the same HF train/val/test partition, with the local crops added only to mixed training. The common test is a new public holdout, not independent local field validation. For genuinely fresh local evaluation use compare_binary_condition.py with a reviewed local holdout manifest of different physical boxes. Do not use the old three-box development data as an independent field test.

`v4/ParcelVision_V4_Colab_Train.ipynb` now contains the current binary-condition GPU workflow, Drive mount, reviewed local candidate preparation, and the Windows dashboard handoff. The older four-class condition notebook instructions no longer apply. The provided Drive folder and Git repository do not include the existing V4 detector or a trained condition checkpoint; set the real checkpoint path before running the notebook. `http://127.0.0.1:8790/` is the user's own machine and is reachable only after launching its dashboard server locally.

To preview, point PARCELVISION_V4_DETECTOR to the existing detector and PARCELVISION_V4_CONDITION to the new public or mixed best.pt, then launch v3/scripts/dashboard_server.py. Keep the prior offline CLIP weights in the clone's v3/models for the low-confidence presence guard. Keep private images, checkpoints and source data local; verify dataset rights before sharing derived weights. No completed training is claimed by this commit.
