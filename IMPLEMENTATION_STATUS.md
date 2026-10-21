# Implementation status

**Status: complete.** The full pipeline was run end to end on the real NIH/NLM malaria cell dataset (27,558 images) on
Windows 11, Intel CPU (16 threads, no GPU), Python 3.12.4, TensorFlow 2.18.0. `run_all.py` finished every step in 37.1 minutes
(`outputs/reports/run_all_summary_full_run.json`; `run_all_summary.json` holds the latest, mostly-skipped re-run).

## Dataset and split (`outputs/reports/dataset_report.json`, `splits_seed42.csv`)
- 27,558 images, 13,779 per class, 0 unreadable files, 0 exact duplicates.
- 200 patient/slide groups from the filename token `^(C\d+)` (100% of files matched).
- Patient-disjoint stratified split (seed 42): train 19,036 / val 4,415 / test 4,107 images.

## Results on the held-out test set (4,107 cells, threshold 0.5)
| Model | Params | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC | File |
|---|---|---|---|---|---|---|---|
| Lightweight CNN | 295,089 | 0.9637 | 0.9441 | 0.9821 | 0.9618 | 0.9877 | 3.6 MB (.keras) |
| MobileNetV2 (frozen ImageNet base) | 2,259,265 | 0.9233 | 0.9401 | 0.9076 | 0.9222 | 0.9761 | 9.4 MB (.keras) |

CNN confusion matrix: TN 2084, FP 38, FN 111, TP 1874. 50 of the 111 false negatives come from one slide group (C182).

## TensorFlow Lite (`outputs/reports/malaria_cnn_tflite_results.json`)
| Variant | Size | Test accuracy | Median latency (CPU, batch 1) |
|---|---|---|---|
| float32 | 1153 KiB | 0.9637 | 1.26 ms |
| float16 | 582 KiB | 0.9637 | 1.15 ms |
| dynamic-range int8 | 301 KiB | 0.9635 | 0.57 ms |
| full-integer int8 | 307 KiB | 0.9645 | 0.49 ms |

## Deliverables
- Models: `models/malaria_cnn.keras`, `models/malaria_mobilenetv2.keras`, four `.tflite` variants (not in git).
- Figures (`outputs/figures/`): loss/accuracy curves, confusion matrices, ROC curves and Grad-CAM samples for both models; architecture diagram;
  four screenshots of the running app (`app_screenshot_*.png`).
- Report: `outputs/reports/CA3_Report_Karmanya_Singh.docx` (8 sections, 15 pages), built by `scripts/build_report.py` entirely from the output files.
- Local app: `START_APP.bat` -> <http://localhost:8501> (localhost only), six real held-out test cells in `assets/samples/`.
- Viva notes: `docs/VIVA_NOTES.md`.

## Verification done on the real machine (21 Oct 2026, Windows 11, Python 3.12.4)
| Check | Result |
|---|---|
| `pytest` (34 tests incl. 3 headless app tests with the real model) | 34 passed in the pinned `.venv` (TF 2.20 / Keras 3.15.1) **and** in the system Python (TF 2.18 / Keras 3.6) |
| `RUN_ME.ps1` from scratch (new `.venv`, pinned requirements) | exit 0; preflight + dataset check + report ran, finished steps skipped; results files byte-identical before/after (MD5) |
| `scripts/verify_model.py` | 4,107 / 4,107 test predictions reproduced, max probability difference < 0.00001, in both environments |
| `START_APP.bat` | starts the app; model loads (295,089 parameters) |
| `scripts/build_report.py`, `RUN_ME.ps1` syntax | OK |
| Not re-run on purpose | training, the one-time test evaluation, the TFLite study (re-running would change measured latencies) |

## Bugs found and fixed in final testing
1. **Grad-CAM crashed with the pinned Keras 3.15.1** (`TypeError: list indices must be integers`) because newer Keras returns `model.output` as a
   list for models saved by Keras 3.6. A fresh install would have had a broken app. Fixed in `src/gradcam.py` (use `model.outputs[0]`).
2. **App preprocessing differed slightly from evaluation** (PIL resize vs TensorFlow antialiased resize): up to 0.013 in probability, 2 of 4,107
   test cells changed class. `src/predict.py` now uses the same TensorFlow resize; the app now reproduces evaluation exactly. The TFLite study had
   used the old loader; its numbers are kept as measured and the report says so.
3. **The dataset check re-computed the split** and, under scikit-learn 1.9.1, described a different partition (test 4,269) than the one actually
   used (test 4,107). `scripts/check_dataset.py` now describes the saved split file; `--rebuild-splits` previews a new one.
4. `run_all.py` re-ran the TFLite study every time (overwriting latencies); it is now skipped when results exist, unless `--force`.
5. Report: TFLite latency column was empty (wrong JSON key); discussion, dataset section and references completed from the real files.

## Known limitations (stated in the report)
- Patient grouping uses a filename heuristic, not the official cell-to-patient CSVs.
- MobileNetV2 base was frozen (not fine-tuned); pruning was not implemented.
- 135 possible near-duplicates (dHash) across splits were reported, not removed.
- The TFLite study used the earlier PIL image loader (see bug 2).
- The threshold sweep in the report is illustrative (computed on the test set); a deployment threshold should be chosen on validation data.
- Single dataset, pre-segmented cells, no clinical validation.
