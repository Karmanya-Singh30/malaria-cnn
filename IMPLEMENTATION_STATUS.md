# Implementation status

**Status: complete.** The full pipeline was run end to end on the real NIH/NLM malaria cell dataset (27,558 images) on
Windows 11, Intel CPU (16 threads, no GPU), Python 3.12.4, TensorFlow 2.18.0. `run_all.py` finished every step in 37.1 minutes
(`outputs/reports/run_all_summary.json`).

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
- Models: `models/malaria_cnn.keras`, `models/malaria_mobilenetv2.keras`, four `.tflite` variants.
- Figures (`outputs/figures/`): loss/accuracy curves, confusion matrices, ROC curves and Grad-CAM samples for both models; architecture diagram.
- Report: `outputs/reports/CA3_Report_Karmanya_Singh.docx`, built by `scripts/build_report.py` entirely from the output files.
- Streamlit demo: `streamlit run app.py`.
- Viva notes: `docs/VIVA_NOTES.md`.

## Final fixes (21 Oct 2026)
- Report: TFLite latency column was empty because of a wrong JSON key (`latency.mean_ms` instead of `latency_median_ms`); fixed.
- Report: Discussion, abstract and conclusion now use the measured numbers (training behaviour, error analysis by patient,
  threshold trade-off, Grad-CAM observations, baseline and TFLite comparison).
- References [6]-[8] verified (Liang et al., IEEE BIBM 2016, pp. 493-496, doi:10.1109/BIBM.2016.7822567; Ioffe & Szegedy, ICML 2015,
  PMLR 37:448-456; Kingma & Ba, ICLR 2015). All references are now verified.
- `build_report.py` reads the parameter count from the metrics file, so the report can be rebuilt without TensorFlow.

## Known limitations (stated in the report)
- Patient grouping uses a filename heuristic, not the official cell-to-patient CSVs.
- MobileNetV2 base was frozen (not fine-tuned); pruning was not implemented.
- The threshold sweep in the report is illustrative (computed on the test set); a deployment threshold should be chosen on validation data.
- Single dataset, pre-segmented cells, no clinical validation.
