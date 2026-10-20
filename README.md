# Lightweight, Explainable CNN for Malaria Parasite Detection
*Automated, low-cost screening of blood-smear images for resource-limited healthcare settings.*

B.Tech AI & ML, Deep Learning Lab, CA-3 | Karmanya Singh (PRN 24070126079) | Symbiosis Institute of Technology, Pune

> **Educational research prototype. Not a clinically validated diagnostic system.** It is not a substitute for
> microscopy, laboratory testing or professional diagnosis.

## 0. Quick start (Windows PowerShell, one command)
1. Install Python 3.12 (or 3.13) from python.org with "Add python.exe to PATH" ticked.
2. Extract the NIH dataset so you have `data\cell_images\Parasitized\` and `data\cell_images\Uninfected\` (a nested `cell_images\cell_images` folder is fine).
3. In PowerShell, inside this project folder:
```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_ME.ps1                 # full run
powershell -ExecutionPolicy Bypass -File .\RUN_ME.ps1 -DevFraction 0.1  # optional 10% trial first
```
This creates `.venv`, installs `requirements.txt`, then runs `run_all.py`: dataset check, CNN training, one test-set evaluation (metrics, plots,
Grad-CAM samples), TFLite study, MobileNetV2 baseline (needs internet for ImageNet weights; if it fails the comparison is marked incomplete) and the DOCX report.
Per-step logs are in `outputs/logs/`; results in `outputs/reports/` and `outputs/figures/`; the model is `models/malaria_cnn.keras`.
Then start the demo: `.\.venv\Scripts\streamlit run app.py`.
Portable equivalent (any OS): `python -m venv .venv`, activate it, `pip install -r requirements.txt`, `python run_all.py --data-dir data/cell_images`.
Re-running skips finished steps; `--force` redoes them (the test set is otherwise evaluated only once per run).

## Results (real NIH dataset, patient-disjoint test set of 4,107 cells)
| Model | Params | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| Lightweight CNN | 295k | 0.964 | 0.944 | 0.982 | 0.988 |
| MobileNetV2 (frozen base) | 2.26M | 0.923 | 0.940 | 0.908 | 0.976 |

TFLite int8: 301 KiB, test accuracy 0.9635, about 0.5 ms/image on CPU. Details: `IMPLEMENTATION_STATUS.md` and the report.

## 1. Overview
A compact CNN classifies segmented red-blood-cell images as **Parasitized** or **Uninfected**. Predictions are explained
with **Grad-CAM**, evaluated on a held-out test split, and the model can be exported to **TensorFlow Lite** to study
deployment cost. A **Streamlit** app runs the saved model on uploaded images.

**Contribution (stated modestly):** the layers are standard. The work is the *combined, measured evaluation* of
(i) a lightweight classifier, (ii) Grad-CAM explainability and (iii) deployment efficiency (size, latency, quantisation),
using a leakage-aware data split.

## 2. Problem statement and objectives
Microscopy-based malaria diagnosis depends on scarce expert time. Objectives: (1) build and train a lightweight CNN;
(2) evaluate it rigorously (sensitivity matters most in screening); (3) explain predictions with Grad-CAM;
(4) compare against a MobileNetV2 baseline; (5) measure TFLite/quantisation trade-offs; (6) ship a reproducible demo.

## 3. Dataset
NIH/NLM Malaria Cell Images: segmented cells from thin blood smears, `Parasitized/` and `Uninfected/`.
Official page: <https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html>.
The URL in the original brief redirects to the NLM downloads index, where the data is listed under *Malaria Screener*.
**Download manually** and extract (details in `data/README.md`):

```
data/cell_images/
  Parasitized/*.png
  Uninfected/*.png
```
The widely cited count is 27,558 images, but **this project reports only the counts its code discovers**:
`python scripts/check_dataset.py --data-dir data/cell_images` (checks structure, readability, class balance,
exact duplicates; `--near-duplicates` adds a perceptual-hash check). The dataset is never committed to Git.

### Data leakage (important)
NLM provides patient-ID to cell mapping CSVs, so cells from the same patient are correlated. A random image-level split
can put the same patient in train and test and give optimistic results. This project therefore:
* groups images by the leading `C<number>` token of the filename (e.g. `C33P1thinF_...` and `C1_thinF_...` both map to a patient/slide key)
  and uses a **stratified group split** (`StratifiedGroupKFold`) so no group crosses splits;
* falls back to an image-level split **with a loud warning** if fewer than 90% of filenames match;
* removes val/test files that are byte-identical (MD5) to files in earlier splits.

**Limitation / to verify:** the filename pattern is a heuristic written from the commonly seen naming scheme. It has **not**
been checked against the real dataset in this build (the build sandbox could not reach NLM). Run `check_dataset.py` and
confirm `group_match_fraction` is about 1.0 and `n_groups` is plausible; cross-check against NLM's patient-ID CSVs if in doubt.
Split ratios are approximate (about 70/15/15) because whole groups are assigned; actual ratios are printed and saved.

## 4. Prerequisites and setup
Python 3.11-3.13 (verified on 3.13). About 4 GB RAM is enough at 64x64 (set `data.cache_in_memory: false` if memory is tight). GPU optional.

PowerShell (Windows):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```
Portable (bash/zsh):
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
Native Windows TensorFlow runs on CPU only; use WSL2 for GPU. The code detects the device and logs it.

## 5. Run order
```bash
python scripts/check_dataset.py --data-dir data/cell_images        # 1. validate data
python -m src.train --data-dir data/cell_images --smoke            # 2. pipeline check only (tiny, meaningless numbers)
python -m src.train --data-dir data/cell_images --dev-fraction 0.1 # 3. fast development run
python -m src.train --data-dir data/cell_images                    # 4. full training -> models/malaria_cnn.keras
python -m src.evaluate --run-name malaria_cnn --data-dir data/cell_images   # 5. test-set evaluation (once)
python -m src.train --data-dir data/cell_images --model mobilenetv2          # 6. optional baseline (needs internet for ImageNet weights)
python -m src.evaluate --run-name malaria_mobilenetv2 --data-dir data/cell_images
python scripts/convert_tflite.py --run-name malaria_cnn --data-dir data/cell_images   # 7. optional TFLite study
streamlit run app.py                                                # 8. demo
python -m pytest -q                                                 # tests
```
PowerShell users run the same commands (paths with `/` also work). Useful flags: `--epochs --batch-size --learning-rate --image-size --seed --config`.
`--smoke` writes to `outputs/smoke/` and `models/smoke_*` so it can never be mistaken for a real run. The baseline reuses the saved split file
(`outputs/reports/splits_seed42.csv`), so both models see identical partitions. `evaluate` refuses to overwrite existing test metrics without `--force`
(the test set is meant to be used once; do not tune on it).

Outputs: `models/*.keras`; `outputs/reports/*_run_info.json`, `*_history.csv`, `*_test_metrics.json`, `*_test_predictions.csv`, `*_classification_report.txt`;
`outputs/figures/*_{loss,accuracy}_curve.png`, `*_confusion_matrix.png`, `*_roc_curve.png`, `*_gradcam_samples.png`.

## 6. Preprocessing and augmentation
RGB decode, bilinear antialiased resize to a square (default 64 px, configurable). Pixels stay in [0,255] in the pipeline; normalisation is the first
**model layer**, so training, evaluation, app, Grad-CAM and TFLite share identical preprocessing. Training-only augmentation: flips, rotation (about +/-14 degrees),
zoom (10%), brightness (10%). No hue/stain distortion or heavy warps, because colour and shape carry the signal. Validation/test are never augmented.

## 7. Model architecture (`src/model.py`, default 64x64x3 input, about 295k parameters as built)
| Stage | Purpose |
|---|---|
| Rescaling (1/255) | scale pixels inside the model |
| 4 blocks x [Conv3x3, BatchNorm, ReLU] x 2, widths 16/32/64/128 | Conv extracts local patterns; BN stabilises training; ReLU adds non-linearity |
| MaxPool 2x2 after blocks 1-3 | downsample, add small-shift tolerance, cut compute (none after the last block, keeping resolution for Grad-CAM) |
| GlobalAveragePooling | one number per feature map; avoids a large dense layer |
| Dropout 0.3 + L2 1e-4 | regularisation |
| Dense(1) `logits` then sigmoid | P(Parasitized); loss = binary cross-entropy |

Optimiser Adam (lr 1e-3) with early stopping, best-model checkpointing and ReduceLROnPlateau, all keyed on **validation** loss.
Class weights are applied automatically only if the training split is imbalanced (ratio > 1.2).
Baseline: MobileNetV2 (frozen ImageNet backbone + same head). ImageNet weights are downloaded on first use; use `--mobilenet-weights none` offline.
Using 64 px with weights tied to larger inputs is a trade-off for student hardware; raise `--image-size` (e.g. 96) if resources allow, and report it.

## 8. Grad-CAM (`src/gradcam.py`)
Gradients of the explained class's score (the pre-sigmoid logit, sign-flipped for *Uninfected*) with respect to the last convolutional feature maps are averaged
per channel and used to weight those maps; ReLU and normalisation give a heat-map that is upsampled and overlaid on the original cell. The last 4-D layer is
found automatically (or set with `layer_name`). Missing gradients, bad layers, wrong shapes and NaN inputs raise `GradCAMError`.
**Grad-CAM shows which regions influenced the model's output. It does not prove the model is medically correct or that highlighted regions are biologically meaningful.**

## 9. Metrics (positive class = Parasitized)
Accuracy = (TP+TN)/N. Precision = TP/(TP+FP). Recall/sensitivity = TP/(TP+FN). Specificity = TN/(TN+FP). F1 = harmonic mean of precision and recall.
ROC-AUC = ranking quality across thresholds (omitted if the test set has one class). Undefined metrics are saved as `null`, never invented.
A **false negative** (missed infection) is the costlier error in screening; a **false positive** causes unnecessary confirmatory testing. The decision threshold
(default 0.5) is configurable; if you tune it, tune on validation data only.
Latency = median of timed single-image forward passes (batch 1, after warm-up) and the hardware/TensorFlow version are saved alongside it. Model size = file size on disk.

## 10. TensorFlow Lite study
`scripts/convert_tflite.py` converts to float32, dynamic-range int8, float16 and full-integer int8 (calibrated on 200 training images), evaluates each on the
real test split, and records failures honestly in `outputs/reports/*_tflite_results.json`. Pruning was not implemented.

## 11. Troubleshooting
* *"Dataset folder not found" / "Could not find both sub-folders"*: check `--data-dir`, see `data/README.md`.
* *Out of memory*: lower `--batch-size`, set `cache_in_memory: false`, or use `--dev-fraction`.
* *Model not found / cannot be loaded in the app*: train first; keep TensorFlow/Keras versions as in `requirements.txt`.
* *Slow training*: use `--dev-fraction 0.1` first, or `--image-size 48`.
* *MobileNetV2 weights fail to download*: use `--mobilenet-weights none` (and report it).
* *PowerShell activation blocked*: `Set-ExecutionPolicy -Scope Process Bypass`.

## 12. Limitations and future scope
Single public dataset of segmented cells (not whole slides); no external validation; group key is a filename heuristic; one species/stain setting; probabilities are not
calibrated; no clinical validation. Future work: patient-level verification via NLM mapping CSVs, calibration, external datasets (e.g. other smear/smartphone sources),
whole-slide detection, pruning/quantisation-aware training, on-device Android testing.

## 13. References
* Dataset: NIH/NLM Malaria Screener datasheet (URL above). Rajaraman S. et al., "Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite
  detection in thin blood smear images", *PeerJ* 6:e4568 (2018): title confirmed on the NLM page; confirm volume/pages on the publisher page before final citation.
* Selvaraju R.R. et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017 (confirm on the publisher/arXiv page).
* Sandler M. et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018 (confirm on the publisher/arXiv page).

## Report and viva notes
After training and evaluation, regenerate the editable CA-3 report (it reads only the JSON/figure files produced by the scripts and
writes "Not yet measured" for anything missing):

```bash
python scripts/build_report.py            # -> outputs/reports/CA3_Report_Karmanya_Singh.docx
```
Viva preparation: `docs/VIVA_NOTES.md`. Honest status of every component: `IMPLEMENTATION_STATUS.md`.
