# Status (Phase 0, 21 Oct 2026)

| Check | Result |
|---|---|
| Branch | `master` (prompt said `main`; there is no `main` branch) |
| Working tree | clean |
| Last commits | `962da58` bench-sheet UI + offline web reader; `c31b4d2` final polish; `a1a10dd` baseline |
| `python -m pytest -q` (system Python) | 38 passed |
| `.\.venv\Scripts\python -m pytest -q` | 38 passed |

## Open items - confirmed accurate
1. **Report screenshots are old.** `outputs/figures/app_screenshot_*.png` are from 05:28 today; the bench-sheet `app.py` is from 20:22.
   In the report built by `scripts/build_report.py` they are Figures 7-10 (the prompt calls them "Figs 4-5"; same thing: the app screenshots).
2. **No IEEE-named report or PDF.** Only `outputs/reports/CA3_Report_Karmanya_Singh.docx` (05:31, old screenshots). No `build_ieee.py` exists.
3. **README run section** still says "choose **Analyse cell**" and does not describe the new UI.

# Phase 1 - model and data verification (`.venv`, TensorFlow 2.20.0 / Keras 3.15.1)

| Check | Expected | Got | Result |
|---|---|---|---|
| `check_dataset.py` image count | 27,558 | 27,558 (13,779 / 13,779) | PASS |
| Groups / filename match | 200 / 100% | 200 / 1.0 | PASS |
| Exact duplicates | 0 | 0 | PASS |
| Split source | saved file | `saved_split_file` (`splits_seed42.csv`) | PASS |
| Split sizes | 19,036 / 4,415 / 4,107 | 19,036 / 4,415 / 4,107 (139 / 30 / 31 groups) | PASS |
| `verify_model.py` | 4,107 same class | 4,107 same class, max prob diff 0.00000 | PASS |
| Parameters / input | 295,089 / 64x64x3 | 295,089 / (None, 64, 64, 3) | PASS |
| 6 sample cells are test-split files | all `test` | all 6 rows have `split=test` | PASS |
| `predict_image` vs recorded probs | 0.999 / 0.989 / 0.496 / 0.008 / 0.031 / 0.533 | 0.9990 / 0.9889 / 0.4958 / 0.0083 / 0.0307 / 0.5331 | PASS |
| App path (`explain_image`) vs `predict_image` | identical | identical on all 6 | PASS |
| App preprocessing = training | TF bilinear antialias resize + round to uint8 | `pil_to_array` uses exactly that; Grad-CAM calls `pil_to_array` | PASS |

No code or weights changed in Phase 1.

# Phase 5 - test and debug

| Check | Result |
|---|---|
| `python -m pytest -q` | 41 passed (38 + 3 new tests) |
| `.\.venv\Scripts\python -m pytest -q` | 41 passed |
| `verify_model.py` after code changes | 4,107 / 4,107 same class, max diff 0.00000 |
| START_APP.bat | starts on localhost:8501 |
| Samples 1-6 | 99.9% P / 0.8% U / 98.9% P / 3.1% U / 49.6% U (known P, flagged wrong) / 53.3% P (known U, flagged wrong); Grad-CAM shows 3 images each |
| Threshold slider (keyboard) | 0.45 flips cell 5 to Parasitized; Home clamps to 0.05, End to 0.95, with the "lowest/highest allowed cut-off" note |
| Upload (real PNG) | Uninfected 0.8%, Grad-CAM shown, tile selection cleared |
| Bad file (8 random bytes as .png) | "This file couldn't be read as an image." with recovery text |
| Expanders | both open; Model file with `models\README.md` shows "The model file couldn't be loaded." |
| Web reader, 3 tabs | Reader, Inside the network, Test results all render; no console errors; no horizontal scroll at 1280 or 375 |
| Bug found and fixed | Web reader had no charset, so quotes showed as "â€œ". Added doctype + `<meta charset="utf-8">`. |
| Console | Only `ERR_CONNECTION_REFUSED` lines logged while the app was being restarted; none after. |
