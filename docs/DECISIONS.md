# Decisions made without asking (autopilot run, 21 Oct 2026)

| # | Phase | Decision | Why |
|---|---|---|---|
| 1 | 0 | Work on `master`. | No `main` branch exists; `master` is the only branch. |
| 2 | 0 | "Figs 4-5" = the app screenshots (Figures 7-10 in the current report). | Report figure 4/5 are the confusion matrix and ROC, which are not screenshots. |
| 3 | 0 | Use `scripts/build_report.py`. | `build_ieee.py` does not exist. |
| 4 | Skills | Used installed: vectorlab-ux-skills (ux-audit, viewports, reduced-motion, labels), design:accessibility-review. | Already installed. |
| 5 | Skills | Skipped `test-driven-development` and `playwright-cli`. | Not in the installed list and not offered by the marketplace in this session. Tests written first by hand; browser checks done with Python Playwright / the built-in browser instead. |
| 6 | 2 | Treated 44 px as the touch-target size and 4.5:1 as the text contrast floor. | No `.ux-profile.md`; catalog defaults / WCAG 2.1 AA. |
| 7 | 2 | Left the width/left/blur animations as "nice to have". | Prompt says do not restyle; reduced-motion already disables them. |
| 8 | 3 | `load_trained_model` now accepts only `.keras` files and loads with `safe_mode=True`. Test added first (`test_load_rejects_non_keras_files`). | The app's "Model file" box takes any typed path. Does not touch weights or inference. Test count is now 39, not 38. |
| 9 | 5 | Used the Claude built-in browser for click-throughs; bad-file and upload tests feed a file to the uploader with JavaScript. | No playwright-cli; the browser tool has no file picker. |
| 10 | 5 | Added `<!doctype html>`, `<meta charset="utf-8">`, viewport meta and `<html lang="en">` to `web/malaria-cell-reader.html`. | Without a charset the browser read the file as Windows-1252, so curly quotes showed as "â€œ". Layout checked unchanged at 1280 and 375 px. |
| 11 | 5 | Reverted `outputs/reports/dataset_report.json` after re-running `check_dataset.py`. | The re-run without `--near-duplicates` dropped the recorded dHash count (135). |
| 12 | 6 | Removed the "Educational prototype ... not a diagnostic device" sentence from the app fine print and the web reader; kept the calibration note. | Prompt says the footer disclaimer must be gone; the redesign had brought it back. README's top-of-file note left as is (not a footer). |
| 13 | 6 | Upload images limited to 4,096 px a side. | Blocks decompression-bomb PNGs; real cells are under 400 px. No change to inference (verify_model 4,107/4,107). |
| 14 | 6 | Left absolute paths inside generated `outputs/reports/*.json`. | They are run records, not code. |
| 15 | 7 | Report figures for the app: replace the 4 old screenshots with new ones from the bench-sheet UI, same file names, so `build_report.py` picks them up unchanged. | Keeps the report builder untouched. |
