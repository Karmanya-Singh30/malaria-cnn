# Final report - autopilot run, 21 Oct 2026

## What changed this run
- **Report:** retook the 4 app screenshots from the running bench-sheet UI (report Figures 7-10); rebuilt the report with `scripts/build_report.py`;
  saved `outputs/reports/CA3_Report_Karmanya_Singh_IEEE.docx` and `.pdf` (16 pages, PDF exported by Microsoft Word).
- **README:** new "Running the app locally" steps for the bench-sheet UI and the offline web reader; test count updated to 41; report file names.
- **App fixes (UI review "must fix"):** empty specimen text contrast 3.86:1 -> 9.67:1 (new `--on-field` token); test-cell tiles 43 -> 50 px at 375 px wide.
- **Security fixes:** model path accepts only `.keras` files, loaded with `safe_mode=True`; uploads over 4,096 px a side are refused before decoding.
- **Footer disclaimer removed again** from the app fine print and the web reader (the redesign had brought it back).
- **Web reader bug:** added doctype and `<meta charset="utf-8">`; quotes were showing as "â€œ".
- **Tests:** 3 new (written first): `.keras`-only model loading, oversized upload, no footer disclaimer. 41 passed in both Pythons.
- **Docs:** `docs/STATUS.md`, `docs/DECISIONS.md`, `docs/UI_REVIEW.md`, `docs/SECURITY_REVIEW.md`, this file.
- Model weights, data split and inference numbers unchanged (`verify_model.py`: 4,107 / 4,107, max diff 0.00000).

## How to run
Double-click `START_APP.bat`, open <http://localhost:8501>, click a test cell or upload an image. Offline: open `web/malaria-cell-reader.html`.

## Skills
| Skill | Status |
|---|---|
| vectorlab-ux-skills: ux-audit, viewports, reduced-motion, labels | used (installed) |
| design:accessibility-review | used (installed) |
| test-driven-development | skipped: not installed, no marketplace match. Tests were still written first by hand. |
| playwright-cli | skipped: not installed, no marketplace match. Used the built-in browser for click-throughs, and Python Playwright (in Claude's workspace, same code and model) for the report screenshots. |

## Blocked
Nothing.

## Notes (not blockers)
- Branch is `master`, not `main`. Committed there; not pushed.
- Generated JSON in `outputs/reports/` still contains absolute `C:\Users\...` paths (run records, left as is).
- UI "nice to have" items are listed in `docs/UI_REVIEW.md` and were not applied.

## What is left
Nothing.

## Heads-up: another Claude session worked in this folder at the same time
Commit `a2d2980` (23:47, session `01UNrNyYnCHY3p8Uz9tgtcB9`, message "Install bench-sheet UI redesign and offline web reader") was **not made by this run**.
It swept up this run's in-progress edits and also added ~48 lines to `assets/ui/app.css`: entrance animations, a shimmer skeleton, unslashed zeros, and phone tile/plate layout.
This run did not review those additions. Two things to know:
- They restyle motion, which the brief said not to do. Reduced motion still turns them off.
- The report screenshots (Figs 7-10) were taken before them, so they show slashed zeros ("0.50").
Keep or revert `a2d2980`'s `app.css` hunk as you prefer (`git show a2d2980 -- assets/ui/app.css`).
