# UI review (Phase 2) - Streamlit app, bench-sheet design

Review only, no restyle. Checked in the running app (localhost:8501, built-in browser) at 375, 768, 1024 and 1440 px, light and dark,
plus the code in `app.py`, `src/ui.py`, `assets/ui/*.css`.
Skills used: vectorlab-ux-skills ux-audit (hard gate), viewports, reduced-motion, labels; design:accessibility-review (WCAG 2.1 AA).
No `.ux-profile.md`, so catalog defaults were used (WCAG 2.1 AA, 44 px touch targets).

## Must fix
| # | Issue | Evidence | Fix |
|---|---|---|---|
| M1 | Text on the empty specimen plate ("No cell selected", "Couldn't read this file") fails contrast in light mode (WCAG 1.4.3). | Measured 3.86:1 at 14 px (`--ink-3` #6B7080 on `--field` #0E1015). Needs 4.5:1. Dark mode is fine (7+:1). | New token `--on-field` (light grey, same in both modes) for text on the dark plate. |
| M2 | Test-cell tiles are 43 x 43 px at 375 px wide, under the 44 px touch target. | `getBoundingClientRect` on `.st-key-cell_1 button` at 375 px. | Tighten the tile gap on narrow screens so tiles reach >= 44 px. |

## Nice to have (not applied)
| # | Issue | Note |
|---|---|---|
| N1 | Probability bar animates `width`, threshold mark animates `left`, cell image "settle" animates `filter: blur`. Motion skill prefers transform/opacity only. | Streamlit re-renders this HTML on every run, so the width/left transitions rarely play. `prefers-reduced-motion` already turns all three off. |
| N2 | Streamlit's own uploader buttons have icon text in their accessible name ("add icon add", "upload Upload"). | Comes from Streamlit's widget, not this project's markup. |
| N3 | Slider has no visible label element of its own; the visible "Decision threshold" heading is `aria-hidden`, and the input has `aria-label="Decision threshold"`, `aria-valuetext="0.50"`. | Screen readers get the right name; sighted users see the heading. Acceptable. |
| N4 | `ink-3` small text (tile numbers, ticks, notes) is 4.94:1 in light mode. | Passes AA; close to the line. |

## Passed
| Check | Result |
|---|---|
| No page-level horizontal scroll | `scrollWidth == innerWidth` at 375 / 768 / 1440 (light and dark) |
| Visible labels on inputs | Upload ("Or upload your own image"), model path ("Path to the trained model"); slider named via `aria-label` |
| Images have alt text | 0 images without `alt` |
| One `h1`, section headings `role=heading aria-level=2` | yes |
| Keyboard focus visible | 3 px `--stain` outline on `:focus-visible`; checked by tabbing |
| Reduced motion | `@media (prefers-reduced-motion: reduce)` disables the settle animation and all transitions |
| Errors: no blame, recovery offered | Bad file: "This file couldn't be read as an image. ... Choose a PNG or JPG of a single cell, or pick a test cell above." (`role=alert`) |
| Dark mode | Tokens switch with `prefers-color-scheme`; Streamlit theme matches |
| Banned aesthetics (glass, gradients, cartoon empty states) | none |

## Applied (Phase 4) and re-checked
| # | Change | Re-check |
|---|---|---|
| M1 | `tokens.css`: new `--on-field: #B4B9C4`; `app.css`: `.bs-plate-empty p` uses it. | 9.67:1 in light mode (was 3.86), above 7:1 in dark. |
| M2 | `app.css` (<= 640 px): tile row keeps the 8 px gap instead of the 16 px column gap. | Tiles 50 px at 375, 60 px at 768, 88 px at 1440; numbers still centred under tiles. |

No horizontal scroll after the changes: `scrollWidth == innerWidth` at 375 (light + dark), 768, 1440.
