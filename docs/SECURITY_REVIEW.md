# Security review (Phase 6, 21 Oct 2026)

Scope: local-only Streamlit app (`server.address = "localhost"`), the offline web reader, and what is committed to git.

| Area | Finding | Action |
|---|---|---|
| Network exposure | App listens on `localhost:8501` only; usage stats off. | None needed. |
| File upload: type and size | `type=["png","jpg","jpeg"]`, `maxUploadSize = 10` MB. Content is opened with Pillow; bad bytes give a friendly error (`role=alert`), checked in the browser with an 8-byte fake PNG. | None needed. |
| File upload: decompression bomb | **Fixed.** A small PNG could declare a huge pixel size; nothing stopped it before decoding. | `to_pil` now refuses images over 4,096 px a side before decoding and also catches `DecompressionBombError`. Test: `test_oversized_upload_rejected_before_decoding`. `verify_model.py` still 4,107 / 4,107. |
| File names in HTML | Upload names are escaped (`html.escape`) before going into the page. | None needed. |
| `model_path` field | **Fixed.** Any typed path was passed to `keras.saving.load_model`. | Only `.keras` files are accepted and they load with `safe_mode=True` (blocks arbitrary-code Lambda layers). Test: `test_load_rejects_non_keras_files`. Checked in the browser: typing `models\README.md` shows "The model file couldn't be loaded." |
| Secrets in git | No `.env`, `secrets.toml`, keys, tokens or passwords in tracked files; `.gitignore` covers them. No `.keras`, `.tflite` or `.zip` tracked. | None needed. |
| Absolute paths in committed code | None in `.py`, `.bat`, `.ps1`, `.toml`, `.css`, `.html`. | None needed. |
| Absolute paths in committed outputs | Generated JSON in `outputs/reports/` (run info, metrics, TFLite results, dataset report) records `C:\Users\Karmanya\...` paths. | Not changed: these are recorded results, and rewriting them would alter the run record. Logged in DECISIONS.md. |
| Footer disclaimer | **Was back.** The bench-sheet redesign reintroduced "Educational prototype ... not a diagnostic device" in the app fine print and the web reader footer (it had been removed in `c31b4d2`). | Sentence removed from both; the "probabilities are not calibrated" note stays. Test: `test_no_footer_disclaimer`. Streamlit's own footer/menu stay hidden. |
