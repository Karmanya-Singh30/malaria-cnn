"""One-command pipeline:  python run_all.py --data-dir data/cell_images

Steps (each logged to outputs/logs/<step>.log; a step is skipped if its output already exists, unless --force):
  1 preflight        Python/package/dataset checks
  2 check_dataset    structure, readability, class counts, duplicates, split preview
  3 train_cnn        train the lightweight CNN on the train split (validation used for early stopping)
  4 evaluate_cnn     ONE evaluation on the untouched test split: metrics, plots, Grad-CAM samples, latency
  5 tflite           TensorFlow Lite conversion + quantisation study (failures are recorded, not fatal)
  6 baseline         MobileNetV2 transfer-learning baseline: train + evaluate (needs internet for ImageNet weights;
                     a failure is recorded and the comparison stays marked incomplete)
  7 report           editable CA-3 DOCX built ONLY from the files produced above

Options: --dev-fraction 0.1 (quick trial, separate run names *_dev), --skip-baseline, --skip-tflite, --force, --epochs N.
The process exits non-zero if a REQUIRED step (1-4, 7) fails; optional steps (5, 6) are reported as failed/skipped.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "outputs" / "logs"
REPORTS = ROOT / "outputs" / "reports"
MODELS = ROOT / "models"


def run_step(name: str, cmd: list[str]) -> int:
    """Run a command, mirroring output to the console and to outputs/logs/<name>.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    print(f"\n=== [{name}] {' '.join(cmd)}\n    (log: {log_path})", flush=True)
    env_cmd = [sys.executable, "-X", "utf8", *cmd]
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(env_cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


def preflight(data_dir: str) -> list[str]:
    problems: list[str] = []
    if sys.version_info < (3, 11):
        problems.append(f"Python {platform.python_version()} is too old; install Python 3.12 or 3.13.")
    if sys.version_info >= (3, 14):
        problems.append(f"Python {platform.python_version()} may not be supported by TensorFlow yet; install Python 3.12 or 3.13.")
    for mod in ("tensorflow", "keras", "numpy", "pandas", "sklearn", "PIL", "matplotlib", "seaborn", "yaml", "docx"):
        try:
            __import__(mod)
        except ImportError:
            problems.append(f"Missing package '{mod}'. Run: pip install -r requirements.txt")
    sys.path.insert(0, str(ROOT))
    try:
        from src.data_loader import DatasetError, resolve_dataset_root

        root = resolve_dataset_root(data_dir)
        print(f"Dataset root found: {root}")
    except Exception as exc:  # noqa: BLE001
        problems.append(str(exc))
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        print("Device:", "GPU " + ", ".join(g.name for g in gpus) if gpus else "CPU only (this is fine, just slower)")
        print(f"Python {platform.python_version()} | TensorFlow {tf.__version__} | {platform.platform()}")
    except Exception:  # noqa: BLE001
        pass
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/cell_images")
    p.add_argument("--dev-fraction", type=float, default=None, help="Use this fraction of each split (quick trial, e.g. 0.1)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-tflite", action="store_true")
    p.add_argument("--force", action="store_true", help="Redo steps even if their outputs exist (overwrites test metrics)")
    a = p.parse_args()

    suffix = "_dev" if a.dev_fraction else ""
    cnn, base = f"malaria_cnn{suffix}", f"malaria_mobilenetv2{suffix}"
    results: dict[str, str] = {}
    started = time.time()

    problems = preflight(a.data_dir)
    if problems:
        print("\nPREFLIGHT FAILED:")
        for item in problems:
            print("  -", item)
        return 2
    results["preflight"] = "ok"

    common = ["--data-dir", a.data_dir]
    train_extra = (["--dev-fraction", str(a.dev_fraction)] if a.dev_fraction else []) + (["--epochs", str(a.epochs)] if a.epochs else []) + (["--batch-size", str(a.batch_size)] if a.batch_size else [])
    force_extra = ["--rebuild-splits"] if a.force else []

    def required(name: str, cmd: list[str]) -> bool:
        rc = run_step(name, cmd)
        results[name] = "ok" if rc == 0 else f"FAILED (exit {rc}), see outputs/logs/{name}.log"
        return rc == 0

    def optional(name: str, cmd: list[str]) -> bool:
        rc = run_step(name, cmd)
        results[name] = "ok" if rc == 0 else f"failed (exit {rc}), see outputs/logs/{name}.log - recorded as incomplete"
        return rc == 0

    ok = required("check_dataset", ["scripts/check_dataset.py", *common, "--near-duplicates", *force_extra])

    def trained(run: str) -> bool:
        return (REPORTS / f"{run}_run_info.json").is_file() and (MODELS / f"{run}.keras").is_file()

    def evaluated(run: str) -> bool:
        return (REPORTS / f"{run}_test_metrics.json").is_file()

    if ok:
        if trained(cnn) and not a.force:
            results["train_cnn"] = "skipped (already trained; use --force to retrain)"
        else:
            ok = required("train_cnn", ["-m", "src.train", *common, "--run-name", cnn, *train_extra, *force_extra])
    if ok:
        if evaluated(cnn) and not a.force:
            results["evaluate_cnn"] = "skipped (test set already evaluated once; use --force to overwrite)"
        else:
            ok = required("evaluate_cnn", ["-m", "src.evaluate", *common, "--run-name", cnn, *(["--force"] if a.force else [])])

    if ok and not a.skip_tflite:
        if (REPORTS / f"{cnn}_tflite_results.json").is_file() and not a.force:
            results["tflite"] = "skipped (already measured; use --force to redo)"
        else:
            optional("tflite", ["scripts/convert_tflite.py", *common, "--run-name", cnn])
    elif a.skip_tflite:
        results["tflite"] = "skipped by option"

    if ok and not a.skip_baseline:
        if trained(base) and evaluated(base) and not a.force:
            results["baseline"] = "skipped (already done)"
        else:
            good = optional("baseline_train", ["-m", "src.train", *common, "--model", "mobilenetv2", "--run-name", base, *train_extra, *force_extra])
            if good:
                optional("baseline_evaluate", ["-m", "src.evaluate", *common, "--run-name", base, *(["--force"] if a.force else [])])
            results["baseline"] = "ok" if good and results.get("baseline_evaluate") == "ok" else "incomplete (see baseline_*.log); report marks comparison as incomplete"
            if not good:
                print("\nNOTE: the MobileNetV2 baseline failed. The usual cause is that the ImageNet weights could not be downloaded "
                      "(no internet / firewall). Fix the connection and re-run, or use --skip-baseline. Everything else is unaffected.")
    elif a.skip_baseline:
        results["baseline"] = "skipped by option"

    if ok:
        ok = required("report", ["scripts/build_report.py", "--run-name", cnn, "--baseline-run", base])

    summary = {"elapsed_minutes": round((time.time() - started) / 60, 1), "dev_fraction": a.dev_fraction, "steps": results}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "run_all_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ SUMMARY ================")
    for k, v in results.items():
        print(f"{k:18s} {v}")
    print(f"elapsed: {summary['elapsed_minutes']} min")
    if ok:
        print(f"\nDone. Report: outputs/reports/CA3_Report_Karmanya_Singh.docx")
        hint = f'$env:MALARIA_RUN_NAME="{cnn}"; ' if a.dev_fraction else ""
        print("Demo:   " + hint + "streamlit run app.py")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
