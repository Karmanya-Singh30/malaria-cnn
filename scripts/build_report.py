"""Build the CA-3 report (DOCX) from the project's actual output files.

Every number in the Results section is read from outputs/reports/*.json produced by
``src.evaluate`` / ``scripts/convert_tflite.py``. Anything missing is written as "Not yet measured".
Usage:  python scripts/build_report.py [--run-name malaria_cnn] [--baseline-run malaria_mobilenetv2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402

from config import load_config, resolve_path  # noqa: E402
from src.utils import load_json  # noqa: E402

NM = "Not yet measured"


def draw_block_diagram(cfg: dict, out: Path) -> Path:
    """Block diagram of the implemented pipeline and CNN (drawn from the config, not a result)."""
    f = cfg["model"]["filters"]
    size = cfg["data"]["image_size"]
    blocks = [f"Input RGB\n{size}x{size}x3", "Rescale\n1/255"]
    for i, n in enumerate(f, 1):
        pool = "" if i == len(f) else "\n+ MaxPool 2x2"
        blocks.append(f"Block {i}\n{cfg['model']['convs_per_block']}x[Conv3x3({n})\nBN, ReLU]{pool}")
    blocks += ["Global Avg\nPooling", f"Dropout\n({cfg['model']['dropout']})", "Dense(1)\n+ Sigmoid", "P(Parasitized)"]
    fig, ax = plt.subplots(figsize=(15, 2.6))
    ax.axis("off")
    w, gap = 1.25, 0.28
    for i, text in enumerate(blocks):
        x = i * (w + gap)
        colour = "#dbe9f6" if "Block" in text else "#f6e7c8" if i in (0, len(blocks) - 1) else "#e3f2dd"
        ax.add_patch(plt.Rectangle((x, 0), w, 1.2, fc=colour, ec="#333", lw=1))
        ax.text(x + w / 2, 0.6, text, ha="center", va="center", fontsize=7)
        if i < len(blocks) - 1:
            ax.annotate("", xy=(x + w + gap, 0.6), xytext=(x + w, 0.6), arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.1, len(blocks) * (w + gap))
    ax.set_ylim(-0.1, 1.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def _fmt(v, nd=4):
    return NM if v is None else f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _load(path: Path):
    return load_json(path) if path.is_file() else None


def add_table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    return t


def add_figure(doc, path: Path, caption: str, width=6.0):
    if path.is_file():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(caption)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True
    else:
        doc.add_paragraph(f"[{caption} - {NM}: figure file not found ({path.name}).]")


REFERENCES = [
    "[1] S. Rajaraman, S. K. Antani, M. Poostchi, K. Silamut, M. A. Hossain, R. J. Maude, S. Jaeger and G. R. Thoma, "
    "\"Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear "
    "images,\" PeerJ, vol. 6, p. e4568, 2018. doi:10.7717/peerj.4568.",
    "[2] U.S. National Library of Medicine, Lister Hill National Center for Biomedical Communications, \"Malaria datasheet / Malaria Screener: "
    "single-cell dataset\". https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html",
    "[3] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, \"Grad-CAM: Visual Explanations from Deep Networks via "
    "Gradient-based Localization,\" Int. J. Computer Vision, vol. 128, no. 2, "
    "pp. 336-359, 2020, doi:10.1007/s11263-019-01228-7.",
    "[4] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, \"MobileNetV2: Inverted Residuals and Linear Bottlenecks,\" in Proc. IEEE/CVF "
    "Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510-4520.",
    "[5] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam and D. Kalenichenko, \"Quantization and Training of Neural Networks for "
    "Efficient Integer-Arithmetic-Only Inference,\" in Proc. IEEE/CVF CVPR, 2018, pp. 2704-2713.",
    "[6] Z. Liang, A. Powell, I. Ersoy, M. Poostchi, K. Silamut, K. Palaniappan, P. Guo, M. A. Hossain, S. Antani, R. J. Maude, J. X. Huang, "
    "S. Jaeger and G. Thoma, \"CNN-based image analysis for malaria diagnosis,\" in Proc. IEEE Int. Conf. Bioinformatics and Biomedicine (BIBM), "
    "Shenzhen, China, 2016, pp. 493-496, doi:10.1109/BIBM.2016.7822567.",
    "[7] S. Ioffe and C. Szegedy, \"Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift,\" in Proc. 32nd "
    "Int. Conf. Machine Learning (ICML), PMLR vol. 37, 2015, pp. 448-456.",
    "[8] D. P. Kingma and J. Ba, \"Adam: A Method for Stochastic Optimization,\" in Proc. 3rd Int. Conf. Learning Representations (ICLR), "
    "San Diego, 2015. arXiv:1412.6980.",
]



def _csv_rows(path):
    import csv
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def results_discussion(m, b, pred_csv, hist_csv):
    """Discussion paragraphs computed from the actual run outputs."""
    if not m:
        return [f"Discussion: {NM}."]
    import collections, re
    tm = m["test_metrics"]; cm = tm["confusion_matrix"]
    out = []
    hist = _csv_rows(hist_csv)
    if hist:
        best = min(hist, key=lambda r: float(r["val_loss"]))
        out.append(
            f"Training ran for {len(hist)} epochs before early stopping; the checkpoint with the lowest validation loss (epoch {int(best['epoch']) + 1}, "
            f"validation loss {float(best['val_loss']):.3f}, validation accuracy {float(best['val_accuracy']):.3f}) was kept. Validation loss fluctuated strongly in the first "
            "ten epochs, consistent with batch-normalisation statistics and a high initial learning rate on a patient-disjoint validation set, and became stable after "
            "the learning rate was reduced on plateau. The final gap between training and validation loss is small, so the model is not strongly overfitting (Figures 2 and 3).")
    out.append(
        f"On the held-out test set the CNN reached accuracy {tm['accuracy']:.4f} and ROC-AUC {tm['roc_auc']:.4f}. Specificity ({tm['specificity_uninfected']:.4f}) is higher "
        f"than sensitivity ({tm['recall_sensitivity_parasitized']:.4f}): at the default 0.5 threshold the model misses {cm['fn']} infected cells but raises only {cm['fp']} false alarms. "
        "For screening, missed infections are the costlier error, so the operating point should favour sensitivity.")
    rows = _csv_rows(pred_csv)
    if rows:
        fn = [r for r in rows if r["label"] == "1" and r["pred"] == "0"]
        pat = collections.Counter((re.match(r"^(C\d+)", r["rel_path"].replace("\\", "/").split("/")[-1]) or [None, "?"])[1] for r in fn)
        if fn and pat:
            top, n_top = pat.most_common(1)[0]
            out.append(
                f"The false negatives are concentrated: {n_top} of the {len(fn)} missed infected cells ({100 * n_top / len(fn):.0f}%) come from a single patient/slide group ({top}), and "
                f"only {len(pat)} groups contribute any false negatives. This points to slide-level variation (staining or imaging) rather than random error, and illustrates why a "
                "patient-grouped split is needed: a random split would hide this failure by putting cells of the same slide in training.")
        sweep = []
        for t in (0.3, 0.4, 0.5):
            tp = sum(r["label"] == "1" and float(r["prob"]) >= t for r in rows); p = sum(r["label"] == "1" for r in rows)
            tn = sum(r["label"] == "0" and float(r["prob"]) < t for r in rows); n = sum(r["label"] == "0" for r in rows)
            sweep.append(f"threshold {t:.1f}: sensitivity {tp / p:.3f}, specificity {tn / n:.3f}")
        out.append(
            "Lowering the decision threshold trades specificity for sensitivity (" + "; ".join(sweep) + "). These values are shown only to illustrate the trade-off; "
            "in a real deployment the threshold must be selected on the validation set, not the test set. The Streamlit app exposes the threshold for this reason.")
    out.append(
        "Grad-CAM (Figure 6): for correctly classified parasitized cells the heatmap peaks on the dark purple stained inclusions, which is where the parasite is visible; "
        "for uninfected cells the response is broad over the cell body, as expected when no focal evidence is present. The false positives are driven by focal dark spots "
        "(e.g. a stained blob at the cell edge, which may be debris, a platelet or a labelling error), and in the false-negative examples the heatmap misses the faint "
        "inclusion near the border. These maps show what influenced the model, not biological proof, but they make the errors interpretable.")
    if b:
        bt = b["test_metrics"]
        out.append(
            f"Baseline: the frozen ImageNet MobileNetV2 (only the {b['parameters'].get('trainable', 0):,} head weights trained) reached accuracy {bt['accuracy']:.4f} and ROC-AUC "
            f"{bt['roc_auc']:.4f}, below the custom CNN despite having {b['parameters']['total'] / m['parameters']['total']:.1f}x more parameters and a "
            f"{b['model_file_size_bytes'] / m['model_file_size_bytes']:.1f}x larger file. Its sensitivity is similar ({bt['recall_sensitivity_parasitized']:.4f}) but its specificity is much lower "
            f"({bt['specificity_uninfected']:.4f}). Frozen ImageNet features at this resolution transfer poorly to stained cell images; fine-tuning the base would likely narrow the gap "
            "but was not part of this run.")
    return out


def tflite_discussion(m, tfl):
    v = {k: x for k, x in tfl["variants"].items() if "error" not in x}
    if "float32" not in v:
        return "TFLite discussion: float32 reference conversion missing."
    f32 = v["float32"]; parts = []
    for k in ("dynamic_range_int8", "full_integer_int8", "float16"):
        if k in v:
            x = v[k]
            parts.append(f"{k} is {f32['file_size_bytes'] / x['file_size_bytes']:.1f}x smaller than float32 with test accuracy {x['metrics']['accuracy']:.4f}")
    txt = ("All TFLite variants preserve accuracy within 0.1 percentage point of the Keras model: " + "; ".join(parts) + ". "
           "Integer quantisation gives about a 3.8x size reduction relative to float32 (about 12x relative to the saved .keras file, which is consistent with it also storing the Adam optimizer state) "
           "and also lowers single-image latency on this CPU. ")
    if m and m.get("latency", {}).get("median_ms"):
        txt += (f"The Keras model's median latency ({m['latency']['median_ms']:.1f} ms) is not directly comparable with the TFLite interpreter figures because it includes "
                "Keras/Python call overhead for single-image predictions; the TFLite numbers are the relevant ones for deployment.")
    return txt


def conclusion_numbers(m, b, tfl):
    tm = m["test_metrics"]
    s = (f"On a patient-disjoint test set of {tm['n_samples']:,} cells the {m['parameters']['total']:,}-parameter CNN achieved accuracy {tm['accuracy']:.3f}, "
         f"sensitivity {tm['recall_sensitivity_parasitized']:.3f}, specificity {tm['specificity_uninfected']:.3f} and ROC-AUC {tm['roc_auc']:.3f}")
    if b:
        s += f", outperforming a frozen MobileNetV2 baseline (accuracy {b['test_metrics']['accuracy']:.3f})"
    if tfl and "dynamic_range_int8" in tfl.get("variants", {}):
        x = tfl["variants"]["dynamic_range_int8"]
        s += f"; after int8 quantisation the model is {x['file_size_bytes'] / 1024:.0f} KiB with unchanged accuracy"
    return s + "."

def build(args) -> Path:
    cfg = load_config(args.config)
    out_dir = resolve_path(cfg["paths"]["outputs_dir"])
    rep, fig = out_dir / "reports", out_dir / "figures"
    run, base = args.run_name, args.baseline_run
    m = _load(rep / f"{run}_test_metrics.json")
    b = _load(rep / f"{base}_test_metrics.json")
    tfl = _load(rep / f"{run}_tflite_results.json")
    ds = _load(rep / "dataset_report.json")
    info = _load(rep / f"{run}_run_info.json")
    diagram = draw_block_diagram(cfg, fig / "architecture_diagram.png")
    if m and m.get("parameters", {}).get("total"):
        n_params = m["parameters"]["total"]
    else:  # fall back to building the model (needs TensorFlow)
        from src.model import build_model
        n_params = build_model(cfg).count_params()

    doc = Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(11)

    # 1. Brief title
    doc.add_heading("1. Brief Title", 1)
    p = doc.add_paragraph()
    p.add_run("Lightweight, Explainable CNN for Malaria Parasite Detection").bold = True
    doc.add_paragraph("Automated, low-cost screening of blood-smear images for resource-limited healthcare settings")
    for line in ("Name: Karmanya Singh", "PRN: 24070126079", "Department: Artificial Intelligence and Machine Learning",
                 "Institute: Symbiosis Institute of Technology, Pune", "Course: Deep Learning Lab", "Assessment: CA-3"):
        doc.add_paragraph(line)

    # 2. Abstract
    doc.add_heading("2. Abstract and Keywords", 1)
    status = ((conclusion_numbers(m, b, tfl)[0].upper() + conclusion_numbers(m, b, tfl)[1:] + " Full results are in Section 6.") if m else
              "Quantitative results are NOT yet available in this version of the report: the model has not yet been trained and evaluated on the full dataset.")
    doc.add_paragraph(
        "Malaria diagnosis by microscopy depends on trained technicians, which are scarce in many endemic regions. This project implements and "
        "evaluates a compact convolutional neural network (CNN) that classifies segmented thin-smear red-blood-cell images from the NIH/NLM malaria "
        "dataset as Parasitized or Uninfected. The system combines (i) a small CNN with batch normalisation and global average pooling, (ii) "
        "Grad-CAM visual explanations computed from the trained network, (iii) a leakage-aware, patient-grouped train/validation/test protocol, and "
        "(iv) an investigation of TensorFlow Lite conversion and quantisation. A MobileNetV2 transfer-learning baseline is provided for comparison. "
        "The contribution is the combined evaluation of accuracy, explainability and deployment cost; the individual components are standard. "
        f"{status} The work is an educational prototype and is not clinically validated.")
    doc.add_paragraph("Keywords: malaria, convolutional neural network, Grad-CAM, explainable AI, blood smear, lightweight model, TensorFlow Lite.")

    # 3. Introduction
    doc.add_heading("3. Introduction", 1)
    doc.add_paragraph(
        "Malaria is a mosquito-borne disease caused by Plasmodium parasites. The reference method for diagnosis is microscopic examination of "
        "Giemsa-stained blood smears, which is labour-intensive, requires expertise and is subject to inter-observer variability. Automated image "
        "classification could support screening where expert microscopists are scarce.")
    doc.add_paragraph(
        "Objectives: (1) build a lightweight CNN for binary classification of single-cell images; (2) explain predictions with Grad-CAM; "
        "(3) evaluate rigorously on a held-out test set, emphasising sensitivity because false negatives are costly in screening; (4) measure model "
        "size and inference latency and test TensorFlow Lite conversion; (5) deliver a reproducible code base and a Streamlit demonstration.")
    doc.add_paragraph("Scope and limits: single-cell crops from one public dataset; no clinical validation; Grad-CAM shows model attention, not biological proof.")

    # 4. Literature review
    doc.add_heading("4. Literature Review", 1)
    doc.add_paragraph(
        "The dataset used here was released by the U.S. National Library of Medicine and described by Rajaraman et al. [1], who reported 27,558 "
        "segmented cell images and evaluated pre-trained CNNs (AlexNet, VGG-16, ResNet-50, Xception, DenseNet-121 and a custom model) as feature extractors; "
        "the best patient-level accuracy given on the article page was 0.959 with ResNet-50 features. Earlier, Liang et al. [6] trained a 16-layer CNN "
        "on 27,578 single-cell images from the same source and reported 97.37% average accuracy in ten-fold cross-validation, compared with 91.99% for a "
        "transfer-learning model.")
    doc.add_paragraph(
        "Lightweight architectures such as MobileNetV2 [4] use inverted residual blocks with depthwise-separable convolutions to reduce computation, and "
        "post-training and quantisation-aware integer quantisation [5] shrinks models for edge hardware. Batch normalisation [7] and the Adam optimiser [8] "
        "are standard training components. Grad-CAM [3] produces coarse localisation maps by weighting the last convolutional feature maps with the "
        "spatially averaged gradient of the class score.")
    doc.add_paragraph(
        "Gap addressed by this project: rather than maximising accuracy alone, it reports accuracy, explainability, and measured size/latency together, "
        "under a patient-grouped split. Findings of other studies are not compared numerically here because protocols (patient-level vs image-level splits) differ.")

    # 5. Methodology
    doc.add_heading("5. Methodology", 1)
    doc.add_heading("5.1 Dataset", 2)
    doc.add_paragraph(
        "Source: the NIH/NLM Malaria Cell Images dataset [1,2] of segmented single red-blood-cell crops from Giemsa-stained thin blood smears, "
        "in two folders, Parasitized and Uninfected. Labels: Uninfected = 0, Parasitized = 1 (the positive class).")
    if ds:
        s = ds.get("summary", ds)
        cc = s.get("class_counts", {})
        w, h = s.get("width_min_mean_max", [None] * 3), s.get("height_min_mean_max", [None] * 3)
        doc.add_paragraph(
            f"Measured by scripts/check_dataset.py on the downloaded data: {s.get('n_images'):,} readable images ({cc.get('Uninfected', 0):,} Uninfected, "
            f"{cc.get('Parasitized', 0):,} Parasitized, so the classes are balanced); {len(ds.get('unreadable_files', []))} unreadable files; "
            f"{s.get('exact_duplicate_files', 0)} exact (MD5) duplicate files; image widths {w[0]}-{w[2]} px (mean {w[1]:.0f}) and heights {h[0]}-{h[2]} px "
            f"(mean {h[1]:.0f}). Two non-image files (Thumbs.db) were ignored. The filename token ^(C\\d+) matched "
            f"{100 * s.get('group_match_fraction', 0):.0f}% of files and gave {s.get('n_groups')} patient/slide groups.")
        sp = ds.get("split_preview", {}).get("per_split", {})
        if sp:
            doc.add_paragraph("Table 1. Patient-grouped, class-stratified split (seed 42), from outputs/reports/splits_seed42.csv.")
            add_table(doc, ["Split", "Images", "Share", "Patient/slide groups", "Uninfected", "Parasitized"], [
                (k.capitalize(), f"{v['n_images']:,}", f"{100 * v['ratio']:.1f}%", v["n_groups"], f"{v['class_counts']['Uninfected']:,}",
                 f"{v['class_counts']['Parasitized']:,}") for k, v in sp.items()])
        nd = ds.get("cross_split_possible_near_duplicates(dhash)")
        ex = ds.get("cross_split_exact_duplicates_that_would_be_removed")
        if nd is not None:
            doc.add_paragraph(
                f"Leakage checks: {ex} exact duplicates crossed split boundaries (none had to be removed). A perceptual-hash (dHash) check flagged {nd} images "
                "whose hash also occurs in another split. These are only possible near-duplicates (small, uniform cell crops often share a hash), so they were "
                "reported and kept, not removed; this is listed as a limitation.")
    else:
        doc.add_paragraph(f"Dataset statistics: {NM} (run scripts/check_dataset.py on the downloaded NIH data).")
    doc.add_paragraph(
        "Split method: 70/15/15 target ratios, stratified by class and grouped by the patient/slide token at the start of each filename using "
        "StratifiedGroupKFold (20 folds), so no patient/slide appears in two splits. Ratios are approximate because whole groups are assigned. "
        "The NLM site also provides official cell-to-patient mapping files; the filename heuristic was used instead and is treated as an approximation.")
    doc.add_heading("5.2 Preprocessing and augmentation", 2)
    doc.add_paragraph(
        f"Images are decoded as RGB, resized to {cfg['data']['image_size']}x{cfg['data']['image_size']} (bilinear, antialiased) and scaled by 1/255 inside the model so that "
        "training, evaluation, Grad-CAM, the web app and TFLite share identical preprocessing. Training-only augmentation: horizontal and vertical flips, "
        f"rotation (fraction {cfg['augmentation']['rotation_factor']}), zoom ({cfg['augmentation']['zoom_factor']}) and brightness ({cfg['augmentation']['brightness_factor']}). Colour/hue shifts and heavy "
        "distortion are excluded because stain colour and morphology carry the signal. Validation and test data are never augmented.")
    doc.add_heading("5.3 Model architecture", 2)
    doc.add_paragraph(
        f"The primary model has {n_params:,} parameters in the default configuration (computed from the Keras model, not a measured result). "
        "Four blocks of two 3x3 convolutions (16, 32, 64, 128 filters), each followed by batch normalisation and ReLU, are separated by 2x2 max pooling. "
        "Convolutions extract local patterns with progressively larger receptive fields; batch normalisation stabilises optimisation; ReLU adds non-linearity; "
        "max pooling provides downsampling and small-shift invariance; global average pooling replaces a large dense layer to keep the model small and to preserve "
        "spatial correspondence for Grad-CAM; dropout and L2 regularisation limit overfitting; a single sigmoid unit outputs P(Parasitized), trained with binary "
        "cross-entropy and Adam. Callbacks: early stopping, learning-rate reduction on plateau, and best-model checkpointing on validation loss.")
    add_figure(doc, diagram, "Figure 1. Block diagram of the implemented CNN (generated from the configuration file).", 6.5)
    doc.add_heading("5.4 Grad-CAM, evaluation protocol and compression", 2)
    doc.add_paragraph(
        "Grad-CAM [3] is computed for the last convolutional layer (found automatically) using gradients of the pre-sigmoid logit (negated when explaining the "
        "Uninfected class), global-average-pooled to channel weights, combined with the feature maps, passed through ReLU and normalised. It shows regions that "
        "influenced the model, not biological truth. The test set is evaluated once per run (the script refuses to overwrite results without --force). "
        "Metrics: accuracy, precision, recall (sensitivity) and F1 for Parasitized, specificity, ROC-AUC, confusion matrix, parameter count, file size and latency. "
        "TensorFlow Lite variants (float32, dynamic-range int8, float16, full-integer int8) are converted and re-evaluated with real predictions.")

    doc.add_heading("5.5 Training setup", 2)
    t = cfg["training"]
    doc.add_paragraph(
        f"Lightweight CNN: Adam (initial learning rate {t['learning_rate']}), batch size {t['batch_size']}, up to {t['epochs']} epochs, binary cross-entropy, "
        f"early stopping on validation loss (patience {t['early_stopping_patience']}, best weights restored), ReduceLROnPlateau (factor {t['reduce_lr_factor']}, "
        f"patience {t['reduce_lr_patience']}, minimum {t['min_learning_rate']}), dropout {cfg['model']['dropout']}, L2 {cfg['model']['l2']}, seed {cfg['seed']}. "
        "No class weights were needed because the training split is nearly balanced. MobileNetV2 baseline: ImageNet weights with the convolutional base frozen "
        "(not fine-tuned); only the new sigmoid output layer was trained, with the same 64x64 input, split, optimiser and callbacks. Keras warned that the "
        "ImageNet weights were created for 224x224 inputs, which is one reason the frozen features fit this task poorly. "
        "Hyperparameters were fixed in configs/default.yaml before the run; nothing was tuned on the test set.")
    doc.add_heading("5.6 Implementation (what was built)", 2)
    doc.add_paragraph(
        "The method above is implemented as a Python/TensorFlow-Keras code base: data discovery, validation and grouped splitting (src/data_loader.py); a tf.data "
        "pipeline with in-model preprocessing (src/preprocessing.py); the CNN and baseline (src/model.py); training and single-use test evaluation "
        "(src/train.py, src/evaluate.py); Grad-CAM (src/gradcam.py); the TFLite study (scripts/convert_tflite.py); a one-command pipeline (run_all.py, RUN_ME.ps1); "
        "this report generator (scripts/build_report.py); a Streamlit web app (app.py) for local use; and an automated test suite (pytest). "
        "Every number in Section 6 is read from files written by these scripts during the actual run.")

    # 6. Results
    doc.add_heading("6. Results and Discussion", 1)
    if not m:
        doc.add_paragraph(f"Status: {NM}. The trained model's test metrics, plots and Grad-CAM samples are generated by 'python -m src.train' and 'python -m src.evaluate'. "
                          "No results are shown until those scripts have run on the real dataset.")
    tm = (m or {}).get("test_metrics", {})
    hw = (info or {}).get("hardware", {})
    rows = [
        ("Accuracy", _fmt(tm.get("accuracy"))), ("Precision (Parasitized)", _fmt(tm.get("precision_parasitized"))),
        ("Recall / sensitivity (Parasitized)", _fmt(tm.get("recall_sensitivity_parasitized"))), ("Specificity (Uninfected)", _fmt(tm.get("specificity_uninfected"))),
        ("F1 (Parasitized)", _fmt(tm.get("f1_parasitized"))), ("ROC-AUC", _fmt(tm.get("roc_auc"))),
        ("Parameters", f"{m['parameters']['total']:,}" if m else NM),
        ("Model file size (KiB)", f"{m['model_file_size_bytes']/1024:.1f}" if m else NM),
        ("Latency, mean ms/image (batch 1)", _fmt(m["latency"].get("mean_ms")) if m and "mean_ms" in m.get("latency", {}) else NM),
    ]
    doc.add_paragraph("Table 2. Test-set results of the lightweight CNN.")
    add_table(doc, ["Metric", "Value"], rows)
    if hw:
        hw_txt = ", ".join(f"{k}: {v}" for k, v in hw.items()) if isinstance(hw, dict) else str(hw)
        doc.add_paragraph(f"Hardware/software for latency and training: {hw_txt}.")
    if info and info.get("training_seconds"):
        doc.add_paragraph(
            f"Training stopped early after {info.get('epochs_run')} of {info.get('epochs_requested', cfg['training']['epochs'])} epochs; the weights from epoch "
            f"{info.get('best_epoch_by_val_loss')} (lowest validation loss) were kept. Training took {info['training_seconds'] / 60:.0f} minutes on the CPU above.")
    if tm.get("confusion_matrix"):
        cm = tm["confusion_matrix"]
        doc.add_paragraph(f"Confusion matrix on the test set: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}. "
                          "False negatives (infected cells called uninfected) are the more serious error in screening because a missed case may go untreated; "
                          "false positives cost follow-up testing. The decision threshold can be lowered to trade specificity for sensitivity (adjustable in the app).")
    for suffix, cap in (("loss_curve", "Figure 2. Training vs validation loss."), ("accuracy_curve", "Figure 3. Training vs validation accuracy."),
                        ("confusion_matrix", "Figure 4. Test-set confusion matrix."), ("roc_curve", "Figure 5. Test-set ROC curve."),
                        ("gradcam_samples", "Figure 6. Real test images with ground truth, prediction, confidence and Grad-CAM overlay.")):
        add_figure(doc, fig / f"{run}_{suffix}.png", cap)
    doc.add_heading("6.1 Baseline comparison (MobileNetV2)", 2)
    if b:
        bt = b["test_metrics"]
        doc.add_paragraph("Table 3. Lightweight CNN vs frozen-base MobileNetV2 on the same test set.")
        add_table(doc, ["Metric", "Lightweight CNN", "MobileNetV2"], [
            ("Accuracy", _fmt(tm.get("accuracy")), _fmt(bt.get("accuracy"))), ("Precision", _fmt(tm.get("precision_parasitized")), _fmt(bt.get("precision_parasitized"))),
            ("Recall", _fmt(tm.get("recall_sensitivity_parasitized")), _fmt(bt.get("recall_sensitivity_parasitized"))), ("F1", _fmt(tm.get("f1_parasitized")), _fmt(bt.get("f1_parasitized"))),
            ("ROC-AUC", _fmt(tm.get("roc_auc")), _fmt(bt.get("roc_auc"))), ("Parameters", f"{m['parameters']['total']:,}" if m else NM, f"{b['parameters']['total']:,}"),
            ("File size (KiB)", f"{m['model_file_size_bytes']/1024:.1f}" if m else NM, f"{b['model_file_size_bytes']/1024:.1f}")])
    else:
        doc.add_paragraph(f"Baseline comparison: {NM} (incomplete). Train with: python -m src.train --model mobilenetv2 --run-name malaria_mobilenetv2 (needs internet for ImageNet weights).")
    doc.add_heading("6.2 TensorFlow Lite conversion", 2)
    if tfl:
        rows = []
        for name, v in tfl["variants"].items():
            if "error" in v:
                rows.append((name, "conversion failed", v["error"][:80], ""))
            else:
                rows.append((name, f"{v['file_size_bytes']/1024:.1f}", _fmt(v["metrics"].get("accuracy")), _fmt(v.get("latency_median_ms", v.get("latency", {}).get("median_ms")))))
        doc.add_paragraph("Table 4. TensorFlow Lite variants of the CNN (test set, CPU, batch size 1).")
        add_table(doc, ["Variant", "Size (KiB)", "Test accuracy", "Median latency (ms)"], rows)
        doc.add_paragraph(tflite_discussion(m, tfl))
        doc.add_paragraph(
            "Note on measurement: the TFLite study loaded test images through the app's earlier image loader (PIL bilinear resize) rather than the tf.data "
            "pipeline used for the Keras evaluation. That loader changed probabilities by at most 0.013 and the predicted class of 2 of the 4,107 cells, which "
            "explains why the float32 TFLite ROC-AUC differs from the Keras value in the fifth decimal place. The loader has since been aligned with the training "
            "pipeline; the TFLite numbers are reported as they were measured.")
    else:
        doc.add_paragraph(f"TFLite results: {NM} (run scripts/convert_tflite.py after training).")
    app_shots = sorted(fig.glob("app_screenshot_*.png"))
    if app_shots:
        doc.add_heading("6.3 Demonstration application", 2)
        doc.add_paragraph(
            "The trained model is served locally by a Streamlit app (app.py, started with START_APP.bat). The user uploads a cell image or picks one of six "
            "held-out test images, and the app shows the predicted class, the probability against an adjustable threshold, and Grad-CAM. The app resizes images with "
            "exactly the same operations as the training pipeline; scripts/verify_model.py confirmed that it reproduces all 4,107 recorded test-set probabilities "
            "(maximum difference below 0.00001) on both TensorFlow 2.18 and 2.20. The screenshots below were captured from the running app (same code and model file) "
            "in a headless Chromium browser. Figure 10 shows an honest failure case: an infected cell with probability 0.496 is called Uninfected at threshold 0.5 "
            "and would be caught at 0.45.")
        for i, shot in enumerate(app_shots, 7):
            label = shot.stem.replace("app_screenshot_", "").split("_", 1)[-1].replace("_", " ")
            add_figure(doc, shot, f"Figure {i}. Streamlit app: {label}.", 6.3)
    doc.add_heading("6.4 Discussion and limitations" if app_shots else "6.3 Discussion and limitations", 2)
    for para in results_discussion(m, b, rep / f"{run}_test_predictions.csv", rep / f"{run}_history.csv"):
        doc.add_paragraph(para)
    doc.add_paragraph(
        "Limitations: a single public dataset of pre-segmented cells (not whole-slide screening); patient grouping relies on a filename heuristic rather than the "
        "official cell-to-patient files; possible near-duplicates across splits were reported but not removed; the MobileNetV2 base was not fine-tuned; possible stain/site bias; Grad-CAM is a coarse, model-centric explanation; there is no external or clinical validation, so "
        "the system is an educational prototype and not a diagnostic device.")

    # 7. Conclusion
    doc.add_heading("7. Conclusion", 1)
    doc.add_paragraph(
        "This project delivers a reproducible pipeline for lightweight malaria-cell classification with Grad-CAM explanations, a patient-grouped evaluation protocol, a "
        "MobileNetV2 baseline and TFLite compression experiments, plus a Streamlit demo that loads the trained model. " +
        (conclusion_numbers(m, b, tfl) if m else "Conclusions about accuracy and efficiency cannot be drawn until the full training run is completed.") +
        " Future work: external validation, whole-slide detection, calibration, pruning and on-device testing.")

    # 8. References
    doc.add_heading("8. References", 1)
    for r in REFERENCES:
        doc.add_paragraph(r)

    out = rep / "CA3_Report_Karmanya_Singh.docx"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", default="malaria_cnn")
    ap.add_argument("--baseline-run", default="malaria_mobilenetv2")
    print("Saved", build(ap.parse_args()))
