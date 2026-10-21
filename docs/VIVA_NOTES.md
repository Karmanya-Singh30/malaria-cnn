# Viva Preparation: Lightweight, Explainable CNN for Malaria Parasite Detection
Karmanya Singh | PRN 24070126079 | Deep Learning Lab, CA-3

**Be ready to say:** "This is an educational prototype. Test results come only from the held-out test set, evaluated once. Grad-CAM shows what influenced the model, not biological proof."

## Core concepts (answer in 2-3 sentences each)
- **Convolution**: slide a small kernel over the image; at each position take the dot product of the kernel and the patch. Output = how strongly that pattern appears there. Weights are shared across positions, so far fewer parameters than a dense layer.
- **Kernel / filter**: a small learned weight grid (here 3x3xC_in). Early kernels respond to edges/colour blobs; deeper ones to combinations (e.g. ring-shaped stain patterns).
- **Feature map**: the output of one filter over the whole image. A layer with 64 filters produces 64 maps.
- **ReLU**: max(0, x). Adds non-linearity (without it, stacked convolutions collapse to one linear map), is cheap, and avoids saturating gradients for positive inputs.
- **Batch normalisation**: normalises activations per mini-batch then rescales; stabilises and speeds training, mild regulariser.
- **Pooling**: max pooling 2x2 keeps the strongest response in each window, halves height/width, gives small-shift tolerance and reduces computation. **Global average pooling** averages each feature map to one number, replacing a big dense layer (fewer parameters, less overfitting, keeps spatial meaning for Grad-CAM).
- **Backpropagation**: chain rule applied layer by layer to get dLoss/dWeight for every weight; Adam then updates weights using these gradients with adaptive per-parameter step sizes.
- **Loss function**: binary cross-entropy, -[y log p + (1-y) log(1-p)], with sigmoid output p = P(Parasitized). It penalises confident wrong predictions heavily.
- **Overfitting**: train performance keeps improving while validation gets worse. Countermeasures used: augmentation, dropout, L2, batch norm, early stopping, small model, patient-grouped split (so validation measures generalisation to new patients).
- **Augmentation**: random flips, small rotation/zoom/brightness on *training data only*. Cells have no canonical orientation so flips are valid; hue shifts are avoided because stain colour is informative.
- **Transfer learning**: reuse a network pre-trained on ImageNet (MobileNetV2) and train only a new head (optionally fine-tune). Helps with little data; the baseline here tests whether it beats the small CNN. Needs internet for the weights on first use.
- **Grad-CAM**: take the last conv layer's feature maps A_k; compute gradients of the class score w.r.t. them; average gradients over space to get weights a_k; heatmap = ReLU(sum_k a_k A_k); upsample and overlay. Limits: coarse (last-layer resolution), shows model attention, can highlight artefacts; not proof of correct reasoning.
- **Confusion matrix**: TN, FP, FN, TP counts. Positive class = Parasitized.
- **Precision** = TP/(TP+FP): of cells called infected, how many are. **Recall/sensitivity** = TP/(TP+FN): of infected cells, how many were found. **Specificity** = TN/(TN+FP). **F1** = harmonic mean of precision and recall. In screening, false negatives (missed infection) are the costlier error, so watch recall; lowering the threshold raises recall at the cost of specificity.
- **ROC-AUC**: probability a random infected cell scores higher than a random uninfected one; threshold-independent.
- **Lightweight deployment**: fewer parameters, smaller file, lower latency. TensorFlow Lite converts the model; dynamic-range/full-integer int8 quantisation stores weights as 8-bit (about 4x smaller than float32) and may change accuracy slightly, so it must be re-measured (the project's script does this on the test set).

## Project-specific questions
- **Why this split?** 70/15/15, stratified by class, grouped by patient/slide token from the filename (StratifiedGroupKFold) so cells of one patient never appear in both training and test. The grouping is a filename heuristic, not official metadata.
- **How was the test set protected?** Only train/val used for fitting and early stopping/LR schedule; `src.evaluate` refuses to overwrite test results without `--force`.
- **Why sigmoid + one output?** Binary task; output is P(Parasitized); loss is BCE. Grad-CAM uses the pre-sigmoid logit to avoid vanishing gradients when the sigmoid saturates.
- **Is the model novel?** No. Contribution = combined evaluation of lightweight classification, explainability and deployment cost.
- **Where does normalisation happen?** Inside the model (Rescaling layer), so app, Grad-CAM, evaluation and TFLite share identical preprocessing.
- **What would you do next?** External validation, calibration, whole-slide detection, pruning, on-device latency tests.

## Your actual results (memorise these)
- Data: 27,558 cells (13,779 per class), 200 patient groups, patient-disjoint split 19,036 / 4,415 / 4,107.
- CNN (295k params): accuracy **96.4%**, sensitivity **94.4%**, specificity **98.2%**, F1 0.962, ROC-AUC **0.988**. Confusion matrix TN 2084, FP 38, FN 111, TP 1874.
- MobileNetV2, frozen base (2.26M params, only 1,281 trained): accuracy 92.3%, sensitivity 94.0%, specificity 90.8%, AUC 0.976. **The small CNN wins** - frozen ImageNet features don't transfer well to 64x64 stained cells; fine-tuning would help.
- Training: 22 epochs, early stopping, best checkpoint at epoch 16 (val loss 0.168). Val loss jumped around for ~10 epochs then settled after LR reduction; small train/val gap = little overfitting.
- TFLite: int8 = ~301 KiB (3.8x smaller than float32 TFLite, ~12x smaller than .keras), accuracy unchanged (96.35-96.45%), ~0.5 ms/image vs 1.26 ms float32.
- Error analysis: **50 of 111 false negatives come from one slide (C182)** -> slide-level stain/imaging variation. This is the best argument for the patient-grouped split.
- Threshold: lowering 0.5 -> 0.3 raises sensitivity 94.4% -> 96.0% but specificity drops 98.2% -> 95.7%. Say that the real threshold must be picked on validation data.
- Grad-CAM: parasitized -> heat on purple stained dots; uninfected -> diffuse; false positives triggered by dark spots/debris at the edge; false negatives miss faint inclusions.

## Likely tricky questions
- **Why is sensitivity lower than specificity?** Missed cells are mostly faint/early-stage infections and one slide's staining; at threshold 0.5 the model is conservative. Lower the threshold for screening.
- **Why did the pre-trained model lose?** Base frozen, ImageNet natural-image features, tiny 64x64 input upsampled; only a linear head was trained.
- **Is 96% good?** Rajaraman et al. [1] report ~0.959 patient-level accuracy with ResNet-50 features; Liang et al. [6] report 97.37% with 10-fold cross-validation, a different protocol, so numbers are not directly comparable. Ours is in the same range with a patient-disjoint test set and a small model.
- **Why does quantisation not hurt accuracy?** Weights/activations of a small CNN with BN fit well in 8 bits; calibration data was used for full-int8.

## More results questions you should be able to answer
- **Why is recall (94.4%) lower than precision (98.0%)?** At threshold 0.5 the model is conservative: it rarely calls a healthy cell infected
  (38 FP) but misses 111 infected cells. Many misses are faint or early-stage parasites, and 50 of them come from one slide (C182) whose
  staining/imaging differs. Fix for screening: lower the threshold (chosen on validation data), more varied training slides, colour normalisation.
- **Why did the small CNN beat MobileNetV2?** The baseline's ImageNet base was **frozen** (not fine-tuned) and only 1,281 weights were trained.
  ImageNet features are for natural photos at 224x224; at 64x64 on stained cells they fit poorly (Keras even warned about the input size).
  The custom CNN learns all 295k weights for this exact task. A fine-tuned MobileNetV2 might do better; that was not run.
- **Effect of quantisation?** int8 makes the model ~3.8x smaller than float32 TFLite (301 KiB) with no accuracy loss (0.9635-0.9645 vs 0.9637)
  and about 2.2-2.6x faster per image on this CPU (0.57 and 0.49 ms vs 1.26 ms). A small BN-normalised CNN has narrow value ranges that fit 8 bits well; full-int8 was calibrated on 200
  *training* images (never test images).
- **Why does full-int8 have slightly *higher* accuracy (0.9645)?** Rounding noise flipped a handful of borderline cells the right way. A 0.08 pp
  difference on 4,107 cells is about 3 images: not a real improvement.
- **What are the 135 near-duplicates?** Images whose perceptual hash also appears in another split. Small, uniform cell crops often share a hash,
  so many are false alarms; they were reported, not removed, and are listed as a limitation.
- **How do you know the app gives the same answers as your evaluation?** `scripts/verify_model.py` re-predicts all 4,107 test cells through the
  app's code and matches the recorded predictions exactly. (While testing I found and fixed a small resize mismatch, which you can mention as an
  example of why such checks matter.)
- **What happens if someone uploads a non-cell image?** The model still outputs a probability: it has no "not a cell" class. That is a known
  limitation; a real system would need an out-of-distribution check.
- **Why is the split saved to a file?** So every model is trained/evaluated on the identical partition. Re-computing it with another scikit-learn
  version gave a different split, which is exactly why the saved file is the source of truth.

## Demo script (2 minutes)
1. Double-click `START_APP.bat`. 2. Pick `parasitized_1.png` -> Analyse: Parasitized 99.9%, heat map on the purple inclusion.
3. Pick `uninfected_1.png` -> Uninfected 0.8%, diffuse map. 4. Pick `parasitized_hard_case.png` -> 49.6%, missed at 0.50;
move the threshold slider to 0.45 -> now Parasitized. Say: "this is the sensitivity/specificity trade-off from the report".

## Be honest about
The threshold sweep was computed on the test set for illustration only. Patient grouping is a filename heuristic. No clinical validation.
