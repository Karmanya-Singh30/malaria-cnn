# Sample cells for the demo app

Six real images copied from the **held-out test split** (`outputs/reports/splits_seed42.csv`) of the NIH/NLM malaria cell dataset.
The model never saw them during training. File names give the ground-truth label; the probabilities below are the model's
recorded test-set outputs from `outputs/reports/malaria_cnn_test_predictions.csv` (threshold 0.5).

| Sample | Ground truth | Model P(Parasitized) | Model call | Source file |
|---|---|---|---|---|
| parasitized_1.png | Parasitized | 0.999 | Parasitized | `Parasitized/C182P143NThinF_IMG_20151201_171950_cell_198.png` |
| parasitized_2.png | Parasitized | 0.989 | Parasitized | `Parasitized/C186P147NThinF_IMG_20151203_150408_cell_181.png` |
| uninfected_1.png | Uninfected | 0.008 | Uninfected | `Uninfected/C129P90ThinF_IMG_20151004_134306_cell_36.png` |
| uninfected_2.png | Uninfected | 0.031 | Uninfected | `Uninfected/C56P17thinF_IMG_20150728_153328_cell_49.png` |
| parasitized_hard_case.png | Parasitized | 0.496 | Uninfected | `Parasitized/C186P147NThinF_IMG_20151203_150808_cell_139.png` |
| uninfected_hard_case.png | Uninfected | 0.533 | Parasitized | `Uninfected/C188P149ThinF_IMG_20151203_135433_cell_88.png` |

The two `hard_case` files are genuine model errors (a false negative and a false positive near the threshold), kept so the
demo shows the model's limits honestly.
