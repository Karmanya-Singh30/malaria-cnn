# Trained models (not stored in Git)
`python -m src.train` writes the best checkpoint here as `malaria_cnn.keras` (and `malaria_mobilenetv2.keras` for the baseline).
The Streamlit app loads `models/malaria_cnn.keras` by default.
