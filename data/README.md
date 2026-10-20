# Dataset (not stored in Git)

Dataset: NIH/NLM **Malaria Cell Images** ("cell_images.zip", segmented red-blood-cell crops from thin smears,
`Parasitized/` and `Uninfected/`).

Official page (Malaria Screener datasheet): https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html
Downloads index: https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html (see the "Malaria Screener" entry)

Manual download (recommended):
1. Open the datasheet page above and download the single-cell image archive (`cell_images.zip`).
2. Extract so that you have `data/cell_images/Parasitized/*.png` and `data/cell_images/Uninfected/*.png`
   (an extra nested `cell_images/` folder is detected automatically).

Optional command-line download (URL cited by third-party repositories; verify on the official page first):
- PowerShell: `Invoke-WebRequest -Uri https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip -OutFile data\cell_images.zip; Expand-Archive data\cell_images.zip -DestinationPath data`
- bash: `wget -P data https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip && unzip data/cell_images.zip -d data`

Then validate: `python scripts/check_dataset.py --data-dir data/cell_images`
