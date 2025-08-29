# LC-MS Chromatogram Pipeline (Minimal)

This pipeline extracts and plots UV chromatograms from LC-MS data (CDF files) for individual wells. 

## Usage
- Place your CDF files in `data/uv/` (e.g., `A1(PDA-Ch1).CDF`).
- Edit `config/config.yaml` to match your data structure.
- Run `plot_chromatogram.py` to generate chromatogram plots for a given sample.

## Requirements
- Python 3.8+
- See `requirements.txt` for dependencies.
