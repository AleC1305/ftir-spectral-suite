# Spectral Core & SpectraEvo Pro — FTIR Analysis Suite

An integrated Python desktop suite for Fourier-Transform Infrared (FTIR) spectroscopy data preprocessing, quantitative molar calculations, band identification, and multivariate evolutionary chemometric analysis.

**Author:** Aleksander Cyckowski ([ORCID: 0009-0003-3473-3181](https://orcid.org/0009-0003-3473-3181))

## Features

### 1. Preprocessing & Quantitative Tools (`Spectral Core`)
- **Solvent Subtraction (WOW):** Automated subtraction of $H_2O$ or $D_2O$ reference spectra scaled by molar concentration ($C_0$ at 25 °C) with automatic resolution and spectral range verification.
- **Range Cutter (CUT):** Batch cropping of spectra to selected wavenumber ranges.
- **Baseline Correction (BASE):** Asymmetric Least Squares (ALS) baseline correction with adjustable smoothness ($\lambda$) and asymmetry ($p$).
- **Molar Absorbance Calculator (SMOL):** Converts absorbance spectra to molar absorbance using sample mass, density, and molar mass.
- **Band Identifier (IDENT):** Interactive point-and-click IR band assignment tool using an integrated functional group database.
- **Spectrum Comparer (COMP):** Dual-axis comparison of molar vs. raw absorbance spectra.
- **Spectrum Viewer (VIEW):** Quick multi-file inspection with interactive rectangle zoom.

### 2. Evolutionary & Multivariate Analysis (`SpectraEvo Pro`)
- **Batch Preprocessing:** ALS baseline, Rubberband (convex hull) baseline, Savitzky–Golay smoothing, 1st/2nd derivatives, SNV, Min-Max scaling, and Area normalization.
- **Rank Estimation:** PCA Scree plot, Malinowski IND function, and Window Factor Analysis (WFA).
- **Evolving Factor Analysis (EFA):** Forward and backward Singular Value Decomposition (SVD) tracking.
- **PCA & Clustering:** Principal Component Analysis (Scores & Loadings) with K-Means clustering.
- **MCR-ALS:** Multivariate Curve Resolution–Alternating Least Squares with non-negativity (NNLS), PAVA unimodality constraints, Bootstrap confidence interval validation, and CSV export.
- **2D Correlation Spectroscopy (2D-COS):** Spectral evolution heatmaps, synchronous, and asynchronous 2D correlation maps.
- **File Support:** CSV, TXT, DPT (auto-detecting `;`, `,`, tab, and space delimiters), and Bruker OPUS binary files (`.0`, `.1`, etc. via `brukeropus`).

## Installation

1. Clone the repository:

~~~bash
git clone https://github.com/YOUR-USERNAME/ftir-spectral-suite.git
cd ftir-spectral-suite
~~~

2. Create a virtual environment and install dependencies:

~~~bash
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
~~~

## Usage

Run the unified launcher from the repository root:

~~~bash
python main.py
~~~

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Citation

If you use this software in your work, please cite it using the metadata in `CITATION.cff` and the associated Zenodo DOI.
