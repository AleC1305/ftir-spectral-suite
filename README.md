# Spectral Core & SpectraEvo Pro — FTIR Analysis Suite

An integrated Python desktop suite for Fourier-Transform Infrared (FTIR) spectroscopy data preprocessing, quantitative molar calculations, band identification, multivariate evolutionary chemometric analysis, and publication-grade figure generation.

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
- **Batch Preprocessing:** ALS baseline, Rubberband (lower convex hull interpolation) baseline, Savitzky–Golay smoothing, 1st/2nd derivatives, SNV, Min-Max scaling, and Area normalization.
- **Rank Estimation:** PCA Scree plot, dimension-symmetric Malinowski IND function ($\min(r, c)$ / $\max(r, c)$), and Window Factor Analysis (WFA).
- **Evolving Factor Analysis (EFA):** Forward and backward Singular Value Decomposition (SVD) tracking.
- **PCA & Clustering:** Principal Component Analysis (Scores & Loadings) with K-Means clustering.
- **MCR-ALS:** Multivariate Curve Resolution–Alternating Least Squares featuring deterministic **SIMPLISMA** initialization (noise offset $\alpha = 0.05 \cdot \max(\bar{D})$), strict **NNLS** non-negativity on both $C$ and $S$, per-iteration $L_2$ normalization of pure spectra $S$, relative MSE convergence ($\Delta\mathrm{MSE}/\mathrm{MSE} < \mathrm{tol}$) with best-iteration tracking, center-of-mass component ordering, optional PAVA unimodality (disabled by default for sharp phase transitions), variance explained metrics ($R^2_{\mathrm{unc}} = 100 \times (1 - (\mathrm{LOF}/100)^2)$ and $R^2_{\mathrm{cen}}$), Hungarian-aligned (`linear_sum_assignment`) Bootstrap 95% confidence intervals projected onto the unshuffled matrix $D$, and CSV export.
- **2D Correlation Spectroscopy (2D-COS):** Spectral evolution heatmaps, synchronous, and asynchronous 2D correlation maps.
- **File Support:** CSV, TXT, DPT (auto-detecting `;`, `,`, tab, and space delimiters), and Bruker OPUS binary files (`.0`, `.1`, etc. via `brukeropus`).

### 3. Publication Figure Generator (`SpectraPub Studio`)
- **Journal Presets:** Preconfigured dimensions, fonts, panel labels, DPI, and export formats for **ACS**, **Elsevier**, **RSC**, **Nature Portfolio / Springer**, **Wiley**, and **AIP / APS** (`PDF`, `TIFF` with LZW compression, `EPS`, `PNG`, `SVG`).
- **Evolutionary & Ad-Hoc Workflows:** Independent or combined $H_2O$ / $D_2O$ drying figures, MCR-ALS and PCA trajectories, SI diagnostics (Scree/IND, WFA/EFA, 2nd derivatives), editable wavenumber windows, and an Ad-Hoc single-window analyzer.
- **Classic Static Spectra:** Stacked or overlay comparison of static spectra (e.g., Ge-ATR, transmission) with optional scaled DFT stick spectra and custom band/vibration annotations.

## Installation

1. Clone the repository:

~~~bash
git clone https://github.com/AleC1305/ftir-spectral-suite.git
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
