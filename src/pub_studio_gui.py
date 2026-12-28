"""
SpectraPub Studio — Publication-Grade FTIR Figure Generator
- Journal Preset selector (ACS, Elsevier, RSC, Nature/Springer, Wiley, AIP/APS)
- Independent H2O / D2O workflows + optional combined figures
- Editable wavenumber ranges + Ad-Hoc single-window analyzer
- Classic Static Spectra (Ge-ATR, Transmission, DFT)
- Manual band/vibration annotations
"""

import re
import glob
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import matplotlib
try:
    if matplotlib.get_backend().lower() != "tkagg":
        matplotlib.use("TkAgg")
except Exception:
    pass
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from sklearn.decomposition import PCA
from scipy.signal import savgol_filter
from scipy.optimize import nnls
from scipy.spatial import ConvexHull

try:
    from src.utils import baseline_als
except ImportError:
    from utils import baseline_als


# ==============================================================================
# 1. JOURNAL PRESETS & GLOBAL STYLING
# ==============================================================================
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

JOURNAL_PRESETS = {
    "Custom (Default)": {
        "w_1col": 3.54, "w_2col": 7.20, "font_family": "sans-serif",
        "font_list": ["Arial", "Helvetica", "DejaVu Sans"],
        "base_pt": 8.5, "panel_fmt": "paren_lower", "dpi": 600,
        "save_fmt": "PDF + PNG",
        "note": "3.54\" / 7.20\" | Arial 8.5 pt | (a) | 600 DPI",
    },
    "ACS (J. Phys. Chem., Langmuir, JACS)": {
        "w_1col": 3.33, "w_2col": 7.00, "font_family": "sans-serif",
        "font_list": ["Arial", "Helvetica", "DejaVu Sans"],
        "base_pt": 8.0, "panel_fmt": "paren_lower", "dpi": 600,
        "save_fmt": "PDF + TIFF",
        "note": "84.7 / 177.8 mm | Arial 8 pt | (a) | 600 DPI",
    },
    "Elsevier (Spectrochim. Acta, J. Mol. Struct.)": {
        "w_1col": 3.54, "w_2col": 7.48, "font_family": "sans-serif",
        "font_list": ["Arial", "Helvetica", "DejaVu Sans"],
        "base_pt": 7.5, "panel_fmt": "paren_lower", "dpi": 600,
        "save_fmt": "PDF + TIFF",
        "note": "90 / 190 mm | Arial 7.5 pt | (a) | 600 DPI",
    },
    "RSC (PCCP, Analyst, Chem. Sci.)": {
        "w_1col": 3.27, "w_2col": 6.73, "font_family": "sans-serif",
        "font_list": ["Arial", "Helvetica", "DejaVu Sans"],
        "base_pt": 7.5, "panel_fmt": "paren_lower", "dpi": 600,
        "save_fmt": "PDF + TIFF",
        "note": "83 / 171 mm | Arial 7.5 pt | (a) | 600 DPI",
    },
    "Nature Portfolio / Springer": {
        "w_1col": 3.50, "w_2col": 7.20, "font_family": "sans-serif",
        "font_list": ["Arial", "Helvetica", "DejaVu Sans"],
        "base_pt": 7.0, "panel_fmt": "plain_lower", "dpi": 600,
        "save_fmt": "PDF + EPS",
        "note": "89 / 183 mm | Arial 7 pt | a, b | 600 DPI",
    },
    "Wiley (ChemPhysChem, Angewandte)": {
        "w_1col": 3.35, "w_2col": 7.09, "font_family": "sans-serif",
        "font_list": ["Arial", "Helvetica", "DejaVu Sans"],
        "base_pt": 8.0, "panel_fmt": "paren_lower", "dpi": 600,
        "save_fmt": "PDF + TIFF",
        "note": "85 / 180 mm | Arial 8 pt | (a) | 600 DPI",
    },
    "AIP / APS (J. Chem. Phys.)": {
        "w_1col": 3.35, "w_2col": 6.69, "font_family": "serif",
        "font_list": ["Times New Roman", "Times", "DejaVu Serif"],
        "base_pt": 8.5, "panel_fmt": "paren_lower", "dpi": 600,
        "save_fmt": "PDF + EPS",
        "note": "85 / 170 mm | Times 8.5 pt | (a) | 600 DPI",
    },
}

FORMAT_OPTIONS = {
    "PDF + PNG": ("pdf", "png"),
    "PDF + TIFF": ("pdf", "tiff"),
    "PDF + EPS": ("pdf", "eps"),
    "TIFF + EPS": ("tiff", "eps"),
    "PDF": ("pdf",),
    "TIFF": ("tiff",),
    "PNG": ("png",),
    "SVG": ("svg",),
}


def apply_pub_rcparams(j_spec: dict, dpi: int):
    b = float(j_spec["base_pt"])
    ff = j_spec["font_family"]
    flist = j_spec["font_list"]
    mpl.rcParams.update({
        "font.family": ff,
        f"font.{ff}": flist,
        "font.size": b,
        "axes.titlesize": b + 0.7,
        "axes.titleweight": "bold",
        "axes.labelsize": b,
        "xtick.labelsize": max(5.5, b - 1.0),
        "ytick.labelsize": max(5.5, b - 1.0),
        "legend.fontsize": max(5.5, b - 1.3),
        "legend.frameon": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.15,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def resolve_width(j_spec: dict, width_mode: str, default_cols: int) -> float:
    if width_mode == "1 column":
        return j_spec["w_1col"]
    if width_mode == "2 columns":
        return j_spec["w_2col"]
    return j_spec["w_1col"] if default_cols == 1 else j_spec["w_2col"]


def format_panel_lbl(raw_lbl: str, j_spec: dict) -> str:
    if not raw_lbl:
        return ""
    clean = raw_lbl.strip("()")
    if j_spec["panel_fmt"] == "plain_lower":
        return clean.lower()
    return f"({clean.lower()})"


def save_figure_headless(fig: Figure, out_dir: Path, name: str, formats=("pdf", "png"), dpi=600):
    out_dir.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    for ext in formats:
        kwargs = dict(dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        if ext == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(out_dir / f"{name}.{ext}", **kwargs)


def pad_ylim(ax, arrays, top_frac=0.20, bottom_frac=0.06):
    ymin = min(np.min(a) for a in arrays)
    ymax = max(np.max(a) for a in arrays)
    span = max(ymax - ymin, 1e-9)
    ax.set_ylim(ymin - bottom_frac * span, ymax + top_frac * span)


def add_panel_label(ax, label: str, j_spec: dict):
    txt = format_panel_lbl(label, j_spec)
    if not txt:
        return
    ax.text(0.02, 0.96, txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=j_spec["base_pt"] + 1.2, fontweight="bold")


# ==============================================================================
# 2. CUSTOM BAND ANNOTATIONS PARSER & RENDERER
# ==============================================================================
def parse_band_annotations(raw_text: str):
    bands = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([+-]?\d+(?:[.,]\d+)?)\s*[;|,\t ]\s*(.+)$", line)
        if m:
            wn_val = float(m.group(1).replace(",", "."))
            lbl = m.group(2).strip()
            bands.append((wn_val, lbl))
    return bands


def annotate_custom_bands(ax, wn: np.ndarray, y_curves: list, bands: list,
                          include_wn: bool = True, is_2nd_deriv: bool = False,
                          font_pt: float = 6.5):
    if not bands or len(wn) == 0:
        return
    wn_lo, wn_hi = float(np.min(wn)), float(np.max(wn))
    in_range = sorted([(pos, lbl) for pos, lbl in bands if wn_lo <= pos <= wn_hi],
                      key=lambda t: t[0])
    if not in_range:
        return

    yb, yt = ax.get_ylim()
    span = max(yt - yb, 1e-9)
    ax.set_ylim(yb, yt + 0.14 * span)
    yb, yt = ax.get_ylim()
    span = yt - yb

    x_span = max(wn_hi - wn_lo, 1e-9)
    last_pos = None
    tier = 0

    for pos, lbl in in_range:
        if last_pos is not None and abs(pos - last_pos) < 0.055 * x_span:
            tier = (tier + 1) % 3
        else:
            tier = 0
        last_pos = pos

        near = int(np.argmin(np.abs(wn - pos)))
        vals = [c[near] for c in y_curves if len(c) == len(wn)]
        if not vals:
            continue
        y_val = min(vals) if is_2nd_deriv else max(vals)

        text_str = f"{pos:g}\n{lbl}" if include_wn else lbl
        if is_2nd_deriv:
            y_text = min(y_val + (0.14 + 0.09 * tier) * span, yt - 0.10 * span)
        else:
            y_text = min(y_val + (0.08 + 0.09 * tier) * span, yt - 0.11 * span)

        ax.annotate(
            text_str,
            xy=(pos, y_val),
            xytext=(pos, y_text),
            ha="center", va="bottom",
            fontsize=font_pt,
            arrowprops=dict(arrowstyle="-", lw=0.65, color="0.35", ls="--"),
        )


# ==============================================================================
# 3. DATA LOADING & CHEMOMETRICS
# ==============================================================================
def read_spectrum_file(filepath: Path):
    for sep in [";", ",", "\t", r"\s+"]:
        try:
            temp = pd.read_csv(filepath, sep=sep, header=None,
                               encoding="utf-8-sig", engine="python")
            if temp.shape[1] >= 2:
                c0 = pd.to_numeric(
                    temp.iloc[:, 0].astype(str).str.replace(",", ".", regex=False),
                    errors="coerce"
                )
                c1 = pd.to_numeric(
                    temp.iloc[:, 1].astype(str).str.replace(",", ".", regex=False),
                    errors="coerce"
                )
                mask = c0.notna() & c1.notna()
                if mask.sum() > 5:
                    x = c0[mask].values.astype(float)
                    y = c1[mask].values.astype(float)
                    order = np.argsort(x)
                    return x[order], y[order]
        except Exception:
            continue
    raise ValueError(f"Cannot parse spectral data in: {filepath.name}")


def load_spectra_folder(folder: Path, time_mode: str, time_val: float):
    files = []
    for ext in ("*.csv", "*.txt", "*.dpt"):
        files.extend(glob.glob(str(folder / ext)))

    files = sorted(
        files,
        key=lambda p: [int(c) if c.isdigit() else c.lower()
                       for c in re.split(r"(\d+)", Path(p).name)]
    )
    if not files:
        raise FileNotFoundError(f"No CSV/TXT/DPT files found in: {folder}")

    x_ref, y0 = read_spectrum_file(Path(files[0]))
    y_list = [y0]
    for f in files[1:]:
        cx, cy = read_spectrum_file(Path(f))
        if len(cx) == len(x_ref) and np.allclose(cx, x_ref, atol=1e-3):
            y_list.append(cy)
        else:
            y_list.append(np.interp(x_ref, cx, cy))

    X = np.vstack(y_list)
    n = X.shape[0]
    if time_mode == "total_min":
        time_min = np.linspace(0.0, time_val, n)
    else:
        time_min = np.arange(n, dtype=float) * (time_val / 60.0)

    return {"wn": x_ref, "X": X, "time": time_min, "n_files": n}


def slice_range(wn: np.ndarray, X: np.ndarray, wn_min: float, wn_max: float):
    lo, hi = min(wn_min, wn_max), max(wn_min, wn_max)
    m = (wn >= lo) & (wn <= hi)
    if m.sum() < 5:
        raise ValueError(f"Too few spectral points in range {lo}–{hi} cm⁻¹ (found {m.sum()}).")
    return wn[m], X[:, m]


def als_baseline(y, lam=1e6, p=0.01):
    return baseline_als(y, lam=lam, p=p, niter=10)


def rubberband_baseline(y_spectrum):
    """Lower convex hull baseline interpolation on sorted (x, y) pairs."""
    n = len(y_spectrum)
    if n < 3:
        return np.zeros_like(y_spectrum)
    x = np.arange(n, dtype=float)
    points = np.column_stack([x, y_spectrum])
    try:
        hull = ConvexHull(points)
        v = hull.vertices
        pos_start = int(np.where(v == 0)[0][0])
        v_rot = np.roll(v, -pos_start)
        pos_end = int(np.where(v_rot == n - 1)[0][0])
        lower_idx = np.sort(v_rot[:pos_end + 1])

        chord = np.interp(x, [0.0, float(n - 1)], [y_spectrum[0], y_spectrum[-1]])
        if np.any(points[lower_idx, 1] > chord[lower_idx] + 1e-9):
            lower_idx = np.sort(np.concatenate([v_rot[pos_end:], [0]]))

        return np.interp(x, points[lower_idx, 0], points[lower_idx, 1])
    except Exception:
        return np.interp(x, [0.0, float(n - 1)], [y_spectrum[0], y_spectrum[-1]])


def preprocess_matrix(X_raw: np.ndarray, cfg: dict):
    d = X_raw.copy()
    sg_win = max(5, int(cfg["sg_win"]))
    if sg_win % 2 == 0:
        sg_win += 1
    if cfg["als"]:
        d -= np.apply_along_axis(als_baseline, 1, d, lam=cfg["als_lam"])
    if cfg["rubberband"]:
        d -= np.apply_along_axis(rubberband_baseline, 1, d)
    if cfg["smooth"]:
        d = savgol_filter(d, sg_win, 2, axis=1)
    if cfg["snv"]:
        d = (d - d.mean(axis=1)[:, None]) / (d.std(axis=1)[:, None] + 1e-9)
    if cfg["minmax"]:
        d = (d - d.min(axis=1)[:, None]) / (d.max(axis=1)[:, None] - d.min(axis=1)[:, None] + 1e-9)
    if cfg["area"]:
        trap_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        d = d / (trap_fn(np.abs(d), axis=1)[:, None] + 1e-9)
    return d


def _pava(y):
    n = len(y)
    if n == 0:
        return y
    y_new = y.copy()
    pool, weights = [y_new[0]], [1]
    for i in range(1, n):
        pool.append(y_new[i])
        weights.append(1)
        while len(pool) > 1 and pool[-2] > pool[-1]:
            m1, m2 = pool.pop(), pool.pop()
            w1, w2 = weights.pop(), weights.pop()
            pool.append((m1 * w1 + m2 * w2) / (w1 + w2))
            weights.append(w1 + w2)
    i = 0
    for val, w in zip(pool, weights):
        y_new[i:i + w] = val
        i += w
    return y_new


def _unimodality_constraint(c_vec):
    m = np.argmax(c_vec)
    left = _pava(c_vec[:m + 1])
    right_rev = _pava(c_vec[m:][::-1])
    return np.concatenate((left[:-1], right_rev[::-1]))


def simplisma_init(D, n_comp, noise_frac=0.05):
    """Deterministic SIMPLISMA selection of n_comp purest spectra from D."""
    n_spec, _ = D.shape
    D_pos = np.maximum(D, 0.0)
    if np.count_nonzero(np.linalg.norm(D_pos, axis=1) > 1e-12) < n_comp:
        D_pos = np.abs(D)

    mean_spec = np.mean(D_pos, axis=0)
    alpha = noise_frac * float(np.max(mean_spec)) + 1e-12

    row_mean = np.mean(D_pos, axis=1)
    row_std = np.std(D_pos, axis=1)
    purity = row_std / (row_mean + alpha)
    lengths = np.sqrt(row_std ** 2 + (row_mean + alpha) ** 2) + 1e-12
    V = D_pos / lengths[:, None]

    selected, basis = [], []
    remaining = np.ones(n_spec, dtype=bool)

    for step in range(n_comp):
        if step == 0:
            weights = np.ones(n_spec)
        else:
            Q = np.array(basis)
            proj = Q @ V.T
            weights = np.maximum(0.0, np.sum(V ** 2, axis=1) - np.sum(proj ** 2, axis=0))

        scores = purity * weights
        scores[~remaining] = -1.0
        best_idx = int(np.argmax(scores))
        selected.append(best_idx)
        remaining[best_idx] = False

        vec = V[best_idx].copy()
        for q in basis:
            vec = vec - np.dot(vec, q) * q
        v_norm = np.linalg.norm(vec)
        if v_norm > 1e-12:
            basis.append(vec / v_norm)

    S = D_pos[selected, :].copy()
    s_norms = np.linalg.norm(S, axis=1, keepdims=True)
    s_norms[s_norms < 1e-12] = 1.0
    S = S / s_norms

    C = np.zeros((n_spec, n_comp))
    for k in range(n_spec):
        C[k, :], _ = nnls(S.T, D[k, :])
    return C, S


def calculate_r2(D, C, S):
    ss_res = float(np.sum((D - C @ S) ** 2))
    ss_tot_unc = max(float(np.sum(D ** 2)), 1e-15)
    r2_unc = 100.0 * (1.0 - ss_res / ss_tot_unc)
    D_cen = D - np.mean(D, axis=0)
    ss_tot_cen = max(float(np.sum(D_cen ** 2)), 1e-15)
    r2_cen = 100.0 * (1.0 - ss_res / ss_tot_cen)
    return r2_unc, r2_cen


def run_mcr_als(D, time, n_comp, use_unimodality=False, tol=1e-6, max_iter=500, init_method="SIMPLISMA"):
    n_spec, n_pts = D.shape
    if n_comp < 1 or n_comp > min(n_spec, n_pts):
        raise ValueError(f"Number of components K={n_comp} must be between 1 and {min(n_spec, n_pts)}.")

    if init_method == "SIMPLISMA":
        C, S = simplisma_init(D, n_comp, noise_frac=0.05)
    else:
        pca = PCA(n_components=n_comp)
        C = np.abs(pca.fit_transform(D))
        S = np.zeros((n_comp, n_pts))

    d_norm = max(float(np.sum(D ** 2)), 1e-15)
    best_lof = np.inf
    best_C, best_S = C.copy(), S.copy()
    mse_old = None

    for _ in range(max_iter):
        for j in range(n_pts):
            S[:, j], _ = nnls(C, D[:, j])

        s_norms = np.linalg.norm(S, axis=1, keepdims=True)
        s_norms[s_norms < 1e-12] = 1.0
        S = S / s_norms
        C = C * s_norms.T

        for k in range(n_spec):
            C[k, :], _ = nnls(S.T, D[k, :])

        if use_unimodality:
            for j in range(n_comp):
                C[:, j] = _unimodality_constraint(C[:, j])

        resid = D - C @ S
        ss_res = float(np.sum(resid ** 2))
        mse_new = ss_res / resid.size
        lof_new = 100.0 * np.sqrt(ss_res / d_norm)

        if lof_new < best_lof:
            best_lof = lof_new
            best_C = C.copy()
            best_S = S.copy()

        if mse_old is not None and abs(mse_old - mse_new) / max(mse_old, 1e-15) < tol:
            break
        mse_old = mse_new

    s_norms = np.linalg.norm(best_S, axis=1, keepdims=True)
    s_norms[s_norms < 1e-12] = 1.0
    S_norm = best_S / s_norms
    C_scaled = best_C * s_norms.T

    com = (time @ C_scaled) / np.maximum(C_scaled.sum(axis=0), 1e-12)
    order = np.argsort(com)
    return C_scaled[:, order], S_norm[order, :], best_lof


def compute_pca(D, n_comp=4):
    n_comp = min(n_comp, D.shape[0], D.shape[1])
    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(D)
    return scores, pca.components_, pca.explained_variance_ratio_ * 100.0


def compute_scree_ind(D, max_k=12):
    _, s, _ = np.linalg.svd(D, full_matrices=False)
    eig = s ** 2
    r, c = D.shape
    sm = min(r, c)
    lg = max(r, c)
    k_vals = np.arange(1, min(sm, max_k))
    ind = np.array([(np.sqrt(np.sum(eig[k:]) / (lg * (sm - k)))) / ((sm - k) ** 2) for k in k_vals])
    return eig[:10], k_vals, ind


def compute_wfa_clean(D, time, win=10, n_sv=5):
    n = D.shape[0]
    win = min(win, max(2, n - 1))
    half = win // 2
    t_out, sv_traces = [], []
    for i in range(n - win + 1):
        s = np.linalg.svd(D[i:i + win, :], compute_uv=False)
        t_out.append(time[i + half])
        sv_traces.append(s[:n_sv])
    return np.array(t_out), np.log10(np.array(sv_traces) + 1e-10)


def compute_efa(D, time, k_sv=6):
    n_spec, n_pts = D.shape
    k_sv = min(n_spec, n_pts, k_sv)
    fwd, bwd = [], []
    for i in range(2, n_spec + 1):
        s = np.linalg.svd(D[:i, :], compute_uv=False)
        pad = np.zeros(k_sv)
        pad[:min(len(s), k_sv)] = s[:k_sv]
        fwd.append(pad)
    for i in range(n_spec - 1, 1, -1):
        s = np.linalg.svd(D[i - 1:, :], compute_uv=False)
        pad = np.zeros(k_sv)
        pad[:min(len(s), k_sv)] = s[:k_sv]
        bwd.append(pad)
    bwd = bwd[::-1]
    return time[1:], np.log10(np.array(fwd) + 1e-20), time[:-2], np.log10(np.array(bwd) + 1e-20)


# ==============================================================================
# 4. FIGURE BUILDERS (JOURNAL-WIDTH AWARE)
# ==============================================================================
def _plot_spec_panel(ax, wn, X, time, cmap, norm, label, title, wn_min, wn_max,
                     j_spec, invert_wn=True, peaks=None, show_peaks=True,
                     custom_bands=None, include_wn=True, n_lines=35, use_eps_safe=False):
    wn_sub, X_sub = slice_range(wn, X, wn_min, wn_max)
    indices = np.unique(np.linspace(0, X_sub.shape[0] - 1, n_lines, dtype=int))
    line_alpha = 1.0 if use_eps_safe else 0.80
    for idx in indices:
        ax.plot(wn_sub, X_sub[idx], color=cmap(norm(time[idx])), lw=0.70, alpha=line_alpha)
    ax.plot(wn_sub, X_sub[0], color=cmap(0.0), lw=1.3)
    ax.plot(wn_sub, X_sub[-1], color=cmap(1.0), lw=1.3)

    pad_ylim(ax, [X_sub], top_frac=0.22, bottom_frac=0.05)
    lo, hi = min(wn_min, wn_max), max(wn_min, wn_max)
    ax.set_xlim(hi, lo) if invert_wn else ax.set_xlim(lo, hi)

    ann_pt = max(5.5, j_spec["base_pt"] - 1.5)
    if show_peaks and peaks:
        yb, yt = ax.get_ylim()
        span = yt - yb
        for pos, text, choice in peaks:
            if not (wn_sub.min() <= pos <= wn_sub.max()):
                continue
            near = np.argmin(np.abs(wn_sub - pos))
            yv = X_sub[-1, near] if choice == "end" else X_sub[0, near]
            ax.annotate(
                text, xy=(pos, yv),
                xytext=(pos, min(yv + 0.14 * span, yt - 0.08 * span)),
                ha="center", va="bottom", fontsize=ann_pt,
                arrowprops=dict(arrowstyle="-", lw=0.55, color="0.35"),
            )

    if custom_bands:
        annotate_custom_bands(ax, wn_sub, [X_sub[0], X_sub[-1], X_sub.max(axis=0)],
                              custom_bands, include_wn=include_wn, font_pt=ann_pt)

    ax.set_title(title)
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax.set_ylabel("ATR Absorbance (a.u.)")
    if label:
        add_panel_label(ax, label, j_spec)


H2O_PEAKS_A = [(1639, r"1639 $\delta(\mathrm{H\text{-}O\text{-}H})$", "start"), (1672, "1665–1678", "end")]
H2O_PEAKS_B = [(617, "617", "end"), (756, r"756 $\nu_{\mathrm{s}}(\mathrm{C\text{-}N})$", "end"),
               (948, r"948 $\nu(\mathrm{N\text{-}O})$", "end"), (1241, "1241", "end"), (1475, "1480/1470", "end")]
D2O_PEAKS_C = [(1210, r"1210 $\delta(\mathrm{D\text{-}O\text{-}D})$", "start"),
               (1249, "1240/1258", "end"), (1130, "1130", "end")]
D2O_PEAKS_D = [(1473, "1480/1466", "end"), (1400, "1400", "end")]


def build_fig_drying_h2o(h2o, rng, j_spec, width_mode, invert_wn=True, split_b=False,
                         show_peaks=True, custom_bands=None, include_wn=True, use_eps_safe=False):
    cmap = mpl.colormaps["coolwarm"]
    norm = Normalize(vmin=h2o["time"].min(), vmax=h2o["time"].max())
    a1, a2 = rng["h_f1a"]
    w = resolve_width(j_spec, width_mode, default_cols=2)

    if not split_b:
        b1, b2 = rng["h_f1b"]
        fig = Figure(figsize=(w, w * 0.41), constrained_layout=True)
        axes = fig.subplots(1, 2)
        _plot_spec_panel(axes[0], h2o["wn"], h2o["X"], h2o["time"], cmap, norm, "a",
                         rf"$\mathrm{{H_2O}}$ ({a1:g}–{a2:g} $\mathrm{{cm^{{-1}}}}$)",
                         a1, a2, j_spec, invert_wn, H2O_PEAKS_A, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
        _plot_spec_panel(axes[1], h2o["wn"], h2o["X"], h2o["time"], cmap, norm, "b",
                         rf"$\mathrm{{H_2O}}$ ({b1:g}–{b2:g} $\mathrm{{cm^{{-1}}}}$)",
                         b1, b2, j_spec, invert_wn, H2O_PEAKS_B, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
    else:
        b1a, b1b = rng["h_f1b1"]
        b2a, b2b = rng["h_f1b2"]
        fig = Figure(figsize=(w, w * 0.36), constrained_layout=True)
        axes = fig.subplots(1, 3)
        _plot_spec_panel(axes[0], h2o["wn"], h2o["X"], h2o["time"], cmap, norm, "a",
                         rf"$\mathrm{{H_2O}}$ ({a1:g}–{a2:g})", a1, a2, j_spec, invert_wn, H2O_PEAKS_A, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
        _plot_spec_panel(axes[1], h2o["wn"], h2o["X"], h2o["time"], cmap, norm, "b",
                         rf"$\mathrm{{H_2O}}$ ({b1a:g}–{b1b:g})", b1a, b1b, j_spec, invert_wn, H2O_PEAKS_B, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
        _plot_spec_panel(axes[2], h2o["wn"], h2o["X"], h2o["time"], cmap, norm, "c",
                         rf"$\mathrm{{H_2O}}$ ({b2a:g}–{b2b:g})", b2a, b2b, j_spec, invert_wn, H2O_PEAKS_B, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)

    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                        ax=list(axes), location="right", fraction=0.025, pad=0.02)
    cbar.set_label("Drying time (min)")
    return fig


def build_fig_drying_d2o(d2o, rng, j_spec, width_mode, invert_wn=True, show_peaks=True,
                         custom_bands=None, include_wn=True, use_eps_safe=False):
    cmap = mpl.colormaps["coolwarm"]
    norm = Normalize(vmin=d2o["time"].min(), vmax=d2o["time"].max())
    c1, c2 = rng["d_f1c"]
    d1, d2 = rng["d_f1d"]
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.41), constrained_layout=True)
    axes = fig.subplots(1, 2)
    _plot_spec_panel(axes[0], d2o["wn"], d2o["X"], d2o["time"], cmap, norm, "a",
                     rf"$\mathrm{{D_2O}}$ ({c1:g}–{c2:g} $\mathrm{{cm^{{-1}}}}$)",
                     c1, c2, j_spec, invert_wn, D2O_PEAKS_C, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
    _plot_spec_panel(axes[1], d2o["wn"], d2o["X"], d2o["time"], cmap, norm, "b",
                     rf"$\mathrm{{D_2O}}$ ({d1:g}–{d2:g} $\mathrm{{cm^{{-1}}}}$)",
                     d1, d2, j_spec, invert_wn, D2O_PEAKS_D, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                        ax=list(axes), location="right", fraction=0.025, pad=0.02)
    cbar.set_label("Drying time (min)")
    return fig


def build_fig_1_combined(h2o, d2o, rng, j_spec, width_mode, invert_wn=True, split_b=False,
                         show_peaks=True, custom_bands=None, include_wn=True, use_eps_safe=False):
    cmap = mpl.colormaps["coolwarm"]
    norm_h2o = Normalize(vmin=h2o["time"].min(), vmax=h2o["time"].max())
    norm_d2o = Normalize(vmin=d2o["time"].min(), vmax=d2o["time"].max())
    a1, a2 = rng["h_f1a"]
    c1, c2 = rng["d_f1c"]
    d1, d2 = rng["d_f1d"]
    w = resolve_width(j_spec, width_mode, default_cols=2)

    if not split_b:
        b1, b2 = rng["h_f1b"]
        fig = Figure(figsize=(w, w * 0.74), constrained_layout=True)
        gs = GridSpec(2, 2, figure=fig)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])
        top_axes = [ax_a, ax_b]
    else:
        b1a, b1b = rng["h_f1b1"]
        b2a, b2b = rng["h_f1b2"]
        fig = Figure(figsize=(w, w * 0.68), constrained_layout=True)
        gs = GridSpec(2, 6, figure=fig)
        ax_a = fig.add_subplot(gs[0, 0:2])
        ax_b1 = fig.add_subplot(gs[0, 2:4])
        ax_b2 = fig.add_subplot(gs[0, 4:6])
        ax_c = fig.add_subplot(gs[1, 0:3])
        ax_d = fig.add_subplot(gs[1, 3:6])
        top_axes = [ax_a, ax_b1, ax_b2]

    _plot_spec_panel(ax_a, h2o["wn"], h2o["X"], h2o["time"], cmap, norm_h2o, "a",
                     rf"$\mathrm{{H_2O}}$ ({a1:g}–{a2:g})", a1, a2, j_spec, invert_wn, H2O_PEAKS_A, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
    if not split_b:
        _plot_spec_panel(ax_b, h2o["wn"], h2o["X"], h2o["time"], cmap, norm_h2o, "b",
                         rf"$\mathrm{{H_2O}}$ ({b1:g}–{b2:g})", b1, b2, j_spec, invert_wn, H2O_PEAKS_B, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
    else:
        _plot_spec_panel(ax_b1, h2o["wn"], h2o["X"], h2o["time"], cmap, norm_h2o, "b",
                         rf"$\mathrm{{H_2O}}$ ({b1a:g}–{b1b:g})", b1a, b1b, j_spec, invert_wn, H2O_PEAKS_B, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
        _plot_spec_panel(ax_b2, h2o["wn"], h2o["X"], h2o["time"], cmap, norm_h2o, "c",
                         rf"$\mathrm{{H_2O}}$ ({b2a:g}–{b2b:g})", b2a, b2b, j_spec, invert_wn, H2O_PEAKS_B, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)

    lbl_c = "d" if split_b else "c"
    lbl_d = "e" if split_b else "d"
    _plot_spec_panel(ax_c, d2o["wn"], d2o["X"], d2o["time"], cmap, norm_d2o, lbl_c,
                     rf"$\mathrm{{D_2O}}$ ({c1:g}–{c2:g})", c1, c2, j_spec, invert_wn, D2O_PEAKS_C, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)
    _plot_spec_panel(ax_d, d2o["wn"], d2o["X"], d2o["time"], cmap, norm_d2o, lbl_d,
                     rf"$\mathrm{{D_2O}}$ ({d1:g}–{d2:g})", d1, d2, j_spec, invert_wn, D2O_PEAKS_D, show_peaks, custom_bands, include_wn, use_eps_safe=use_eps_safe)

    cb1 = fig.colorbar(ScalarMappable(norm=norm_h2o, cmap=cmap), ax=top_axes, location="right", fraction=0.025, pad=0.02)
    cb1.set_label("Drying time (min)")
    cb2 = fig.colorbar(ScalarMappable(norm=norm_d2o, cmap=cmap), ax=[ax_c, ax_d], location="right", fraction=0.025, pad=0.02)
    cb2.set_label("Drying time (min)")
    return fig


def _fill_mcr_pair(ax_c, ax_s, d, lc, ls, j_spec, invert_wn=True, custom_bands=None, include_wn=True):
    for k in range(d["C"].shape[1]):
        c = PALETTE[k % len(PALETTE)]
        ax_c.plot(d["time"], d["C"][:, k], color=c, label=f"Comp. {k+1}")
        ax_s.plot(d["wn"], d["ST"][k, :], color=c, label=f"Comp. {k+1}")
    r2_unc = 100.0 * (1.0 - (d["lof"] / 100.0) ** 2)
    ax_c.set_title(f"{d['title']} – Profiles (LOF={d['lof']:.2f}%, $R^2$={r2_unc:.2f}%)")
    ax_c.set_xlabel("Drying time (min)")
    ax_c.set_ylabel("Relative concentration (a.u.)")
    pad_ylim(ax_c, [d["C"]], top_frac=0.22, bottom_frac=0.05)
    ax_c.legend(loc="best")
    add_panel_label(ax_c, lc, j_spec)

    ax_s.set_title(f"{d['title']} – Pure Spectra")
    ax_s.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax_s.set_ylabel("Normalized absorbance (a.u.)")
    ax_s.set_xlim(d["wn"].max(), d["wn"].min()) if invert_wn else ax_s.set_xlim(d["wn"].min(), d["wn"].max())
    pad_ylim(ax_s, [d["ST"]], top_frac=0.18, bottom_frac=0.05)
    if custom_bands:
        annotate_custom_bands(ax_s, d["wn"], list(d["ST"]), custom_bands,
                              include_wn=include_wn, font_pt=max(5.5, j_spec["base_pt"] - 1.5))
    add_panel_label(ax_s, ls, j_spec)


def build_fig_mcr_single(mcr_dict, j_spec, width_mode, invert_wn=True, custom_bands=None, include_wn=True):
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.39), constrained_layout=True)
    ax_c, ax_s = fig.subplots(1, 2)
    _fill_mcr_pair(ax_c, ax_s, mcr_dict, "a", "b", j_spec, invert_wn, custom_bands, include_wn)
    return fig


def build_fig_2_combined(mcr_h2o, mcr_d2o, j_spec, width_mode, invert_wn=True, custom_bands=None, include_wn=True):
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.72), constrained_layout=True)
    axes = fig.subplots(2, 2)
    _fill_mcr_pair(axes[0, 0], axes[0, 1], mcr_h2o, "a", "b", j_spec, invert_wn, custom_bands, include_wn)
    _fill_mcr_pair(axes[1, 0], axes[1, 1], mcr_d2o, "c", "d", j_spec, invert_wn, custom_bands, include_wn)
    return fig


def _fill_pca_ax(fig, ax, d, j_spec, lbl=None):
    sc, t = d["scores"], d["time"]
    norm = Normalize(vmin=t.min(), vmax=t.max())
    cmap = mpl.colormaps["viridis"]
    ax.plot(sc[:, 0], sc[:, 1], color="0.75", lw=0.7, zorder=1)
    pts = ax.scatter(sc[:, 0], sc[:, 1], c=t, cmap=cmap, norm=norm,
                     s=12, edgecolors="k", linewidths=0.2, zorder=2)
    ax.scatter(sc[0, 0], sc[0, 1], s=48, marker="s", facecolors="none",
               edgecolors="red", linewidths=1.1, zorder=3, label="Start")
    ax.scatter(sc[-1, 0], sc[-1, 1], s=58, marker="*", color="red", zorder=3, label="End")
    ax.axhline(0, color="0.8", lw=0.6, ls="--", zorder=0)
    ax.axvline(0, color="0.8", lw=0.6, ls="--", zorder=0)
    ax.set_xlabel(f"PC1 ({d['evr'][0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({d['evr'][1]:.1f}%)")
    ax.set_title(d["title"])
    ax.legend(loc="best")
    if lbl:
        add_panel_label(ax, lbl, j_spec)
    cbar = fig.colorbar(pts, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Drying time (min)")


def build_fig_pca_single(pca_dict, j_spec, width_mode):
    w = resolve_width(j_spec, width_mode, default_cols=1)
    fig = Figure(figsize=(w, w * 0.80), constrained_layout=True)
    ax = fig.add_subplot(111)
    _fill_pca_ax(fig, ax, pca_dict, j_spec, lbl=None)
    return fig


def build_fig_pca_scores_loadings(wn, scores, loadings, evr, time, title, j_spec, width_mode,
                                  invert_wn=True, custom_bands=None, include_wn=True):
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.41), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    _fill_pca_ax(fig, ax1, {"scores": scores, "evr": evr, "time": time, "title": f"{title} – Scores"}, j_spec, "a")
    plotted = []
    for k in range(min(3, loadings.shape[0])):
        ax2.plot(wn, loadings[k], color=PALETTE[k], label=f"PC{k+1} ({evr[k]:.1f}%)")
        plotted.append(loadings[k])
    ax2.axhline(0, color="0.7", lw=0.7, ls="--")
    ax2.set_xlim(wn.max(), wn.min()) if invert_wn else ax2.set_xlim(wn.min(), wn.max())
    pad_ylim(ax2, plotted)
    if custom_bands:
        annotate_custom_bands(ax2, wn, plotted, custom_bands, include_wn=include_wn,
                              font_pt=max(5.5, j_spec["base_pt"] - 1.5))
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("PCA Loading (a.u.)")
    ax2.set_title(f"{title} – Loadings")
    ax2.legend(loc="best")
    add_panel_label(ax2, "b", j_spec)
    return fig


def build_fig_3_combined(pca_h2o, pca_d2o, j_spec, width_mode):
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.43), constrained_layout=True)
    axes = fig.subplots(1, 2)
    _fill_pca_ax(fig, axes[0], pca_h2o, j_spec, "a")
    _fill_pca_ax(fig, axes[1], pca_d2o, j_spec, "b")
    return fig


def build_classic_fig(items, title, wn_min, wn_max, j_spec, width_mode, mode="stacked",
                      normalize=True, offset_step=1.15, invert_wn=True, dft_info=None,
                      custom_bands=None, include_wn=True):
    w = resolve_width(j_spec, width_mode, default_cols=1)
    fig = Figure(figsize=(w, w * 0.78), constrained_layout=True)
    ax = fig.add_subplot(111)
    y_all = []
    curve_interp = []
    wn_common = None

    for i, item in enumerate(items):
        wn, y = read_spectrum_file(Path(item["path"]))
        m = (wn >= min(wn_min, wn_max)) & (wn <= max(wn_min, wn_max))
        if m.sum() < 2:
            continue
        wn_s, y_s = wn[m], y[m]
        if normalize:
            y_s = (y_s - y_s.min()) / (y_s.max() - y_s.min() + 1e-12)
        shift = i * offset_step if mode == "stacked" else 0.0
        y_plot = y_s + shift
        y_all.append(y_plot)
        if wn_common is None:
            wn_common = wn_s
            curve_interp.append(y_plot)
        else:
            curve_interp.append(np.interp(wn_common, wn_s, y_plot))

        c = PALETTE[i % len(PALETTE)]
        ax.plot(wn_s, y_plot, color=c, lw=1.15, label=item["label"])
        if mode == "stacked":
            y_anchor = y_plot[0] if invert_wn else y_plot[-1]
            ax.text(0.99, y_anchor + 0.04, item["label"],
                    transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=max(5.5, j_spec["base_pt"] - 1.0),
                    color=c, fontweight="bold")

    if dft_info is not None:
        dw, di = read_spectrum_file(Path(dft_info["path"]))
        dw = dw * dft_info["scale"]
        m_d = (dw >= min(wn_min, wn_max)) & (dw <= max(wn_min, wn_max))
        if m_d.sum() > 0:
            dw, di = dw[m_d], di[m_d]
            di = 0.85 * di / (di.max() + 1e-12)
            base = -1.0 if mode == "stacked" else 0.0
            ax.vlines(dw, base, base + di, color="0.25", lw=0.95, label="DFT (scaled)")
            y_all.append(np.array([base, base + di.max()]))

    if not y_all:
        raise ValueError("No spectral points found in the selected wavenumber window!")

    lo, hi = min(wn_min, wn_max), max(wn_min, wn_max)
    ax.set_xlim(hi, lo) if invert_wn else ax.set_xlim(lo, hi)
    pad_ylim(ax, y_all, top_frac=0.16, bottom_frac=0.06)

    if custom_bands and wn_common is not None:
        annotate_custom_bands(ax, wn_common, curve_interp, custom_bands,
                              include_wn=include_wn, font_pt=max(5.5, j_spec["base_pt"] - 1.5))

    ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax.set_ylabel("Normalized absorbance (a.u.)" if normalize else "Absorbance (a.u.)")
    if mode == "stacked":
        ax.set_yticks([])
    else:
        ax.legend(loc="best")
    ax.set_title(title)
    return fig


def build_si_scree_ind(D, title, j_spec, width_mode):
    eig, k_vals, ind = compute_scree_ind(D)
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.40), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.semilogy(np.arange(1, len(eig) + 1), eig, "o-", color="#0072B2", ms=4)
    ax1.set_title(f"{title} – Scree Plot")
    ax1.set_xlabel("Factor index")
    ax1.set_ylabel("Eigenvalue")
    add_panel_label(ax1, "a", j_spec)

    ax2.plot(k_vals, ind, "s-", color="#D55E00", ms=4)
    k_opt = k_vals[np.argmin(ind)]
    ax2.axvline(k_opt, color="0.4", ls="--", lw=0.9, label=f"min IND ($K={k_opt}$)")
    ax2.set_title(f"{title} – Malinowski IND")
    ax2.set_xlabel("Number of factors $K$")
    ax2.set_ylabel("IND function")
    ax2.legend(loc="best")
    add_panel_label(ax2, "b", j_spec)
    return fig


def build_si_wfa_efa(D, time, title, j_spec, width_mode, win=10):
    t_wfa, log_sv = compute_wfa_clean(D, time, win=win, n_sv=5)
    t_fwd, fwd, t_bwd, bwd = compute_efa(D, time, k_sv=6)
    w = resolve_width(j_spec, width_mode, default_cols=2)
    fig = Figure(figsize=(w, w * 0.41), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    for k in range(log_sv.shape[1]):
        ax1.plot(t_wfa, log_sv[:, k], color=PALETTE[k % len(PALETTE)], label=f"SV{k+1}")
    ax1.set_title(f"{title} – WFA ($w={win}$)")
    ax1.set_xlabel("Drying time (min)")
    ax1.set_ylabel(r"$\log_{10}(\mathrm{SV})$")
    ax1.legend(loc="best", ncol=2)
    add_panel_label(ax1, "a", j_spec)

    for k in range(fwd.shape[1]):
        c = PALETTE[k % len(PALETTE)]
        ax2.plot(t_fwd, fwd[:, k], color=c, ls="-", label=f"SV{k+1}" if k < 4 else None)
        ax2.plot(t_bwd, bwd[:, k], color=c, ls="--")
    ax2.set_title(f"{title} – EFA (solid: fwd, dashed: bwd)")
    ax2.set_xlabel("Drying time (min)")
    ax2.set_ylabel(r"$\log_{10}(\mathrm{SV})$")
    if fwd.size > 0 and np.any(fwd > -19):
        ax2.set_ylim(bottom=np.nanmin(fwd[fwd > -19]) - 0.8, top=np.nanmax(fwd) + 0.6)
    add_panel_label(ax2, "b", j_spec)
    return fig


def build_si_loadings(wn, loadings, evr, title, j_spec, width_mode, invert_wn=True):
    w = resolve_width(j_spec, width_mode, default_cols=1)
    fig = Figure(figsize=(w, w * 0.65), constrained_layout=True)
    ax = fig.add_subplot(111)
    for k in range(min(3, loadings.shape[0])):
        ax.plot(wn, loadings[k], color=PALETTE[k], label=f"PC{k+1} ({evr[k]:.1f}%)")
    ax.axhline(0, color="0.7", lw=0.7, ls="--")
    ax.set_xlim(wn.max(), wn.min()) if invert_wn else ax.set_xlim(wn.min(), wn.max())
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax.set_ylabel("PCA Loading (a.u.)")
    ax.set_title(title)
    ax.legend(loc="best")
    return fig


def build_si_2nd_deriv(wn, X_raw, time, sg_win, title, j_spec, width_mode, invert_wn=True,
                       custom_bands=None, include_wn=True, use_eps_safe=False):
    if sg_win % 2 == 0:
        sg_win += 1
    d2X = savgol_filter(X_raw, sg_win, 2, deriv=2, axis=1)
    w = resolve_width(j_spec, width_mode, default_cols=1)
    fig = Figure(figsize=(w, w * 0.68), constrained_layout=True)
    ax = fig.add_subplot(111)
    cmap = mpl.colormaps["coolwarm"]
    norm = Normalize(vmin=time.min(), vmax=time.max())
    for idx in np.unique(np.linspace(0, X_raw.shape[0] - 1, 25, dtype=int)):
        ax.plot(wn, d2X[idx], color=cmap(norm(time[idx])), lw=0.75, alpha=1.0 if use_eps_safe else 0.85)
    ax.set_xlim(wn.max(), wn.min()) if invert_wn else ax.set_xlim(wn.min(), wn.max())
    pad_ylim(ax, [d2X])
    if custom_bands:
        annotate_custom_bands(ax, wn, [d2X[0], d2X[-1]], custom_bands,
                              include_wn=include_wn, is_2nd_deriv=True,
                              font_pt=max(5.5, j_spec["base_pt"] - 1.5))
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax.set_ylabel(r"$\mathrm{d}^2 A / \mathrm{d}\tilde{\nu}^2$ (a.u.)")
    ax.set_title(title)
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cbar.set_label("Drying time (min)")
    return fig


# ==============================================================================
# 5. GUI APPLICATION
# ==============================================================================
DEFAULT_RANGES = {
    "h_f1a": (1550.0, 1950.0),
    "h_f1b": (550.0, 1550.0),
    "h_f1b1": (550.0, 1300.0),
    "h_f1b2": (1300.0, 1550.0),
    "h_mcr": (1300.0, 1550.0),
    "h_pca": (1550.0, 1950.0),
    "h_d2_1": (850.0, 1300.0),
    "h_d2_2": (1300.0, 1550.0),
    "h_si_mcr1": (550.0, 850.0),
    "h_si_mcr2": (1550.0, 1950.0),
    "d_f1c": (1000.0, 1300.0),
    "d_f1d": (1300.0, 1700.0),
    "d_mcr": (1000.9, 1300.0),
    "d_pca": (1000.9, 1300.0),
    "d_d2_1": (1000.9, 1300.0),
    "d_d2_2": (1300.0, 1700.0),
    "d_si_mcr": (1300.0, 1700.0),
}

BAND_SNIPPETS = [
    ("ν", r"$\nu$"),
    ("νs", r"$\nu_{\mathrm{s}}$"),
    ("νas", r"$\nu_{\mathrm{as}}$"),
    ("δ", r"$\delta$"),
    ("ρ", r"$\rho$"),
    ("CH₃", r"(CH$_3$)"),
    ("H–O–H", "(H–O–H)"),
    ("D–O–D", "(D–O–D)"),
    ("N–O", "(N–O)"),
    ("C–N", "(C–N)"),
]


class SpectraPubStudio:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("SpectraPub Studio | Publication Figure Generator")
        self.root.geometry("1380x860")
        self.root.minsize(1120, 720)
        self.root.configure(bg="#f4f6f9")
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.h2o = None
        self.d2o = None
        self.figures_cache = {}
        self.classic_items = []
        self.dft_path = tk.StringVar(master=self.root, value="")
        self.dft_scale = tk.DoubleVar(master=self.root, value=1.0)

        self.journal_name = tk.StringVar(master=self.root, value="Custom (Default)")
        self.width_mode = tk.StringVar(master=self.root, value="Auto")
        self.save_fmt = tk.StringVar(master=self.root, value="PDF + PNG")
        self.dpi_val = tk.IntVar(master=self.root, value=600)

        self.h2o_dir = tk.StringVar(master=self.root, value="")
        self.d2o_dir = tk.StringVar(master=self.root, value="")
        self.out_dir = tk.StringVar(master=self.root, value=str(Path("figures_publication").resolve()))

        self.h2o_t_mode = tk.StringVar(master=self.root, value="dt_sec")
        self.h2o_t_val = tk.DoubleVar(master=self.root, value=10.0)
        self.d2o_t_mode = tk.StringVar(master=self.root, value="dt_sec")
        self.d2o_t_val = tk.DoubleVar(master=self.root, value=10.0)

        self.target_mode = tk.StringVar(master=self.root, value="auto")
        self.make_combined = tk.BooleanVar(master=self.root, value=False)

        self.p_als = tk.BooleanVar(master=self.root, value=False)
        self.p_als_lam = tk.DoubleVar(master=self.root, value=1e6)
        self.p_rubber = tk.BooleanVar(master=self.root, value=False)
        self.p_smooth = tk.BooleanVar(master=self.root, value=False)
        self.p_sg_win = tk.IntVar(master=self.root, value=11)
        self.p_snv = tk.BooleanVar(master=self.root, value=False)
        self.p_minmax = tk.BooleanVar(master=self.root, value=False)
        self.p_area = tk.BooleanVar(master=self.root, value=False)

        self.mcr_h2o_k = tk.IntVar(master=self.root, value=3)
        self.mcr_d2o_k = tk.IntVar(master=self.root, value=4)
        self.mcr_init = tk.StringVar(master=self.root, value="SIMPLISMA")
        self.mcr_unimodal = tk.BooleanVar(master=self.root, value=False)
        self.mcr_thresh = tk.DoubleVar(master=self.root, value=1e-6)

        self.invert_wn = tk.BooleanVar(master=self.root, value=True)
        self.split_b = tk.BooleanVar(master=self.root, value=False)
        self.show_peaks = tk.BooleanVar(master=self.root, value=True)

        self.rng_vars = {
            k: (tk.DoubleVar(master=self.root, value=v[0]),
                tk.DoubleVar(master=self.root, value=v[1]))
            for k, v in DEFAULT_RANGES.items()
        }

        self.ah_sys = tk.StringVar(master=self.root, value="H2O")
        self.ah_min = tk.DoubleVar(master=self.root, value=1300.0)
        self.ah_max = tk.DoubleVar(master=self.root, value=1550.0)
        self.ah_k = tk.IntVar(master=self.root, value=3)
        self.ah_wfa = tk.IntVar(master=self.root, value=10)
        self.ah_kind = tk.StringVar(master=self.root, value="MCR-ALS")
        self.ah_fname = tk.StringVar(master=self.root, value="custom_analysis")
        self.evo_bands_include_wn = tk.BooleanVar(master=self.root, value=True)
        self.evo_bands_apply_main = tk.BooleanVar(master=self.root, value=False)

        self.cl_title = tk.StringVar(master=self.root, value="ATR-FTIR & Transmission Comparison")
        self.cl_fname = tk.StringVar(master=self.root, value="fig_classic_comparison")
        self.cl_wn_min = tk.DoubleVar(master=self.root, value=550.0)
        self.cl_wn_max = tk.DoubleVar(master=self.root, value=1800.0)
        self.cl_mode = tk.StringVar(master=self.root, value="stacked")
        self.cl_norm = tk.BooleanVar(master=self.root, value=True)
        self.cl_offset = tk.DoubleVar(master=self.root, value=1.15)
        self.cl_bands_include_wn = tk.BooleanVar(master=self.root, value=True)

        self.preview_choice = tk.StringVar(master=self.root, value="")

        self._setup_styles()
        self._build_layout()

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def _setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f6f9")
        style.configure("Bar.TFrame", background="#e2e8f0")
        style.configure("Card.TLabelframe", background="#ffffff", padding=8)
        style.configure("Card.TLabelframe.Label", background="#ffffff",
                        foreground="#0f172a", font=("Helvetica", 10, "bold"))
        style.configure("TLabel", background="#ffffff", foreground="#0f172a", font=("Helvetica", 10))
        style.configure("Bg.TLabel", background="#f4f6f9", foreground="#0f172a", font=("Helvetica", 10))
        style.configure("Bar.TLabel", background="#e2e8f0", foreground="#0f172a", font=("Helvetica", 10))
        style.configure("TCheckbutton", background="#ffffff", foreground="#0f172a", font=("Helvetica", 10))
        style.configure("TRadiobutton", background="#ffffff", foreground="#0f172a", font=("Helvetica", 10))
        style.configure("TEntry", fieldbackground="#ffffff", foreground="#0f172a")
        style.configure("TCombobox", fieldbackground="#ffffff", foreground="#0f172a")
        style.configure("TButton", font=("Helvetica", 10), padding=(6, 4))
        style.configure("Primary.TButton", background="#2563eb", foreground="white", font=("Helvetica", 10, "bold"))
        style.map("Primary.TButton", background=[("active", "#1d4ed8")])
        style.configure("Success.TButton", background="#059669", foreground="white", font=("Helvetica", 10, "bold"))
        style.map("Success.TButton", background=[("active", "#047857")])

    def _make_scrollable_tab(self, tab):
        canvas = tk.Canvas(tab, bg="#f4f6f9", highlightthickness=0, takefocus=0)
        sb = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_wheel(event):
            if canvas.winfo_exists():
                canvas.yview_scroll(int(-1 * event.delta), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _on_wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
        return inner

    def _build_band_editor(self, parent, include_wn_var: tk.BooleanVar, placeholder: str):
        wn_var = tk.StringVar(master=self.root, value="")
        lbl_var = tk.StringVar(master=self.root, value="")

        add_row = ttk.Frame(parent)
        add_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(add_row, text="cm⁻¹:").pack(side=tk.LEFT)
        e_wn = ttk.Entry(add_row, textvariable=wn_var, width=7)
        e_wn.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(add_row, text="Vibration:").pack(side=tk.LEFT)
        e_lbl = ttk.Entry(add_row, textvariable=lbl_var, width=16)
        e_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 4))

        last_target = {"widget": e_lbl}

        def insert_snippet(snippet):
            w = last_target["widget"]
            w.insert(tk.INSERT, snippet)
            w.focus_set()

        bar1 = ttk.Frame(parent)
        bar1.pack(fill=tk.X, pady=1)
        bar2 = ttk.Frame(parent)
        bar2.pack(fill=tk.X, pady=(0, 3))
        for idx, (lbl, snippet) in enumerate(BAND_SNIPPETS):
            target_bar = bar1 if idx < 5 else bar2
            ttk.Button(
                target_bar, text=lbl, width=max(4, len(lbl) + 1),
                command=lambda s=snippet: insert_snippet(s)
            ).pack(side=tk.LEFT, padx=1)

        txt = tk.Text(
            parent, height=4, font=("Menlo", 10),
            bg="#ffffff", fg="#0f172a",
            insertbackground="#0f172a",
            selectbackground="#bfdbfe", selectforeground="#0f172a",
            relief="solid", bd=1, takefocus=1
        )
        txt.insert("1.0", placeholder)

        def _focus_txt(event):
            last_target["widget"] = txt
            txt.focus_set()

        def _focus_entry(event):
            last_target["widget"] = e_lbl

        txt.bind("<Button-1>", _focus_txt)
        e_lbl.bind("<FocusIn>", _focus_entry)

        def add_from_form():
            w_str = wn_var.get().strip()
            l_str = lbl_var.get().strip()
            if not w_str or not l_str:
                messagebox.showinfo("Missing Input", "Enter both a wavenumber and a vibration label.", parent=self.root)
                return
            current = txt.get("1.0", tk.END)
            prefix = "" if current.endswith("\n") or not current.strip() else "\n"
            txt.insert(tk.END, f"{prefix}{w_str} ; {l_str}\n")
            wn_var.set("")
            lbl_var.set("")
            e_wn.focus_set()

        ttk.Button(add_row, text="+ Add", style="Primary.TButton",
                   command=add_from_form).pack(side=tk.LEFT, padx=2)
        ttk.Button(add_row, text="Clear",
                   command=lambda: txt.delete("1.0", tk.END)).pack(side=tk.LEFT)

        txt.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(parent, text="Display wavenumber above vibration label",
                        variable=include_wn_var).pack(anchor="w")
        return txt

    def _build_layout(self):
        header = ttk.Frame(self.root, padding=(12, 6))
        header.pack(side=tk.TOP, fill=tk.X)

        if self.on_close_callback is not None:
            ttk.Button(header, text="⬅ Main Menu", command=self.close_window).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(header, text="SpectraPub Studio", style="Bg.TLabel",
                  font=("Helvetica", 15, "bold")).pack(side=tk.LEFT)
        self.status_lbl = ttk.Label(header, text="Ready. Select a journal preset and load data.",
                                    style="Bg.TLabel", foreground="#475569")
        self.status_lbl.pack(side=tk.RIGHT)

        jbar = ttk.Frame(self.root, style="Bar.TFrame", padding=(12, 6))
        jbar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 6))

        ttk.Label(jbar, text="Journal preset:", style="Bar.TLabel",
                  font=("Helvetica", 10, "bold")).pack(side=tk.LEFT)
        j_combo = ttk.Combobox(
            jbar, textvariable=self.journal_name,
            values=list(JOURNAL_PRESETS.keys()), state="readonly", width=36
        )
        j_combo.pack(side=tk.LEFT, padx=(6, 12))
        j_combo.bind("<<ComboboxSelected>>", self._on_journal_selected)

        ttk.Label(jbar, text="Width:", style="Bar.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            jbar, textvariable=self.width_mode,
            values=["Auto", "1 column", "2 columns"], state="readonly", width=11
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(jbar, text="Format:", style="Bar.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            jbar, textvariable=self.save_fmt,
            values=list(FORMAT_OPTIONS.keys()), state="readonly", width=11
        ).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(jbar, text="DPI:", style="Bar.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            jbar, textvariable=self.dpi_val,
            values=[300, 500, 600, 1000], state="readonly", width=6
        ).pack(side=tk.LEFT, padx=(4, 12))

        self.journal_info_lbl = ttk.Label(
            jbar, text=JOURNAL_PRESETS[self.journal_name.get()]["note"],
            style="Bar.TLabel", foreground="#1e40af", font=("Helvetica", 9, "bold")
        )
        self.journal_info_lbl.pack(side=tk.RIGHT)

        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(expand=True, fill=tk.BOTH, padx=10, pady=(0, 10))

        left_frame = ttk.Frame(paned)
        right_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=2)
        paned.add(right_frame, weight=3)

        self.nb = ttk.Notebook(left_frame)
        self.nb.pack(expand=True, fill=tk.BOTH)

        self.tab_evo = ttk.Frame(self.nb, padding=6)
        self.tab_rng = ttk.Frame(self.nb, padding=6)
        self.tab_cls = ttk.Frame(self.nb, padding=6)
        self.nb.add(self.tab_evo, text=" 1. Data & Generation ")
        self.nb.add(self.tab_rng, text=" 2. Ranges & Labels ")
        self.nb.add(self.tab_cls, text=" 3. Classic (Ge-ATR/DFT) ")

        self._build_evo_tab()
        self._build_ranges_tab()
        self._build_classic_tab()
        self._build_preview_panel(right_frame)

    def _on_journal_selected(self, event=None):
        spec = JOURNAL_PRESETS[self.journal_name.get()]
        self.dpi_val.set(spec["dpi"])
        self.save_fmt.set(spec["save_fmt"])
        self.journal_info_lbl.config(text=spec["note"])
        self.log(f"[PRESET] {self.journal_name.get()} -> {spec['note']} | {spec['save_fmt']}")

    def _build_evo_tab(self):
        inner = self._make_scrollable_tab(self.tab_evo)

        f_card = ttk.Labelframe(inner, text=" CSV Folders (load H2O or D2O independently) ", style="Card.TLabelframe")
        f_card.pack(fill=tk.X, pady=4)
        f_card.columnconfigure(1, weight=1)

        ttk.Label(f_card, text="H2O folder:").grid(row=0, column=0, sticky="w")
        ttk.Entry(f_card, textvariable=self.h2o_dir, width=20).grid(row=0, column=1, padx=4, sticky="ew")
        ttk.Button(f_card, text="Browse...", command=lambda: self._pick_folder(self.h2o_dir)).grid(row=0, column=2, padx=2)
        ttk.Button(f_card, text="Load H2O", style="Primary.TButton",
                   command=lambda: self.action_load_single("H2O")).grid(row=0, column=3, padx=2)

        t_h = ttk.Frame(f_card)
        t_h.grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))
        ttk.Radiobutton(t_h, text="dt [s]:", variable=self.h2o_t_mode, value="dt_sec").pack(side=tk.LEFT)
        ttk.Radiobutton(t_h, text="Total time [min]:", variable=self.h2o_t_mode, value="total_min").pack(side=tk.LEFT, padx=(6, 4))
        ttk.Entry(t_h, textvariable=self.h2o_t_val, width=7).pack(side=tk.LEFT)

        ttk.Label(f_card, text="D2O folder:").grid(row=2, column=0, sticky="w")
        ttk.Entry(f_card, textvariable=self.d2o_dir, width=20).grid(row=2, column=1, padx=4, sticky="ew")
        ttk.Button(f_card, text="Browse...", command=lambda: self._pick_folder(self.d2o_dir)).grid(row=2, column=2, padx=2)
        ttk.Button(f_card, text="Load D2O", style="Primary.TButton",
                   command=lambda: self.action_load_single("D2O")).grid(row=2, column=3, padx=2)

        t_d = ttk.Frame(f_card)
        t_d.grid(row=3, column=0, columnspan=4, sticky="w", pady=(0, 6))
        ttk.Radiobutton(t_d, text="dt [s]:", variable=self.d2o_t_mode, value="dt_sec").pack(side=tk.LEFT)
        ttk.Radiobutton(t_d, text="Total time [min]:", variable=self.d2o_t_mode, value="total_min").pack(side=tk.LEFT, padx=(6, 4))
        ttk.Entry(t_d, textvariable=self.d2o_t_val, width=7).pack(side=tk.LEFT)

        ttk.Label(f_card, text="Output folder:").grid(row=4, column=0, sticky="w")
        ttk.Entry(f_card, textvariable=self.out_dir, width=20).grid(row=4, column=1, padx=4, sticky="ew")
        ttk.Button(f_card, text="Change...", command=lambda: self._pick_folder(self.out_dir)).grid(row=4, column=2, padx=2)

        p_card = ttk.Labelframe(inner, text=" Preprocessing (SpectraEvo Pro compatible) ", style="Card.TLabelframe")
        p_card.pack(fill=tk.X, pady=4)
        ttk.Checkbutton(p_card, text="ALS Baseline", variable=self.p_als).grid(row=0, column=0, sticky="w")
        ttk.Label(p_card, text="Lambda:").grid(row=0, column=1, sticky="e")
        ttk.Entry(p_card, textvariable=self.p_als_lam, width=9).grid(row=0, column=2, sticky="w", padx=4)
        ttk.Checkbutton(p_card, text="Rubberband", variable=self.p_rubber).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(p_card, text="SavGol Smooth", variable=self.p_smooth).grid(row=1, column=1, sticky="w")
        ttk.Entry(p_card, textvariable=self.p_sg_win, width=5).grid(row=1, column=2, sticky="w", padx=4)
        ttk.Checkbutton(p_card, text="SNV", variable=self.p_snv).grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(p_card, text="Min-Max", variable=self.p_minmax).grid(row=2, column=1, sticky="w")
        ttk.Checkbutton(p_card, text="Area Norm.", variable=self.p_area).grid(row=2, column=2, sticky="w")

        m_card = ttk.Labelframe(inner, text=" MCR-ALS & Axes ", style="Card.TLabelframe")
        m_card.pack(fill=tk.X, pady=4)
        ttk.Label(m_card, text="K (H2O):").grid(row=0, column=0, sticky="w")
        ttk.Entry(m_card, textvariable=self.mcr_h2o_k, width=4).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(m_card, text="K (D2O):").grid(row=0, column=2, sticky="e")
        ttk.Entry(m_card, textvariable=self.mcr_d2o_k, width=4).grid(row=0, column=3, sticky="w", padx=4)

        ttk.Label(m_card, text="Init:").grid(row=1, column=0, sticky="w")
        ttk.Combobox(m_card, textvariable=self.mcr_init, values=["SIMPLISMA", "PCA (abs)"],
                     state="readonly", width=11).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(m_card, text="Rel. MSE tol:").grid(row=1, column=2, sticky="e")
        ttk.Entry(m_card, textvariable=self.mcr_thresh, width=7).grid(row=1, column=3, sticky="w", padx=4)

        ttk.Checkbutton(m_card, text="Unimodality (PAVA, off for sharp transitions)",
                        variable=self.mcr_unimodal).grid(row=2, column=0, columnspan=4, sticky="w", pady=(2, 0))
        ttk.Checkbutton(m_card, text="Invert cm⁻¹ axis (IR)", variable=self.invert_wn).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(m_card, text="H2O Fig 1b: split into 2 panels", variable=self.split_b).grid(row=3, column=2, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(m_card, text="Show default peak labels on Fig. 1", variable=self.show_peaks).grid(row=4, column=0, columnspan=4, sticky="w")

        a_card = ttk.Labelframe(inner, text=" Figure Generation ", style="Card.TLabelframe")
        a_card.pack(fill=tk.X, pady=4)
        t_sel = ttk.Frame(a_card)
        t_sel.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(t_sel, text="System:").pack(side=tk.LEFT)
        ttk.Radiobutton(t_sel, text="Auto", variable=self.target_mode, value="auto").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(t_sel, text="H2O only", variable=self.target_mode, value="h2o").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(t_sel, text="D2O only", variable=self.target_mode, value="d2o").pack(side=tk.LEFT, padx=4)

        ttk.Checkbutton(a_card, text="When both loaded: also generate combined comparisons",
                        variable=self.make_combined).pack(anchor="w", pady=(0, 6))
        ttk.Button(a_card, text="Generate Drying Spectra (Fig. 1)",
                   command=lambda: self.action_run_evo("fig1")).pack(fill=tk.X, pady=2)
        ttk.Button(a_card, text="Generate MCR-ALS (Fig. 2)",
                   command=lambda: self.action_run_evo("fig2")).pack(fill=tk.X, pady=2)
        ttk.Button(a_card, text="Generate PCA Trajectories (Fig. 3)",
                   command=lambda: self.action_run_evo("fig3")).pack(fill=tk.X, pady=2)
        ttk.Button(a_card, text="Generate Full SI Suite (IND, WFA, EFA, 2nd, MCR)",
                   command=lambda: self.action_run_evo("si")).pack(fill=tk.X, pady=2)
        ttk.Button(a_card, text="★ GENERATE ALL for Selected System", style="Success.TButton",
                   command=lambda: self.action_run_evo("all")).pack(fill=tk.X, pady=(6, 2))

    def _build_ranges_tab(self):
        inner = self._make_scrollable_tab(self.tab_rng)

        b_card = ttk.Labelframe(inner, text=" Custom Band Annotations (Evolution / Ad-Hoc) ", style="Card.TLabelframe")
        b_card.pack(fill=tk.X, pady=4)
        self.evo_bands_txt = self._build_band_editor(
            b_card, self.evo_bands_include_wn,
            "# Remove '#' to activate an example or use the fields above:\n"
            "# 1639 ; $\\delta$(H–O–H)\n"
            "# 948 ; $\\nu$(N–O)\n"
        )
        ttk.Checkbutton(b_card, text="Also apply these annotations to Fig. 1 and MCR pure spectra",
                        variable=self.evo_bands_apply_main).pack(anchor="w")

        ah_card = ttk.Labelframe(inner, text=" Ad-Hoc Custom Window Analysis ", style="Card.TLabelframe")
        ah_card.pack(fill=tk.X, pady=4)
        ah_card.columnconfigure(3, weight=1)

        ttk.Label(ah_card, text="System:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(ah_card, textvariable=self.ah_sys, values=["H2O", "D2O"], state="readonly", width=7).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(ah_card, text="Type:").grid(row=0, column=2, sticky="e")
        ttk.Combobox(ah_card, textvariable=self.ah_kind,
                     values=["Spectra", "MCR-ALS", "PCA (Scores+Loadings)", "Scree + IND", "WFA + EFA", "2nd Deriv"],
                     state="readonly", width=18).grid(row=0, column=3, sticky="ew", padx=4)

        ttk.Label(ah_card, text="Range cm⁻¹:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(ah_card, textvariable=self.ah_min, width=8).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Entry(ah_card, textvariable=self.ah_max, width=8).grid(row=1, column=2, sticky="w", padx=4)

        ttk.Label(ah_card, text="MCR K / WFA:").grid(row=2, column=0, sticky="w")
        ttk.Entry(ah_card, textvariable=self.ah_k, width=5).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Entry(ah_card, textvariable=self.ah_wfa, width=5).grid(row=2, column=2, sticky="w", padx=4)

        ttk.Label(ah_card, text="Filename:").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(ah_card, textvariable=self.ah_fname, width=22).grid(row=3, column=1, columnspan=3, sticky="ew", padx=4)

        ttk.Button(ah_card, text="★ Generate Custom Window", style="Primary.TButton",
                   command=self.action_run_adhoc).grid(row=4, column=0, columnspan=4, sticky="ew", pady=(6, 2))

        r_card = ttk.Labelframe(inner, text=" Editable Ranges (cm⁻¹) for Main & SI Figures ", style="Card.TLabelframe")
        r_card.pack(fill=tk.X, pady=4)

        rows_spec = [
            ("H2O Fig. 1(a):", "h_f1a"),
            ("H2O Fig. 1(b) (full):", "h_f1b"),
            ("H2O Fig. 1(b1) [split]:", "h_f1b1"),
            ("H2O Fig. 1(b2) [split]:", "h_f1b2"),
            ("H2O MCR-ALS (Fig. 2):", "h_mcr"),
            ("H2O PCA / WFA / EFA:", "h_pca"),
            ("H2O SI 2nd Deriv #1:", "h_d2_1"),
            ("H2O SI 2nd Deriv #2:", "h_d2_2"),
            ("H2O SI MCR #1:", "h_si_mcr1"),
            ("H2O SI MCR #2:", "h_si_mcr2"),
            ("D2O Fig. 1(a/c):", "d_f1c"),
            ("D2O Fig. 1(b/d):", "d_f1d"),
            ("D2O MCR-ALS (Fig. 2):", "d_mcr"),
            ("D2O PCA / WFA / EFA:", "d_pca"),
            ("D2O SI 2nd Deriv #1:", "d_d2_1"),
            ("D2O SI 2nd Deriv #2:", "d_d2_2"),
            ("D2O SI MCR:", "d_si_mcr"),
        ]
        for idx, (lbl, key) in enumerate(rows_spec):
            v_min, v_max = self.rng_vars[key]
            ttk.Label(r_card, text=lbl).grid(row=idx, column=0, sticky="w", pady=1)
            ttk.Entry(r_card, textvariable=v_min, width=8).grid(row=idx, column=1, padx=4)
            ttk.Label(r_card, text="—").grid(row=idx, column=2)
            ttk.Entry(r_card, textvariable=v_max, width=8).grid(row=idx, column=3, padx=4)

        ttk.Button(r_card, text="Reset to Default Ranges",
                   command=self._reset_ranges).grid(row=len(rows_spec), column=0, columnspan=4, sticky="ew", pady=(6, 2))

    def _build_classic_tab(self):
        inner = self._make_scrollable_tab(self.tab_cls)

        c_card = ttk.Labelframe(inner, text=" 1. Static Spectra List (Ge-ATR / Transmission / Standards) ",
                                style="Card.TLabelframe")
        c_card.pack(fill=tk.X, pady=3)

        self.cls_listbox = tk.Listbox(
            c_card, height=4, font=("Helvetica", 10),
            bg="#ffffff", fg="#0f172a",
            selectbackground="#2563eb", selectforeground="#ffffff"
        )
        self.cls_listbox.pack(fill=tk.X, pady=3)

        btns = ttk.Frame(c_card)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="+ Add spectra...", command=self.cls_add_files).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Label", command=self.cls_rename).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="↑", width=3, command=lambda: self.cls_move(-1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(btns, text="↓", width=3, command=lambda: self.cls_move(1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(btns, text="Remove", command=self.cls_remove).pack(side=tk.RIGHT, padx=2)

        cb_card = ttk.Labelframe(inner, text=" 2. Band Annotations (enter: cm⁻¹ and vibration) ",
                                 style="Card.TLabelframe")
        cb_card.pack(fill=tk.X, pady=3)
        self.cls_bands_txt = self._build_band_editor(
            cb_card, self.cl_bands_include_wn,
            "# Examples (remove '#' or use the fields above):\n"
            "# 1480 ; $\\delta_{\\mathrm{as}}$(CH$_3$)\n"
            "# 948 ; $\\nu$(N–O)\n"
        )

        dft_card = ttk.Labelframe(inner, text=" 3. Optional DFT Peaks (2 columns: cm⁻¹, intensity) ",
                                  style="Card.TLabelframe")
        dft_card.pack(fill=tk.X, pady=3)
        dft_card.columnconfigure(0, weight=1)
        ttk.Entry(dft_card, textvariable=self.dft_path, width=22).grid(row=0, column=0, sticky="ew", padx=2)
        ttk.Button(dft_card, text="DFT file...", command=self.cls_pick_dft).grid(row=0, column=1, padx=2)
        ttk.Button(dft_card, text="Clear", command=lambda: self.dft_path.set("")).grid(row=0, column=2, padx=2)
        ttk.Label(dft_card, text="DFT frequency scale:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(dft_card, textvariable=self.dft_scale, width=8).grid(row=1, column=1, sticky="w")

        opt_card = ttk.Labelframe(inner, text=" 4. Plot Settings ", style="Card.TLabelframe")
        opt_card.pack(fill=tk.X, pady=3)
        opt_card.columnconfigure(1, weight=1)
        ttk.Label(opt_card, text="Title:").grid(row=0, column=0, sticky="w")
        ttk.Entry(opt_card, textvariable=self.cl_title, width=26).grid(row=0, column=1, columnspan=3, sticky="ew", pady=2)
        ttk.Label(opt_card, text="Filename:").grid(row=1, column=0, sticky="w")
        ttk.Entry(opt_card, textvariable=self.cl_fname, width=20).grid(row=1, column=1, sticky="w", pady=2)
        ttk.Label(opt_card, text="Range cm⁻¹:").grid(row=2, column=0, sticky="w")
        ttk.Entry(opt_card, textvariable=self.cl_wn_min, width=8).grid(row=2, column=1, sticky="w")
        ttk.Entry(opt_card, textvariable=self.cl_wn_max, width=8).grid(row=2, column=2, sticky="w")

        ttk.Radiobutton(opt_card, text="Stacked (offset)", variable=self.cl_mode, value="stacked").grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(opt_card, text="Overlay", variable=self.cl_mode, value="overlay").grid(row=3, column=2, columnspan=2, sticky="w")
        ttk.Checkbutton(opt_card, text="Normalize [0–1]", variable=self.cl_norm).grid(row=4, column=0, sticky="w")
        ttk.Label(opt_card, text="Y offset:").grid(row=4, column=1, sticky="e")
        ttk.Entry(opt_card, textvariable=self.cl_offset, width=6).grid(row=4, column=2, sticky="w")

        ttk.Button(inner, text="★ Generate Classic Plot + Preview", style="Success.TButton",
                   command=self.action_run_classic).pack(fill=tk.X, pady=6)

    def _build_preview_panel(self, parent):
        top = ttk.Frame(parent, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="Figure preview:", style="Bg.TLabel", font=("Helvetica", 10, "bold")).pack(side=tk.LEFT)
        self.preview_combo = ttk.Combobox(top, textvariable=self.preview_choice, state="readonly", width=36)
        self.preview_combo.pack(side=tk.LEFT, padx=8)
        self.preview_combo.bind("<<ComboboxSelected>>", lambda e: self._show_preview(self.preview_choice.get()))

        self.preview_box = ttk.Frame(parent)
        self.preview_box.pack(expand=True, fill=tk.BOTH, padx=6, pady=4)

        log_frame = ttk.Labelframe(parent, text=" Computation Log ", style="Card.TLabelframe")
        log_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=(2, 4))
        self.log_text = tk.Text(
            log_frame, height=6, font=("Menlo", 10),
            bg="#ffffff", fg="#0f172a", insertbackground="#0f172a",
            relief="flat"
        )
        self.log_text.pack(fill=tk.X)

    def log(self, msg: str):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)

    def _pick_folder(self, var: tk.StringVar):
        p = filedialog.askdirectory(parent=self.root)
        if p:
            var.set(p)

    def _reset_ranges(self):
        for k, (vmin, vmax) in DEFAULT_RANGES.items():
            self.rng_vars[k][0].set(vmin)
            self.rng_vars[k][1].set(vmax)
        self.log("[INFO] Default spectral ranges restored.")

    def _get_ranges_dict(self):
        return {k: (v[0].get(), v[1].get()) for k, v in self.rng_vars.items()}

    def _get_formats(self):
        return FORMAT_OPTIONS.get(self.save_fmt.get(), ("pdf", "png"))

    def _get_journal_spec(self):
        return JOURNAL_PRESETS[self.journal_name.get()]

    def _get_prep_cfg(self):
        return {
            "als": self.p_als.get(), "als_lam": self.p_als_lam.get(),
            "rubberband": self.p_rubber.get(), "smooth": self.p_smooth.get(),
            "sg_win": self.p_sg_win.get(), "snv": self.p_snv.get(),
            "minmax": self.p_minmax.get(), "area": self.p_area.get(),
        }

    def _show_preview(self, key: str):
        fig = self.figures_cache.get(key)
        if fig is None:
            return
        for w in self.preview_box.winfo_children():
            w.destroy()
        canvas = FigureCanvasTkAgg(fig, master=self.preview_box)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, self.preview_box)
        toolbar.update()
        canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

    def _register_and_save(self, name: str, fig: Figure):
        out = Path(self.out_dir.get())
        try:
            save_figure_headless(fig, out, name, self._get_formats(), self.dpi_val.get())
        except Exception as exc:
            messagebox.showwarning(
                "Save Warning",
                f"Saving '{name}' encountered an issue: {exc}\n(For TIFF export ensure Pillow is installed: pip install pillow)",
                parent=self.root
            )
        self.figures_cache[name] = fig
        self.preview_combo["values"] = list(self.figures_cache.keys())
        self.preview_choice.set(name)
        self._show_preview(name)

    def action_load_single(self, system: str):
        folder_str = self.h2o_dir.get() if system == "H2O" else self.d2o_dir.get()
        if not folder_str:
            messagebox.showwarning("No Folder", f"Select a folder for {system} first.", parent=self.root)
            return
        t_mode = self.h2o_t_mode.get() if system == "H2O" else self.d2o_t_mode.get()
        t_val = self.h2o_t_val.get() if system == "H2O" else self.d2o_t_val.get()
        self.status_lbl.config(text=f"Loading {system}...")

        def worker():
            try:
                data = load_spectra_folder(Path(folder_str), t_mode, t_val)
                self.root.after(0, lambda: self._on_single_loaded(system, data))
            except Exception as exc:
                err_msg = str(exc)
                self.root.after(0, lambda: messagebox.showerror(f"{system} Error", err_msg, parent=self.root))
                self.root.after(0, lambda: self.status_lbl.config(text="Load error."))

        threading.Thread(target=worker, daemon=True).start()

    def _on_single_loaded(self, system: str, data: dict):
        if system == "H2O":
            self.h2o = data
        else:
            self.d2o = data
        loaded = []
        if self.h2o:
            loaded.append(f"H2O ({self.h2o['n_files']})")
        if self.d2o:
            loaded.append(f"D2O ({self.d2o['n_files']})")
        self.status_lbl.config(text="Loaded: " + ", ".join(loaded))
        self.log(f"[OK] {system}: {data['n_files']} spectra ({data['wn'].min():.1f}–{data['wn'].max():.1f} cm⁻¹), t_max={data['time'][-1]:.1f} min")

    def action_run_evo(self, task: str):
        mode = self.target_mode.get()
        run_h2o = (mode in ("auto", "h2o")) and (self.h2o is not None)
        run_d2o = (mode in ("auto", "d2o")) and (self.d2o is not None)

        if mode == "h2o" and self.h2o is None:
            messagebox.showwarning("Missing H2O", "Load the H2O folder first.", parent=self.root)
            return
        if mode == "d2o" and self.d2o is None:
            messagebox.showwarning("Missing D2O", "Load the D2O folder first.", parent=self.root)
            return
        if not run_h2o and not run_d2o:
            messagebox.showwarning("No Data", "Load at least one system (H2O or D2O) first.", parent=self.root)
            return

        j_spec = self._get_journal_spec()
        w_mode = self.width_mode.get()
        fmts = self._get_formats()
        eps_safe = "eps" in fmts
        apply_pub_rcparams(j_spec, self.dpi_val.get())

        rng = self._get_ranges_dict()
        prep = self._get_prep_cfg()
        inv = self.invert_wn.get()
        split_b = self.split_b.get()
        show_p = self.show_peaks.get()
        k_h2o = self.mcr_h2o_k.get()
        k_d2o = self.mcr_d2o_k.get()
        init_m = self.mcr_init.get()
        uni = self.mcr_unimodal.get()
        thr = self.mcr_thresh.get()
        do_comb = self.make_combined.get() and run_h2o and run_d2o

        custom_bands = parse_band_annotations(self.evo_bands_txt.get("1.0", tk.END)) if self.evo_bands_apply_main.get() else None
        inc_wn = self.evo_bands_include_wn.get()

        self.status_lbl.config(text=f"Computing ({task})...")

        def worker():
            try:
                results, logs = {}, []
                mcr_h2o_res = mcr_d2o_res = pca_h2o_res = pca_d2o_res = None

                if run_h2o:
                    ha, hb = rng["h_mcr"]
                    wn_hm, X_hm = slice_range(self.h2o["wn"], self.h2o["X"], ha, hb)
                    D_hm = preprocess_matrix(X_hm, prep)
                    pa, pb = rng["h_pca"]
                    wn_hp, X_hp = slice_range(self.h2o["wn"], self.h2o["X"], pa, pb)
                    D_hp = preprocess_matrix(X_hp, prep)

                    if task in ("fig1", "all"):
                        results["fig_h2o_drying_spectra"] = build_fig_drying_h2o(
                            self.h2o, rng, j_spec, w_mode, inv, split_b, show_p, custom_bands, inc_wn, eps_safe
                        )
                    if task in ("fig2", "all"):
                        Ch, STh, lofh = run_mcr_als(D_hm, self.h2o["time"], k_h2o, uni, thr, init_method=init_m)
                        r2_u, r2_c = calculate_r2(D_hm, Ch, STh)
                        logs.append(f"MCR-ALS H2O ({ha:g}–{hb:g}): LOF={lofh:.2f}%, R²_unc={r2_u:.2f}%, R²_cen={r2_c:.2f}%")
                        mcr_h2o_res = {
                            "time": self.h2o["time"], "wn": wn_hm, "C": Ch, "ST": STh, "lof": lofh,
                            "title": rf"$\mathrm{{H_2O}}$ ({ha:g}–{hb:g} $\mathrm{{cm^{{-1}}}}$, $K={k_h2o}$)"
                        }
                        results["fig_h2o_mcr"] = build_fig_mcr_single(mcr_h2o_res, j_spec, w_mode, inv, custom_bands, inc_wn)
                    if task in ("fig3", "all"):
                        sch, _, evrh = compute_pca(D_hp)
                        pca_h2o_res = {
                            "scores": sch, "evr": evrh, "time": self.h2o["time"],
                            "title": rf"$\mathrm{{H_2O}}$ ({pa:g}–{pb:g} $\mathrm{{cm^{{-1}}}}$)"
                        }
                        results["fig_h2o_pca"] = build_fig_pca_single(pca_h2o_res, j_spec, w_mode)
                    if task in ("si", "all"):
                        results["si_ind_h2o"] = build_si_scree_ind(D_hm, rf"$\mathrm{{H_2O}}$ ({ha:g}–{hb:g})", j_spec, w_mode)
                        results["si_wfa_efa_h2o"] = build_si_wfa_efa(D_hp, self.h2o["time"], rf"$\mathrm{{H_2O}}$ ({pa:g}–{pb:g})", j_spec, w_mode)
                        _, ldh, evrh = compute_pca(D_hp)
                        results["si_loadings_h2o"] = build_si_loadings(wn_hp, ldh, evrh, rf"$\mathrm{{H_2O}}$ Loadings ({pa:g}–{pb:g})", j_spec, w_mode, inv)

                        for idx_d, key in enumerate(["h_d2_1", "h_d2_2"], 1):
                            da, db = rng[key]
                            wd, xd = slice_range(self.h2o["wn"], self.h2o["X"], da, db)
                            results[f"si_d2_h2o_{idx_d}"] = build_si_2nd_deriv(
                                wd, xd, self.h2o["time"], prep["sg_win"],
                                rf"$\mathrm{{H_2O}}$ 2nd Deriv ({da:g}–{db:g})", j_spec, w_mode, inv, use_eps_safe=eps_safe
                            )
                        for idx_m, key in enumerate(["h_si_mcr1", "h_si_mcr2"], 1):
                            ma, mb = rng[key]
                            ws, xs = slice_range(self.h2o["wn"], self.h2o["X"], ma, mb)
                            ds = preprocess_matrix(xs, prep)
                            Cs, STs, lofs = run_mcr_als(ds, self.h2o["time"], 3, uni, thr, init_method=init_m)
                            results[f"si_mcr_h2o_{idx_m}"] = build_fig_mcr_single(
                                {"time": self.h2o["time"], "wn": ws, "C": Cs, "ST": STs, "lof": lofs,
                                 "title": rf"$\mathrm{{H_2O}}$ ({ma:g}–{mb:g})"}, j_spec, w_mode, inv
                            )

                if run_d2o:
                    da, db = rng["d_mcr"]
                    wn_dm, X_dm = slice_range(self.d2o["wn"], self.d2o["X"], da, db)
                    D_dm = preprocess_matrix(X_dm, prep)
                    pa, pb = rng["d_pca"]
                    wn_dp, X_dp = slice_range(self.d2o["wn"], self.d2o["X"], pa, pb)
                    D_dp = preprocess_matrix(X_dp, prep)

                    if task in ("fig1", "all"):
                        results["fig_d2o_drying_spectra"] = build_fig_drying_d2o(
                            self.d2o, rng, j_spec, w_mode, inv, show_p, custom_bands, inc_wn, eps_safe
                        )
                    if task in ("fig2", "all"):
                        Cd, STd, lofd = run_mcr_als(D_dm, self.d2o["time"], k_d2o, uni, thr, init_method=init_m)
                        r2_u, r2_c = calculate_r2(D_dm, Cd, STd)
                        logs.append(f"MCR-ALS D2O ({da:g}–{db:g}): LOF={lofd:.2f}%, R²_unc={r2_u:.2f}%, R²_cen={r2_c:.2f}%")
                        mcr_d2o_res = {
                            "time": self.d2o["time"], "wn": wn_dm, "C": Cd, "ST": STd, "lof": lofd,
                            "title": rf"$\mathrm{{D_2O}}$ ({da:g}–{db:g} $\mathrm{{cm^{{-1}}}}$, $K={k_d2o}$)"
                        }
                        results["fig_d2o_mcr"] = build_fig_mcr_single(mcr_d2o_res, j_spec, w_mode, inv, custom_bands, inc_wn)
                    if task in ("fig3", "all"):
                        scd, _, evrd = compute_pca(D_dp)
                        pca_d2o_res = {
                            "scores": scd, "evr": evrd, "time": self.d2o["time"],
                            "title": rf"$\mathrm{{D_2O}}$ ({pa:g}–{pb:g} $\mathrm{{cm^{{-1}}}}$)"
                        }
                        results["fig_d2o_pca"] = build_fig_pca_single(pca_d2o_res, j_spec, w_mode)
                    if task in ("si", "all"):
                        results["si_ind_d2o"] = build_si_scree_ind(D_dm, rf"$\mathrm{{D_2O}}$ ({da:g}–{db:g})", j_spec, w_mode)
                        results["si_wfa_efa_d2o"] = build_si_wfa_efa(D_dp, self.d2o["time"], rf"$\mathrm{{D_2O}}$ ({pa:g}–{pb:g})", j_spec, w_mode)
                        _, ldd, evrd = compute_pca(D_dp)
                        results["si_loadings_d2o"] = build_si_loadings(wn_dp, ldd, evrd, rf"$\mathrm{{D_2O}}$ Loadings ({pa:g}–{pb:g})", j_spec, w_mode, inv)

                        for idx_d, key in enumerate(["d_d2_1", "d_d2_2"], 1):
                            xa, xb = rng[key]
                            wd, xd = slice_range(self.d2o["wn"], self.d2o["X"], xa, xb)
                            results[f"si_d2_d2o_{idx_d}"] = build_si_2nd_deriv(
                                wd, xd, self.d2o["time"], prep["sg_win"],
                                rf"$\mathrm{{D_2O}}$ 2nd Deriv ({xa:g}–{xb:g})", j_spec, w_mode, inv, use_eps_safe=eps_safe
                            )
                        ma, mb = rng["d_si_mcr"]
                        ws, xs = slice_range(self.d2o["wn"], self.d2o["X"], ma, mb)
                        ds = preprocess_matrix(xs, prep)
                        Cs, STs, lofs = run_mcr_als(ds, self.d2o["time"], 3, uni, thr, init_method=init_m)
                        results["si_mcr_d2o_extra"] = build_fig_mcr_single(
                            {"time": self.d2o["time"], "wn": ws, "C": Cs, "ST": STs, "lof": lofs,
                             "title": rf"$\mathrm{{D_2O}}$ ({ma:g}–{mb:g})"}, j_spec, w_mode, inv
                        )

                if do_comb:
                    if task in ("fig1", "all"):
                        results["fig_drying_spectra_combined"] = build_fig_1_combined(
                            self.h2o, self.d2o, rng, j_spec, w_mode, inv, split_b, show_p, custom_bands, inc_wn, eps_safe
                        )
                    if task in ("fig2", "all") and mcr_h2o_res and mcr_d2o_res:
                        results["fig_mcr_comparison_combined"] = build_fig_2_combined(
                            mcr_h2o_res, mcr_d2o_res, j_spec, w_mode, inv, custom_bands, inc_wn
                        )
                    if task in ("fig3", "all") and pca_h2o_res and pca_d2o_res:
                        results["fig_pca_comparison_combined"] = build_fig_3_combined(
                            pca_h2o_res, pca_d2o_res, j_spec, w_mode
                        )

                self.root.after(0, lambda: self._on_figs_ready(results, logs))
            except Exception as exc:
                err_msg = str(exc)
                self.root.after(0, lambda: messagebox.showerror("Computation Error", err_msg, parent=self.root))
                self.root.after(0, lambda: self.status_lbl.config(text="Generation error."))

        threading.Thread(target=worker, daemon=True).start()

    def action_run_adhoc(self):
        sys_name = self.ah_sys.get()
        dat = self.h2o if sys_name == "H2O" else self.d2o
        if dat is None:
            messagebox.showwarning("No Data", f"Load the {sys_name} system first.", parent=self.root)
            return

        j_spec = self._get_journal_spec()
        w_mode = self.width_mode.get()
        eps_safe = "eps" in self._get_formats()
        apply_pub_rcparams(j_spec, self.dpi_val.get())

        wn_a, wn_b = self.ah_min.get(), self.ah_max.get()
        kind = self.ah_kind.get()
        k_val = self.ah_k.get()
        wfa_w = self.ah_wfa.get()
        fname = self.ah_fname.get().strip() or "custom_analysis"
        prep = self._get_prep_cfg()
        inv = self.invert_wn.get()
        init_m = self.mcr_init.get()
        uni, thr = self.mcr_unimodal.get(), self.mcr_thresh.get()

        custom_bands = parse_band_annotations(self.evo_bands_txt.get("1.0", tk.END))
        inc_wn = self.evo_bands_include_wn.get()

        self.status_lbl.config(text=f"Custom analysis ({sys_name}: {wn_a:g}–{wn_b:g})...")

        def worker():
            try:
                ws, xs = slice_range(dat["wn"], dat["X"], wn_a, wn_b)
                D = preprocess_matrix(xs, prep)
                sys_tex = r"\mathrm{H_2O}" if sys_name == "H2O" else r"\mathrm{D_2O}"
                title_base = rf"${sys_tex}$ ({min(wn_a, wn_b):g}–{max(wn_a, wn_b):g} $\mathrm{{cm^{{-1}}}}$)"
                logs = []

                if kind == "Spectra":
                    w = resolve_width(j_spec, w_mode, default_cols=1)
                    fig = Figure(figsize=(w, w * 0.72), constrained_layout=True)
                    ax = fig.add_subplot(111)
                    cmap = mpl.colormaps["coolwarm"]
                    norm = Normalize(vmin=dat["time"].min(), vmax=dat["time"].max())
                    _plot_spec_panel(ax, dat["wn"], dat["X"], dat["time"], cmap, norm, None,
                                     title_base, wn_a, wn_b, j_spec, inv, peaks=None, show_peaks=False,
                                     custom_bands=custom_bands, include_wn=inc_wn, use_eps_safe=eps_safe)
                    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
                    cb.set_label("Drying time (min)")
                elif kind == "MCR-ALS":
                    C, ST, lof = run_mcr_als(D, dat["time"], k_val, uni, thr, init_method=init_m)
                    r2_u, r2_c = calculate_r2(D, C, ST)
                    logs.append(f"[Ad-Hoc] MCR-ALS ({sys_name}, {wn_a:g}–{wn_b:g}, K={k_val}): LOF={lof:.2f}%, R²_unc={r2_u:.2f}%, R²_cen={r2_c:.2f}%")
                    fig = build_fig_mcr_single({"time": dat["time"], "wn": ws, "C": C, "ST": ST, "lof": lof,
                                                "title": rf"{title_base}, $K={k_val}$"}, j_spec, w_mode, inv,
                                               custom_bands=custom_bands, include_wn=inc_wn)
                elif kind == "PCA (Scores+Loadings)":
                    sc, ld, evr = compute_pca(D)
                    fig = build_fig_pca_scores_loadings(ws, sc, ld, evr, dat["time"], title_base, j_spec, w_mode, inv,
                                                        custom_bands=custom_bands, include_wn=inc_wn)
                elif kind == "Scree + IND":
                    fig = build_si_scree_ind(D, title_base, j_spec, w_mode)
                elif kind == "WFA + EFA":
                    fig = build_si_wfa_efa(D, dat["time"], title_base, j_spec, w_mode, win=wfa_w)
                else:
                    fig = build_si_2nd_deriv(ws, xs, dat["time"], prep["sg_win"], f"{title_base} – 2nd Deriv",
                                             j_spec, w_mode, inv, custom_bands=custom_bands, include_wn=inc_wn, use_eps_safe=eps_safe)

                self.root.after(0, lambda: self._on_figs_ready({fname: fig}, logs))
            except Exception as exc:
                err_msg = str(exc)
                self.root.after(0, lambda: messagebox.showerror("Custom Analysis Error", err_msg, parent=self.root))
                self.root.after(0, lambda: self.status_lbl.config(text="Custom analysis error."))

        threading.Thread(target=worker, daemon=True).start()

    def _on_figs_ready(self, results: dict, logs: list):
        for m in logs:
            self.log(m)
        for name, fig in results.items():
            self._register_and_save(name, fig)
        if results:
            self.log(f"[SAVED] {len(results)} figure(s) ({self.journal_name.get()}) in: {self.out_dir.get()}")
        self.status_lbl.config(text="Done! Saved and refreshed preview.")

    def cls_add_files(self):
        paths = filedialog.askopenfilenames(
            parent=self.root,
            filetypes=[("Spectral CSV/TXT/DPT", "*.csv *.txt *.dpt"), ("All files", "*.*")]
        )
        for p in paths:
            lbl = Path(p).stem
            self.classic_items.append({"path": p, "label": lbl})
            self.cls_listbox.insert(tk.END, f"{lbl}  ({Path(p).name})")

    def cls_rename(self):
        sel = self.cls_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        new_lbl = simpledialog.askstring("Label", "New legend/curve label:",
                                         initialvalue=self.classic_items[idx]["label"],
                                         parent=self.root)
        if new_lbl:
            self.classic_items[idx]["label"] = new_lbl
            self.cls_listbox.delete(idx)
            self.cls_listbox.insert(idx, f"{new_lbl}  ({Path(self.classic_items[idx]['path']).name})")

    def cls_move(self, delta):
        sel = self.cls_listbox.curselection()
        if not sel:
            return
        i = sel[0]
        j = i + delta
        if 0 <= j < len(self.classic_items):
            self.classic_items[i], self.classic_items[j] = self.classic_items[j], self.classic_items[i]
            txt = self.cls_listbox.get(i)
            self.cls_listbox.delete(i)
            self.cls_listbox.insert(j, txt)
            self.cls_listbox.selection_set(j)

    def cls_remove(self):
        sel = self.cls_listbox.curselection()
        if sel:
            idx = sel[0]
            self.classic_items.pop(idx)
            self.cls_listbox.delete(idx)

    def cls_pick_dft(self):
        p = filedialog.askopenfilename(parent=self.root, filetypes=[("CSV/TXT", "*.csv *.txt"), ("All", "*.*")])
        if p:
            self.dft_path.set(p)

    def action_run_classic(self):
        if not self.classic_items:
            messagebox.showwarning("No Spectra", "Add at least one spectrum to the list.", parent=self.root)
            return
        try:
            j_spec = self._get_journal_spec()
            w_mode = self.width_mode.get()
            apply_pub_rcparams(j_spec, self.dpi_val.get())
            dft_info = {"path": self.dft_path.get(), "scale": self.dft_scale.get()} if self.dft_path.get() else None
            cl_bands = parse_band_annotations(self.cls_bands_txt.get("1.0", tk.END))
            fig = build_classic_fig(
                self.classic_items,
                title=self.cl_title.get(),
                wn_min=self.cl_wn_min.get(),
                wn_max=self.cl_wn_max.get(),
                j_spec=j_spec,
                width_mode=w_mode,
                mode=self.cl_mode.get(),
                normalize=self.cl_norm.get(),
                offset_step=self.cl_offset.get(),
                invert_wn=self.invert_wn.get(),
                dft_info=dft_info,
                custom_bands=cl_bands,
                include_wn=self.cl_bands_include_wn.get(),
            )
            fname = self.cl_fname.get().strip() or "fig_classic"
            self._register_and_save(fname, fig)
            self.log(f"[CLASSIC] Saved {fname} ({self.journal_name.get()}) in {self.out_dir.get()}")
            self.status_lbl.config(text=f"Generated {fname}.")
        except Exception as exc:
            messagebox.showerror("Classic Plot Error", str(exc), parent=self.root)


if __name__ == "__main__":
    root = tk.Tk()
    app = SpectraPubStudio(root)
    root.mainloop()
