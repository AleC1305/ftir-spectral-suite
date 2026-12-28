import os
import re
import glob
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import SpanSelector
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.signal import savgol_filter
from scipy.optimize import nnls, linear_sum_assignment
from scipy.spatial import ConvexHull

from src.utils import baseline_als

# Optional Bruker OPUS file support (.0, .1, etc.)
try:
    from brukeropus import read_opus
    BRUKER_SUPPORT = True
except ImportError:
    BRUKER_SUPPORT = False


class _ToolTip:
    """Simple hover tooltip for Tkinter/ttk widgets."""
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def _show(self, _event=None):
        if self.tip_window or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            tw, text=self.text, justify=tk.LEFT,
            background="#ffffe0", foreground="#1f2937",
            relief=tk.SOLID, borderwidth=1, padx=6, pady=4,
            font=("Segoe UI", 8)
        )
        label.pack()

    def _hide(self, _event=None):
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None


class SpectraEvoPro:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("SpectraEvo Pro | Advanced FTIR Evolutionary Analyzer")
        self.root.geometry("1250x780")
        self.root.configure(bg="#ecf0f1")
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        # --- Data storage ---
        self.x_full, self.y_full = None, None
        self.x_c, self.y_c_raw, self.y_data = None, None, None
        self.pca_scores = None

        # --- GUI control variables ---
        self.range_min = tk.StringVar(value="")
        self.range_max = tk.StringVar(value="")
        self.display_step = tk.StringVar(value="1")
        self.n_comp = tk.IntVar(value=3)
        self.wfa_window = tk.IntVar(value=10)

        # --- Preprocessing variables ---
        self.prep_snv = tk.BooleanVar(value=False)
        self.prep_smooth = tk.BooleanVar(value=False)
        self.prep_base_als = tk.BooleanVar(value=False)
        self.prep_area_norm = tk.BooleanVar(value=False)
        self.prep_deriv = tk.StringVar(value="None")
        self.prep_base_rubberband = tk.BooleanVar(value=False)
        self.prep_minmax = tk.BooleanVar(value=False)
        self.sg_win = tk.IntVar(value=11)
        self.als_lam = tk.DoubleVar(value=1e6)

        # --- MCR-ALS and K-Means options ---
        self.mcr_init_method = tk.StringVar(value="SIMPLISMA")
        self.mcr_unimodality = tk.BooleanVar(value=False)  # Default OFF
        self.mcr_conv_thresh = tk.DoubleVar(value=1e-6)    # Relative MSE tolerance
        self.mcr_max_iter = tk.IntVar(value=500)
        self.mcr_bootstrap_n = tk.IntVar(value=50)
        self.kmeans_k = tk.IntVar(value=3)

        self._setup_styles()
        self._setup_ui()

        self.span_selector = None
        self.mcr_C = None
        self.mcr_S = None

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def _safe_draw(self, canvas):
        self.root.after(0, canvas.draw)

    def _setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure("TFrame", background="#ecf0f1")
        style.configure("Header.TLabelframe", background="#ecf0f1", font=('Segoe UI', 10, 'bold'))
        style.configure("Header.TLabelframe.Label", background="#ecf0f1", foreground="#2c3e50")
        style.configure("TButton", font=('Segoe UI', 9), padding=6)
        style.configure("Action.TButton", background="#3498db", foreground="white")
        style.map("Action.TButton", background=[('active', '#2980b9')])
        style.configure("Reset.TButton", background="#e74c3c", foreground="white")
        style.map("Reset.TButton", background=[('active', '#c0392b')])
        style.configure("TNotebook", background="#bdc3c7", padding=2)
        style.configure("TNotebook.Tab", padding=[15, 5], font=('Segoe UI', 9, 'bold'))

    def _setup_ui(self):
        top_bar = ttk.Frame(self.root, padding=10)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        if self.on_close_callback is not None:
            ttk.Button(top_bar, text="⬅ Main Menu", command=self.close_window).pack(side=tk.LEFT, padx=(0, 10))

        file_pnl = ttk.Labelframe(top_bar, text=" 📂 INPUT DATA ", style="Header.TLabelframe", padding=10)
        file_pnl.pack(side=tk.LEFT, padx=5)
        ttk.Button(file_pnl, text="CSV/TXT Folder", command=self.load_csv_folder, style="Action.TButton").pack(
            side=tk.LEFT, padx=3
        )
        if BRUKER_SUPPORT:
            ttk.Button(file_pnl, text="OPUS Files", command=self.load_opus_files, style="Action.TButton").pack(
                side=tk.LEFT, padx=3
            )

        range_pnl = ttk.Labelframe(top_bar, text=" ✂️ CROPPING ", style="Header.TLabelframe", padding=10)
        range_pnl.pack(side=tk.LEFT, padx=10)
        ttk.Entry(range_pnl, textvariable=self.range_min, width=7).pack(side=tk.LEFT, padx=2)
        ttk.Label(range_pnl, text="—").pack(side=tk.LEFT)
        ttk.Entry(range_pnl, textvariable=self.range_max, width=7).pack(side=tk.LEFT, padx=2)
        ttk.Button(range_pnl, text="Crop", command=self.apply_range).pack(side=tk.LEFT, padx=5)

        ttk.Button(top_bar, text="🔄 RESET ALL", command=self.reset_full_pipeline, style="Reset.TButton").pack(
            side=tk.RIGHT, padx=20
        )

        self.nb = ttk.Notebook(self.root)
        self.nb.pack(expand=True, fill=tk.BOTH, padx=15, pady=10)

        self.tab_pre = ttk.Frame(self.nb)
        self.nb.add(self.tab_pre, text='  PREPROCESSING  ')
        self.tab_rank = ttk.Frame(self.nb)
        self.nb.add(self.tab_rank, text='  RANK & WFA  ')
        self.tab_evol = ttk.Frame(self.nb)
        self.nb.add(self.tab_evol, text='  MCR-ALS & PCA  ')
        self.tab_efa = ttk.Frame(self.nb)
        self.nb.add(self.tab_efa, text='  EFA ANALYSIS  ')
        self.tab_2d = ttk.Frame(self.nb)
        self.nb.add(self.tab_2d, text='  2D CORRELATION  ')

        self._build_prep_tab()
        self._build_rank_tab()
        self._build_evol_tab()
        self._build_efa_tab()
        self._build_2d_tab()

    def _build_prep_tab(self):
        ctrl = ttk.Frame(self.tab_pre, padding=20)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(ctrl, text="PREPROCESSING", font=('Segoe UI', 11, 'bold'), foreground="#2c3e50").pack(
            anchor="w", pady=10
        )
        ttk.Checkbutton(ctrl, text="ALS Baseline", variable=self.prep_base_als, command=self.process_all).pack(
            anchor="w", pady=2
        )
        ttk.Checkbutton(
            ctrl, text="Rubberband Baseline", variable=self.prep_base_rubberband, command=self.process_all
        ).pack(anchor="w", pady=2)
        ttk.Label(ctrl, text="Lambda (ALS smoothness):").pack(anchor="w")
        ttk.Entry(ctrl, textvariable=self.als_lam, width=15).pack(anchor="w", pady=2)

        ttk.Separator(ctrl, orient='horizontal').pack(fill='x', pady=10)
        ttk.Checkbutton(ctrl, text="SavGol Smoothing", variable=self.prep_smooth, command=self.process_all).pack(
            anchor="w", pady=2
        )
        ttk.Label(ctrl, text="Window (points):").pack(anchor="w")
        ttk.Entry(ctrl, textvariable=self.sg_win, width=15).pack(anchor="w", pady=2)

        ttk.Separator(ctrl, orient='horizontal').pack(fill='x', pady=10)
        ttk.Checkbutton(ctrl, text="SNV (Scaling)", variable=self.prep_snv, command=self.process_all).pack(
            anchor="w", pady=2
        )
        ttk.Checkbutton(ctrl, text="Min-Max Scaling", variable=self.prep_minmax, command=self.process_all).pack(
            anchor="w", pady=2
        )
        ttk.Checkbutton(ctrl, text="Area Normalization", variable=self.prep_area_norm, command=self.process_all).pack(
            anchor="w", pady=2
        )

        ttk.Label(ctrl, text="\nDerivative:").pack(anchor="w")
        for mode in ["None", "1st Deriv", "2nd Deriv"]:
            ttk.Radiobutton(ctrl, text=mode, variable=self.prep_deriv, value=mode, command=self.process_all).pack(
                anchor="w"
            )

        ttk.Separator(ctrl, orient='horizontal').pack(fill='x', pady=15)
        ttk.Label(ctrl, text="VISUALIZATION", font=('Segoe UI', 9, 'bold')).pack(anchor="w")
        ttk.Label(ctrl, text="Display step (every n-th):").pack(anchor="w")
        ttk.Entry(ctrl, textvariable=self.display_step, width=10).pack(anchor="w", pady=2)
        ttk.Button(ctrl, text="Refresh View", command=self.process_all).pack(fill='x', pady=10)

        self.fig_p = Figure(figsize=(7, 5), dpi=100)
        self.ax_p = self.fig_p.add_subplot(111)
        self.can_p = FigureCanvasTkAgg(self.fig_p, master=self.tab_pre)
        self.can_p.get_tk_widget().pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)
        self.span_selector = SpanSelector(
            self.ax_p, self._on_span_select, 'horizontal', useblit=True,
            props=dict(alpha=0.3, facecolor='tab:blue'), interactive=True, drag_from_anywhere=True
        )

    def _build_rank_tab(self):
        ctrl = ttk.Frame(self.tab_rank, padding=20)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Button(
            ctrl, text="PCA Analysis (Scree & IND)", style="Action.TButton",
            command=lambda: self.run_with_progress(self.run_ranking_dual, "PCA Rank Analysis")
        ).pack(fill=tk.X, pady=5)
        ttk.Separator(ctrl, orient='horizontal').pack(fill='x', pady=15)
        ttk.Label(ctrl, text="WFA Window:").pack()
        ttk.Entry(ctrl, textvariable=self.wfa_window, width=10).pack(pady=5)
        ttk.Button(
            ctrl, text="Run WFA",
            command=lambda: self.run_with_progress(self.run_wfa, "WFA Analysis")
        ).pack(fill=tk.X)

        self.fig_r = Figure(figsize=(7, 5))
        self.can_r = FigureCanvasTkAgg(self.fig_r, master=self.tab_rank)
        self.can_r.get_tk_widget().pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

    def _build_evol_tab(self):
        ctrl = ttk.Frame(self.tab_evol, padding=15)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        pca_frame = ttk.Labelframe(ctrl, text="PCA & Clustering", padding=8)
        pca_frame.pack(fill=tk.X, pady=4)
        ttk.Button(
            pca_frame, text="PCA (Scores/Loadings)",
            command=lambda: self.run_with_progress(self.run_pca, "Computing PCA")
        ).pack(fill=tk.X, pady=3)
        ttk.Label(pca_frame, text="Number of clusters (K-Means):").pack(pady=(4, 0))
        ttk.Entry(pca_frame, textvariable=self.kmeans_k, width=10).pack()
        ttk.Button(pca_frame, text="Run K-Means on PCA", command=self.run_kmeans_on_pca).pack(fill=tk.X, pady=3)

        mcr_frame = ttk.Labelframe(ctrl, text="MCR-ALS (NNLS)", padding=8)
        mcr_frame.pack(fill=tk.X, pady=4)
        ttk.Label(mcr_frame, text="Number of components (K):").pack()
        ttk.Entry(mcr_frame, textvariable=self.n_comp, width=10).pack(pady=2)

        ttk.Label(mcr_frame, text="Initialization:").pack(pady=(4, 0))
        ttk.Combobox(
            mcr_frame, textvariable=self.mcr_init_method,
            values=["SIMPLISMA", "PCA (abs)"], state="readonly", width=14
        ).pack(pady=2)

        chk_uni = ttk.Checkbutton(
            mcr_frame, text="Unimodality constraint (PAVA)", variable=self.mcr_unimodality
        )
        chk_uni.pack(anchor="w", pady=(4, 0))
        _ToolTip(
            chk_uni,
            "Enforces single-peak concentration profiles via PAVA.\n"
            "Disabled by default: may worsen fit (LOF/R²) during\n"
            "abrupt phase transitions or step-like kinetic changes."
        )
        ttk.Label(
            mcr_frame, text="Note: off by default (sharp phase transitions)",
            font=('Segoe UI', 7), foreground="#5d6d7e"
        ).pack(anchor="w")

        ttk.Label(mcr_frame, text="Rel. MSE tol / Max iter:").pack(pady=(4, 0))
        tol_row = ttk.Frame(mcr_frame)
        tol_row.pack(pady=2)
        ttk.Entry(tol_row, textvariable=self.mcr_conv_thresh, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Entry(tol_row, textvariable=self.mcr_max_iter, width=6).pack(side=tk.LEFT, padx=2)

        ttk.Button(
            mcr_frame, text="Run MCR-ALS", style="Action.TButton",
            command=lambda: self.run_with_progress(self.run_mcr, "Computing MCR-ALS")
        ).pack(fill=tk.X, pady=6)

        val_frame = ttk.Labelframe(ctrl, text="MCR Validation", padding=8)
        val_frame.pack(fill=tk.X, pady=4)
        ttk.Label(val_frame, text="Bootstrap replicates:").pack()
        ttk.Entry(val_frame, textvariable=self.mcr_bootstrap_n, width=10).pack()
        ttk.Button(
            val_frame, text="MCR with Bootstrap Validation",
            command=lambda: self.run_with_progress(self.run_mcr_bootstrap, "Bootstrap Validation...")
        ).pack(fill=tk.X, pady=4)

        ttk.Separator(ctrl, orient='horizontal').pack(fill='x', pady=6)
        ttk.Button(ctrl, text="Export Last MCR Data", command=self.export_mcr_data).pack(fill=tk.X, pady=4)

        self.fig_e = Figure(figsize=(7, 5))
        self.can_e = FigureCanvasTkAgg(self.fig_e, master=self.tab_evol)
        self.can_e.get_tk_widget().pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

    def _build_efa_tab(self):
        top = ttk.Frame(self.tab_efa, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(
            top, text="RUN EFA", style="Action.TButton",
            command=lambda: self.run_with_progress(self.run_efa, "Computing EFA")
        ).pack(pady=5)
        self.fig_efa = Figure(figsize=(10, 6), facecolor='white')
        self.ax_efa = self.fig_efa.add_subplot(111)
        self.can_efa = FigureCanvasTkAgg(self.fig_efa, master=self.tab_efa)
        self.can_efa.get_tk_widget().pack(expand=True, fill=tk.BOTH, padx=20, pady=10)

    def _build_2d_tab(self):
        ctrl = ttk.Frame(self.tab_2d, padding=20)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Button(
            ctrl, text="Generate Heatmap",
            command=lambda: self.run_with_progress(self.run_heatmap, "Generating Heatmap")
        ).pack(fill=tk.X, pady=5)
        ttk.Button(
            ctrl, text="2D-COS Correlation (Synch.)",
            command=lambda: self.run_with_progress(self.run_2dcos, "Computing 2D-COS (Synch.)")
        ).pack(fill=tk.X, pady=5)
        ttk.Button(
            ctrl, text="2D-COS Correlation (Asynch.)",
            command=lambda: self.run_with_progress(self.run_2dcos_async, "Computing 2D-COS (Asynch.)")
        ).pack(fill=tk.X, pady=5)

        self.fig_2d = Figure(figsize=(7, 5))
        self.can_2d = FigureCanvasTkAgg(self.fig_2d, master=self.tab_2d)
        self.can_2d.get_tk_widget().pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

    def run_with_progress(self, target_function, title="Processing..."):
        if self.y_data is None and not title.startswith("Loading"):
            messagebox.showwarning("No Data", "Please load and process data first.")
            return

        progress_win = tk.Toplevel(self.root)
        progress_win.title(title)
        progress_win.geometry("300x100")
        progress_win.grab_set()
        ttk.Label(progress_win, text="Please wait, computing...").pack(pady=10)
        progress_bar = ttk.Progressbar(progress_win, orient='horizontal', mode='indeterminate', length=280)
        progress_bar.pack(pady=10)
        progress_bar.start(10)

        def finish_ui():
            try:
                progress_bar.stop()
                progress_win.destroy()
            except Exception:
                pass

        def calculation_wrapper():
            try:
                target_function()
            except Exception as e:
                err_msg = str(e)
                self.root.after(0, lambda: messagebox.showerror("Analysis Error", err_msg))
            finally:
                self.root.after(0, finish_ui)

        thread = threading.Thread(target=calculation_wrapper, daemon=True)
        thread.start()

    def _pava(self, y):
        n = len(y)
        if n == 0:
            return y
        y_new = y.copy()
        pool = [y_new[0]]
        weights = [1]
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

    def _unimodality_constraint(self, c_vector):
        max_pos = np.argmax(c_vector)
        left = self._pava(c_vector[:max_pos + 1])
        right_rev = self._pava(c_vector[max_pos:][::-1])
        return np.concatenate((left[:-1], right_rev[::-1]))

    def _calculate_lof(self, D, C, S):
        denom = float(np.sum(D ** 2))
        if denom < 1e-15:
            return 0.0
        return 100.0 * np.sqrt(float(np.sum((D - C @ S) ** 2)) / denom)

    def _calculate_r2(self, D, C, S):
        ss_res = float(np.sum((D - C @ S) ** 2))
        ss_tot_unc = max(float(np.sum(D ** 2)), 1e-15)
        r2_unc = 100.0 * (1.0 - ss_res / ss_tot_unc)
        D_cen = D - np.mean(D, axis=0)
        ss_tot_cen = max(float(np.sum(D_cen ** 2)), 1e-15)
        r2_cen = 100.0 * (1.0 - ss_res / ss_tot_cen)
        return r2_unc, r2_cen

    def _simplisma_init(self, D, n_comp, noise_frac=0.05):
        """
        Deterministic SIMPLISMA initialization: selects n_comp purest spectra (rows)
        from matrix D using noise offset alpha = 0.05 * max(mean_spec).
        """
        n_spec, n_pts = D.shape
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

        selected = []
        basis = []
        remaining = np.ones(n_spec, dtype=bool)

        for step in range(n_comp):
            if step == 0:
                weights = np.ones(n_spec)
            else:
                Q = np.array(basis)
                proj = Q @ V.T
                v_norm2 = np.sum(V ** 2, axis=1)
                weights = np.maximum(0.0, v_norm2 - np.sum(proj ** 2, axis=0))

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

    def _mcr_als_engine(self, D, n_comp, use_unimodality=False, tol=1e-6, max_iter=500, init_method="SIMPLISMA"):
        n_spec, n_pts = D.shape
        if n_comp < 1 or n_comp > min(n_spec, n_pts):
            raise ValueError(f"Number of components K={n_comp} must be between 1 and {min(n_spec, n_pts)}.")

        if init_method == "SIMPLISMA":
            C, S = self._simplisma_init(D, n_comp, noise_frac=0.05)
        else:
            pca = PCA(n_components=n_comp)
            C = np.abs(pca.fit_transform(D))
            S = np.zeros((n_comp, n_pts))

        d_sq_sum = max(float(np.sum(D ** 2)), 1e-15)
        best_lof = np.inf
        best_C, best_S = C.copy(), S.copy()
        mse_old = None

        for _ in range(max_iter):
            for j in range(n_pts):
                S[:, j], _ = nnls(C, D[:, j])

            # L2-normalize S rows and rescale C columns
            s_norms = np.linalg.norm(S, axis=1, keepdims=True)
            s_norms[s_norms < 1e-12] = 1.0
            S = S / s_norms
            C = C * s_norms.T

            for k in range(n_spec):
                C[k, :], _ = nnls(S.T, D[k, :])

            if use_unimodality:
                for j in range(n_comp):
                    C[:, j] = self._unimodality_constraint(C[:, j])

            resid = D - C @ S
            ss_res = float(np.sum(resid ** 2))
            mse_new = ss_res / resid.size
            lof_new = 100.0 * np.sqrt(ss_res / d_sq_sum)

            if lof_new < best_lof:
                best_lof = lof_new
                best_C = C.copy()
                best_S = S.copy()

            if mse_old is not None:
                if abs(mse_old - mse_new) / max(mse_old, 1e-15) < tol:
                    break
            mse_old = mse_new

        # Final L2 normalization of S and sorting ascending by temporal Center of Mass (COM)
        s_norms = np.linalg.norm(best_S, axis=1, keepdims=True)
        s_norms[s_norms < 1e-12] = 1.0
        best_S = best_S / s_norms
        best_C = best_C * s_norms.T

        idx_axis = np.arange(n_spec, dtype=float)
        col_sums = np.maximum(best_C.sum(axis=0), 1e-12)
        com = (idx_axis @ best_C) / col_sums
        order = np.argsort(com)
        best_C = best_C[:, order]
        best_S = best_S[order, :]

        return best_C, best_S, best_lof

    def run_mcr(self):
        n = self.n_comp.get()
        use_unimodality = self.mcr_unimodality.get()
        tol = self.mcr_conv_thresh.get()
        max_iter = self.mcr_max_iter.get()
        init_method = self.mcr_init_method.get()

        C, S, lof = self._mcr_als_engine(
            self.y_data, n, use_unimodality=use_unimodality,
            tol=tol, max_iter=max_iter, init_method=init_method
        )
        r2_unc, r2_cen = self._calculate_r2(self.y_data, C, S)
        self.mcr_C, self.mcr_S = C, S

        self.fig_e.clear()
        ax1 = self.fig_e.add_subplot(211)
        ax2 = self.fig_e.add_subplot(212)
        colors = plt.cm.viridis(np.linspace(0, 1, n))
        for i in range(n):
            ax1.plot(C[:, i], label=f"Component {i + 1}", color=colors[i])
            ax2.plot(self.x_c, S[i, :], label=f"Component {i + 1}", color=colors[i])
        ax1.set_title(
            f"Concentration Profiles (MCR-ALS | LOF={lof:.2f}%, R²_unc={r2_unc:.2f}%, R²_cen={r2_cen:.2f}%)"
        )
        ax1.set_xlabel("Spectrum Index")
        ax1.legend()
        ax2.set_title("Pure Component Spectra (L2-normalized)")
        ax2.set_xlabel("Wavenumber (cm⁻¹)")
        ax2.invert_xaxis()
        ax2.legend()
        self.fig_e.tight_layout()
        self._safe_draw(self.can_e)

    def run_mcr_bootstrap(self):
        n = self.n_comp.get()
        n_replicates = max(2, self.mcr_bootstrap_n.get())
        use_unimodality = self.mcr_unimodality.get()
        tol = self.mcr_conv_thresh.get()
        max_iter = self.mcr_max_iter.get()
        init_method = self.mcr_init_method.get()

        D = self.y_data
        n_spectra = D.shape[0]

        # Reference decomposition on full unshuffled dataset
        C_ref, S_ref, lof_ref = self._mcr_als_engine(
            D, n, use_unimodality=use_unimodality,
            tol=tol, max_iter=max_iter, init_method=init_method
        )
        r2_unc, r2_cen = self._calculate_r2(D, C_ref, S_ref)

        collected_C, collected_S = [], []

        for _ in range(n_replicates):
            indices = np.random.choice(n_spectra, n_spectra, replace=True)
            if use_unimodality:
                indices = np.sort(indices)
            D_sample = D[indices, :]

            _, S_boot, _ = self._mcr_als_engine(
                D_sample, n, use_unimodality=use_unimodality,
                tol=max(tol, 1e-5), max_iter=min(max_iter, 200), init_method=init_method
            )

            # Align S_boot components to S_ref using Hungarian assignment on max correlation
            S_ref_c = S_ref - S_ref.mean(axis=1, keepdims=True)
            S_boot_c = S_boot - S_boot.mean(axis=1, keepdims=True)
            denom = (
                np.linalg.norm(S_ref_c, axis=1, keepdims=True)
                * np.linalg.norm(S_boot_c, axis=1, keepdims=True).T
            )
            if np.any(denom < 1e-12):
                sim = S_ref @ S_boot.T
            else:
                sim = (S_ref_c @ S_boot_c.T) / denom

            _, col_ind = linear_sum_assignment(-sim)
            S_aligned = S_boot[col_ind, :]

            # Project aligned S_boot onto original unshuffled D via NNLS
            C_boot = np.zeros((n_spectra, n))
            for k in range(n_spectra):
                C_boot[k, :], _ = nnls(S_aligned.T, D[k, :])
            if use_unimodality:
                for j in range(n):
                    C_boot[:, j] = self._unimodality_constraint(C_boot[:, j])

            collected_C.append(C_boot)
            collected_S.append(S_aligned)

        C_stack = np.stack(collected_C)
        S_stack = np.stack(collected_S)

        C_mean = np.mean(C_stack, axis=0)
        C_lo, C_hi = np.percentile(C_stack, [2.5, 97.5], axis=0)
        S_mean = np.mean(S_stack, axis=0)
        S_lo, S_hi = np.percentile(S_stack, [2.5, 97.5], axis=0)

        self.mcr_C, self.mcr_S = C_mean, S_mean

        self.fig_e.clear()
        ax1 = self.fig_e.add_subplot(211)
        ax2 = self.fig_e.add_subplot(212)
        colors = plt.cm.viridis(np.linspace(0, 1, n))
        time_axis = np.arange(n_spectra)

        for i in range(n):
            ax1.plot(time_axis, C_mean[:, i], label=f"Component {i + 1}", color=colors[i])
            ax1.fill_between(time_axis, C_lo[:, i], C_hi[:, i], color=colors[i], alpha=0.2)
            ax2.plot(self.x_c, S_mean[i, :], label=f"Component {i + 1}", color=colors[i])
            ax2.fill_between(self.x_c, S_lo[i, :], S_hi[i, :], color=colors[i], alpha=0.2)

        ax1.set_title(
            f"Concentration Profiles (95% Bootstrap CI | Ref LOF={lof_ref:.2f}%, R²_unc={r2_unc:.2f}%, R²_cen={r2_cen:.2f}%)"
        )
        ax1.set_xlabel("Spectrum Index")
        ax1.legend()
        ax2.set_title("Component Spectra (95% Bootstrap CI, aligned)")
        ax2.set_xlabel("Wavenumber (cm⁻¹)")
        ax2.invert_xaxis()
        ax2.legend()
        self.fig_e.tight_layout()
        self._safe_draw(self.can_e)

    def run_pca(self):
        if self.y_data is None:
            return
        n_comp_pca = min(self.n_comp.get(), self.y_data.shape[0], self.y_data.shape[1])
        pca = PCA(n_components=n_comp_pca)
        self.pca_scores = pca.fit_transform(self.y_data)

        self.fig_e.clear()
        ax1 = self.fig_e.add_subplot(211)
        ax2 = self.fig_e.add_subplot(212)
        p = ax1.scatter(
            self.pca_scores[:, 0], self.pca_scores[:, 1],
            c=range(len(self.pca_scores)), cmap='viridis', edgecolor='k', alpha=0.7
        )
        ax1.set_title("PCA Scores")
        ax1.set_xlabel("PC 1")
        ax1.set_ylabel("PC 2")
        self.fig_e.colorbar(p, ax=ax1, label="Spectrum Index")

        for i in range(min(n_comp_pca, 3)):
            ax2.plot(self.x_c, pca.components_[i], label=f"PC {i + 1}")
        ax2.invert_xaxis()
        ax2.legend()
        ax2.set_title("PCA Loadings")
        ax2.set_xlabel("Wavenumber (cm⁻¹)")
        self.fig_e.tight_layout()
        self._safe_draw(self.can_e)

    def run_kmeans_on_pca(self):
        if self.pca_scores is None:
            messagebox.showwarning("No Data", "Please run PCA analysis first.")
            return

        k = self.kmeans_k.get()
        kmeans = KMeans(n_clusters=k, random_state=0, n_init='auto').fit(self.pca_scores[:, :2])
        labels = kmeans.labels_

        ax1 = self.fig_e.axes[0]
        ax1.clear()
        p = ax1.scatter(
            self.pca_scores[:, 0], self.pca_scores[:, 1],
            c=labels, cmap='viridis', edgecolor='k', alpha=0.7
        )
        ax1.set_title(f"PCA Scores with K-Means (k={k})")
        ax1.set_xlabel("PC 1")
        ax1.set_ylabel("PC 2")
        handles, _ = p.legend_elements()
        ax1.legend(handles, [f'Cluster {i}' for i in range(k)], title="Clusters")
        self.can_e.draw()

    def rubberband_baseline(self, y_spectrum):
        """Lower convex hull baseline interpolation on sorted (x, y) pairs."""
        n = len(y_spectrum)
        if n < 3:
            return np.zeros_like(y_spectrum)
        x = np.arange(n, dtype=float)
        points = np.column_stack([x, y_spectrum])
        try:
            hull = ConvexHull(points)
            v = hull.vertices  # CCW order in 2D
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

    def _on_span_select(self, xmin, xmax):
        self.range_min.set(f"{min(xmin, xmax):.2f}")
        self.range_max.set(f"{max(xmin, xmax):.2f}")
        self.apply_range()

    def export_mcr_data(self):
        if self.mcr_C is None or self.mcr_S is None:
            messagebox.showwarning("No Data", "No MCR results available to export.")
            return
        file_path = filedialog.asksaveasfilename(
            title="Save MCR Results As...", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not file_path:
            return
        try:
            c_path = file_path.replace(".csv", "_concentrations.csv")
            c_df = pd.DataFrame(self.mcr_C, columns=[f"Component_{i + 1}" for i in range(self.mcr_C.shape[1])])
            c_df.to_csv(c_path, index_label="Spectrum_Index")

            s_path = file_path.replace(".csv", "_spectra.csv")
            s_df = pd.DataFrame(self.mcr_S.T, columns=[f"Component_{i + 1}" for i in range(self.mcr_S.shape[0])])
            s_df.insert(0, "Wavenumber", self.x_c)
            s_df.to_csv(s_path, index=False)

            messagebox.showinfo("Success", f"MCR results saved to:\n{c_path}\n{s_path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save files: {e}")

    def reset_full_pipeline(self):
        if self.x_full is None:
            return
        self.prep_base_als.set(False)
        self.prep_smooth.set(False)
        self.prep_snv.set(False)
        self.prep_area_norm.set(False)
        self.prep_deriv.set("None")
        self.prep_base_rubberband.set(False)
        self.prep_minmax.set(False)
        self.display_step.set("1")
        self.range_min.set(f"{float(self.x_full.min()):.1f}")
        self.range_max.set(f"{float(self.x_full.max()):.1f}")
        self.x_c, self.y_c_raw = self.x_full.copy(), self.y_full.copy()
        self.process_all()
        messagebox.showinfo("Reset", "Original data and settings restored.")

    def als_baseline(self, y, lam=1e6, p=0.01):
        return baseline_als(y, lam=lam, p=p, niter=10)

    def process_all(self):
        if self.y_c_raw is None:
            return
        d = self.y_c_raw.copy()
        try:
            d_corrected = d.copy()
            if self.prep_base_als.get():
                baselines = np.apply_along_axis(self.als_baseline, 1, d_corrected, lam=self.als_lam.get())
                d_corrected -= baselines
            if self.prep_base_rubberband.get():
                baselines = np.apply_along_axis(self.rubberband_baseline, 1, d_corrected)
                d_corrected -= baselines
            d = d_corrected
            if self.prep_smooth.get():
                d = savgol_filter(d, self.sg_win.get(), 2, axis=1)
            dv = self.prep_deriv.get()
            if dv != "None":
                der = 1 if dv == "1st Deriv" else 2
                d = savgol_filter(d, self.sg_win.get(), 2, deriv=der, axis=1)
            if self.prep_snv.get():
                d = (d - d.mean(axis=1)[:, None]) / (d.std(axis=1)[:, None] + 1e-9)
            if self.prep_minmax.get():
                d = (d - d.min(axis=1)[:, np.newaxis]) / (
                    d.max(axis=1)[:, np.newaxis] - d.min(axis=1)[:, np.newaxis] + 1e-9
                )
            if self.prep_area_norm.get():
                trap_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
                d = d / (trap_fn(np.abs(d), axis=1)[:, None] + 1e-9)

            self.y_data = d
            self._draw_main_spectra()
        except Exception as e:
            print(f"Preprocessing error: {e}")

    def _draw_main_spectra(self):
        self.ax_p.clear()
        step = int(self.display_step.get()) if self.display_step.get().isdigit() and int(self.display_step.get()) > 0 else 1
        segments = [np.column_stack([self.x_c, row]) for row in self.y_data[::step]]
        lc = LineCollection(segments, cmap='viridis', alpha=0.4)
        lc.set_array(np.linspace(0, 1, len(segments)))
        self.ax_p.add_collection(lc)
        self.ax_p.set_xlim(self.x_c.max(), self.x_c.min())
        self.ax_p.set_xlabel("Wavenumber (cm⁻¹)")
        self.ax_p.set_ylabel("Intensity / Absorbance")
        self.ax_p.set_title("Preprocessed Spectra Preview")
        self.ax_p.grid(True, linestyle='--', alpha=0.5)
        self.ax_p.autoscale_view()
        self.can_p.draw()

    def run_efa(self):
        D = self.y_data
        n_spectra, n_points = D.shape
        if n_spectra < 4:
            self.root.after(0, lambda: messagebox.showwarning("EFA", "Too few spectra (minimum 4 required)."))
            return
        k_sv = min(n_spectra, n_points, 8)
        fwd, bwd = [], []
        for i in range(2, n_spectra + 1):
            s = np.linalg.svd(D[:i, :], compute_uv=False)
            padded_s = np.zeros(k_sv)
            padded_s[:min(len(s), k_sv)] = s[:k_sv]
            fwd.append(padded_s)
        for i in range(n_spectra - 1, 1, -1):
            s = np.linalg.svd(D[i - 1:, :], compute_uv=False)
            padded_s = np.zeros(k_sv)
            padded_s[:min(len(s), k_sv)] = s[:k_sv]
            bwd.append(padded_s)
        bwd = bwd[::-1]

        self.ax_efa.clear()
        f_arr = np.log10(np.array(fwd) + 1e-20)
        b_arr = np.log10(np.array(bwd) + 1e-20)
        colors = ['#e74c3c', '#2ecc71', '#3498db', '#f1c40f', '#9b59b6', '#34495e', '#e67e22', '#7f8c8d']
        forward_x = range(2, n_spectra + 1)
        backward_x = range(1, n_spectra - 1)
        for i in range(k_sv):
            self.ax_efa.plot(forward_x, f_arr[:, i], color=colors[i], linestyle='-', lw=2)
            self.ax_efa.plot(backward_x, b_arr[:, i], color=colors[i], linestyle='--', lw=1.5)
        self.ax_efa.set_title("Evolving Factor Analysis (EFA)", fontsize=12, fontweight='bold')
        self.ax_efa.set_xlabel("Spectrum Index / Time")
        self.ax_efa.set_ylabel("log10 (Singular Value)")
        self.ax_efa.grid(True, linestyle=':', alpha=0.6)
        self.ax_efa.plot([], [], 'k-', label='Forward')
        self.ax_efa.plot([], [], 'k--', label='Backward')
        self.ax_efa.legend()
        if f_arr.size > 0 and np.any(f_arr > -19):
            self.ax_efa.set_ylim(bottom=np.nanmin(f_arr[f_arr > -19]) - 1, top=np.nanmax(f_arr) + 1)
        self._safe_draw(self.can_efa)

    def run_wfa(self):
        win = self.wfa_window.get()
        n = len(self.y_data)
        ranks, sv_traces = [], []
        for i in range(n - win + 1):
            s = np.linalg.svd(self.y_data[i:i + win, :], compute_uv=False)
            ranks.append(np.sum(s > (s[0] * 0.05)))
            sv_traces.append(s[:5])
        self.fig_r.clear()
        ax1 = self.fig_r.add_subplot(211)
        ax2 = self.fig_r.add_subplot(212)
        ax1.step(range(len(ranks)), ranks, where='post', color='#2c3e50', lw=2)
        ax1.set_title("Local Matrix Rank")
        ax1.set_ylabel("Number of factors")
        ax1.set_xlabel("Window index")
        ax2.plot(np.log10(np.array(sv_traces) + 1e-10))
        ax2.set_title("Singular Values in Window")
        ax2.set_ylabel("log10(SV)")
        ax2.set_xlabel("Window index")
        self.fig_r.tight_layout()
        self._safe_draw(self.can_r)

    def run_ranking_dual(self):
        _, s, _ = np.linalg.svd(self.y_data, full_matrices=False)
        self.fig_r.clear()
        ax1 = self.fig_r.add_subplot(211)
        ax2 = self.fig_r.add_subplot(212)
        ax1.semilogy(range(1, min(11, len(s) + 1)), (s ** 2)[:10], 'ro-')
        ax1.set_title("Scree Plot")
        ax1.set_ylabel("Eigenvalue")
        ax1.set_xlabel("Factor number")

        r, c = self.y_data.shape
        sm = min(r, c)
        lg = max(r, c)
        max_k = min(sm, 15)
        k_vals = list(range(1, max_k))
        ind = [
            (np.sqrt(np.sum((s ** 2)[k:]) / (lg * (sm - k)))) / ((sm - k) ** 2)
            for k in k_vals
        ]
        ax2.plot(k_vals, ind, 'bs-')
        ax2.set_title("Malinowski IND Function")
        ax2.set_ylabel("IND Value")
        ax2.set_xlabel("Number of factors")
        self.fig_r.tight_layout()
        self._safe_draw(self.can_r)

    def run_heatmap(self):
        self.fig_2d.clear()
        ax = self.fig_2d.add_subplot(111)
        im = ax.imshow(
            self.y_data, aspect='auto',
            extent=[self.x_c.max(), self.x_c.min(), len(self.y_data), 0], cmap='magma'
        )
        ax.set_title("Spectral Evolution (Heatmap)")
        ax.set_xlabel("Wavenumber (cm⁻¹)")
        ax.set_ylabel("Spectrum Index (Time)")
        self.fig_2d.colorbar(im)
        self._safe_draw(self.can_2d)

    def run_2dcos(self):
        D = self.y_data - np.mean(self.y_data, axis=0)
        phi = (D.T @ D) / (len(D) - 1)
        self.fig_2d.clear()
        ax = self.fig_2d.add_subplot(111)
        vmax = np.abs(phi).max()
        cp = ax.contourf(self.x_c, self.x_c, phi, 40, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.set_title("2D-COS: Synchronous Correlation")
        ax.set_xlabel("Wavenumber (cm⁻¹)")
        ax.set_ylabel("Wavenumber (cm⁻¹)")
        self.fig_2d.colorbar(cp)
        self._safe_draw(self.can_2d)

    def run_2dcos_async(self):
        D_dynamic = self.y_data - np.mean(self.y_data, axis=0)
        n = D_dynamic.shape[0]
        N = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    N[i, j] = 1 / (np.pi * (j - i))
        psi = (D_dynamic.T @ N @ D_dynamic) / (n - 1)
        self.fig_2d.clear()
        ax = self.fig_2d.add_subplot(111)
        vmax = np.abs(psi).max()
        cp = ax.contourf(self.x_c, self.x_c, psi, 40, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.set_title("2D-COS: Asynchronous Correlation")
        ax.set_xlabel("Wavenumber (cm⁻¹)")
        ax.set_ylabel("Wavenumber (cm⁻¹)")
        self.fig_2d.colorbar(cp)
        self._safe_draw(self.can_2d)

    def load_csv_folder(self):
        p = filedialog.askdirectory(title="Select folder with CSV/TXT/DPT spectra")
        if not p:
            return

        fs = sorted(
            glob.glob(os.path.join(p, "*.csv")) + glob.glob(os.path.join(p, "*.txt")) + glob.glob(os.path.join(p, "*.dpt")),
            key=lambda x: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', x)]
        )

        if not fs:
            messagebox.showwarning("No Files", "No CSV/TXT/DPT files found in the selected folder.")
            return

        y_l, x_t = [], None

        for f in fs:
            try:
                df = None
                for sep in [',', ';', '\t', r'\s+']:
                    try:
                        temp = pd.read_csv(f, sep=sep, header=None, encoding='utf-8-sig', engine='python')
                        if temp.shape[1] >= 2:
                            c0 = pd.to_numeric(temp.iloc[:, 0].astype(str).str.replace(',', '.'), errors='coerce')
                            c1 = pd.to_numeric(temp.iloc[:, 1].astype(str).str.replace(',', '.'), errors='coerce')

                            mask = c0.notna() & c1.notna()
                            if mask.sum() > 5:
                                df = pd.DataFrame({'x': c0[mask].values, 'y': c1[mask].values})
                                break
                    except Exception:
                        continue

                if df is None:
                    continue

                cur_x = df['x'].values.astype(float)
                cur_y = df['y'].values.astype(float)

                if x_t is None:
                    x_t = cur_x

                if len(cur_y) == len(x_t):
                    y_l.append(cur_y)
                elif len(cur_x) > 1 and x_t is not None:
                    y_interp = np.interp(
                        x_t,
                        cur_x[::-1] if cur_x[0] > cur_x[-1] else cur_x,
                        cur_y[::-1] if cur_x[0] > cur_x[-1] else cur_y
                    )
                    y_l.append(y_interp)

            except Exception as e:
                print(f"Error loading file {f}: {e}")
                continue

        if y_l and x_t is not None:
            self.x_full = np.array(x_t, dtype=float)
            self.y_full = np.array(y_l, dtype=float)
            self.reset_full_pipeline()
        else:
            messagebox.showerror(
                "Load Error",
                "Failed to load data from folder. Ensure files contain at least two numeric columns."
            )

    def load_opus_files(self):
        ps = filedialog.askopenfilenames(title="Select Bruker OPUS files")
        if not ps:
            return
        y_l, x_t = [], None
        for p in sorted(ps):
            try:
                o = read_opus(p)
                b = o.ab if 'ab' in o.data_keys else (o.atr if 'atr' in o.data_keys else None)
                if b:
                    if x_t is None:
                        x_t = np.array(b.x, dtype=float)
                    y_l.append(np.array(b.y, dtype=float))
            except Exception:
                continue
        if y_l:
            self.x_full = np.array(x_t, dtype=float)
            self.y_full = np.array(y_l, dtype=float)
            self.reset_full_pipeline()

    def apply_range(self):
        try:
            min_val = float(self.range_min.get())
            max_val = float(self.range_max.get())
            m = (self.x_full >= min(min_val, max_val)) & (self.x_full <= max(min_val, max_val))
            self.x_c, self.y_c_raw = self.x_full[m], self.y_full[:, m]
            self.process_all()
        except Exception as e:
            print(f"Range cropping error: {e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = SpectraEvoPro(root)
    root.mainloop()
