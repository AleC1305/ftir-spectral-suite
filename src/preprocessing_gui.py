import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import RectangleSelector

from src.utils import (
    H2O_MOLAR_MASS,
    H2O_DENSITY,
    D2O_MOLAR_MASS,
    D2O_DENSITY,
    REF_TEMPERATURE,
    IR_BAND_DATABASE,
    baseline_als,
    load_spectrum_df,
)

# --- PLOT AESTHETICS ---
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    pass

plt.rcParams.update({
    'font.size': 7,
    'axes.labelsize': 7,
    'axes.titlesize': 8,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'figure.titlesize': 8
})


def _maximize_or_resize(window, fallback="1400x900"):
    try:
        window.state('zoomed')
    except tk.TclError:
        window.geometry(fallback)


# ==============================================================================
# --- WOW MODULE (H2O / D2O Solvent Subtraction) ---
# ==============================================================================
class SolventSubApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("FTIR Spectrum Corrector - Solvent Subtraction (H₂O / D₂O)")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.solvent_path = tk.StringVar()
        self.sample_files = []
        self.file_prefix = tk.StringVar(value="CORR_")
        self.solvent_type = tk.StringVar(value="H2O")
        self.conc_entries = {}
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')
        self.pure_solvent_conc = H2O_DENSITY / H2O_MOLAR_MASS

        self.setup_main_layout()

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_panel = ttk.Frame(self.main_pane)
        self.left_panel.pack_propagate(False)
        self.left_panel.config(width=300)
        self.main_pane.add(self.left_panel, weight=0)

        self.right_panel = ttk.Frame(self.main_pane, relief="sunken", borderwidth=1)
        self.main_pane.add(self.right_panel, weight=1)

        self.create_control_widgets(self.left_panel)
        self.create_plot_area(self.right_panel)

    def create_plot_area(self, parent_frame):
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=110)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.ax.set_title("Waiting for data...", color='gray', fontsize=8)
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)", fontsize=7)
        self.ax.set_ylabel("Absorbance", fontsize=7)
        self.ax.tick_params(axis='both', labelsize=6)
        self.ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.rs = RectangleSelector(
            self.ax, self.on_zoom_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords='pixels', interactive=False,
            props=dict(facecolor='blue', edgecolor='black', alpha=0.2, fill=True)
        )
        self.canvas.mpl_connect('button_press_event', self.on_right_click_reset)

    def on_zoom_select(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return
        self.ax.set_xlim(max(eclick.xdata, erelease.xdata), min(eclick.xdata, erelease.xdata))
        self.ax.set_ylim(min(eclick.ydata, erelease.ydata), max(eclick.ydata, erelease.ydata))
        self.canvas.draw()

    def on_right_click_reset(self, event):
        if event.button in (2, 3):
            self.ax.autoscale(enable=True, axis='both')
            left, right = self.ax.get_xlim()
            if left < right:
                self.ax.set_xlim(right, left)
            self.canvas.draw()

    def update_plot_multi(self, datasets):
        self.ax.clear()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        for i, data in enumerate(datasets):
            color = colors[i % len(colors)]
            self.ax.plot(data['x'], data['raw'], color='gray', alpha=0.35, linewidth=0.8, zorder=1)
            self.ax.plot(data['x'], data['solvent'], color='blue', alpha=0.4, linewidth=0.8, linestyle='--', zorder=2)
            self.ax.plot(data['x'], data['corr'], label=data['name'], color=color, alpha=0.9, linewidth=1.0, zorder=3)
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)", fontsize=7)
        self.ax.set_ylabel("Absorbance", fontsize=7)
        self.ax.invert_xaxis()
        self.ax.legend(loc='upper right', frameon=True, fontsize=8)
        self.ax.grid(True, linestyle=':', alpha=0.6)
        self.rs = RectangleSelector(
            self.ax, self.on_zoom_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords='pixels', interactive=False,
            props=dict(facecolor='blue', edgecolor='black', alpha=0.2, fill=True)
        )
        self.canvas.draw()

    def change_solvent(self):
        old_conc = self.pure_solvent_conc
        if self.solvent_type.get() == "D2O":
            self.pure_solvent_conc = D2O_DENSITY / D2O_MOLAR_MASS
            self.btn_select_solvent.config(text="D₂O...")
        else:
            self.pure_solvent_conc = H2O_DENSITY / H2O_MOLAR_MASS
            self.btn_select_solvent.config(text="H₂O...")

        self.lbl_solvent_info.config(
            text=f"C₀ ({self.solvent_type.get()}, {REF_TEMPERATURE}) = {self.pure_solvent_conc:.2f} mol/L"
        )

        old_str = f"{old_conc:.2f}"
        new_str = f"{self.pure_solvent_conc:.2f}"
        for entry in self.conc_entries.values():
            if entry.get().strip().replace(',', '.') == old_str:
                entry.delete(0, tk.END)
                entry.insert(0, new_str)

        self.log(f"Selected solvent: {self.solvent_type.get()} (C₀ = {new_str} mol/L)")

    def select_solvent_file(self):
        solv = self.solvent_type.get()
        path = filedialog.askopenfilename(title=f"Select reference solvent spectrum ({solv})")
        if path:
            self.solvent_path.set(path)

    def select_sample_files(self):
        paths = filedialog.askopenfilenames(title="Select sample spectra")
        if paths:
            for path in paths:
                if path not in self.sample_files:
                    self.sample_files.append(path)
                    self.add_sample_row(path)

    def add_sample_row(self, path):
        row = ttk.Frame(self.scroll_inner)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=os.path.basename(path), width=20, anchor="w", wraplength=150).pack(
            side="left", padx=2, fill='x', expand=True
        )
        entry = ttk.Entry(row, width=10)
        entry.pack(side="left", padx=2)
        entry.insert(0, f"{self.pure_solvent_conc:.2f}")
        self.conc_entries[path] = entry

    def create_control_widgets(self, parent):
        ttk.Button(parent, text="⬅ Back to Main Menu", command=self.close_window).pack(fill="x", padx=5, pady=5)

        top = ttk.LabelFrame(parent, text="1. Configuration", padding=3)
        top.pack(fill="x", padx=3, pady=3)

        sol_frame = ttk.Frame(top)
        sol_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 3))
        ttk.Label(sol_frame, text="Solvent:").pack(side="left", padx=(0, 4))
        ttk.Radiobutton(
            sol_frame, text="H₂O", variable=self.solvent_type,
            value="H2O", command=self.change_solvent
        ).pack(side="left", padx=2)
        ttk.Radiobutton(
            sol_frame, text="D₂O", variable=self.solvent_type,
            value="D2O", command=self.change_solvent
        ).pack(side="left", padx=2)

        self.lbl_solvent_info = ttk.Label(
            top,
            text=f"C₀ (H2O, {REF_TEMPERATURE}) = {self.pure_solvent_conc:.2f} mol/L",
            foreground="#1f4e79"
        )
        self.lbl_solvent_info.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 3))

        ttk.Entry(top, textvariable=self.solvent_path).grid(row=2, column=0, sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        self.btn_select_solvent = ttk.Button(top, text="H₂O...", command=self.select_solvent_file)
        self.btn_select_solvent.grid(row=2, column=1)

        ttk.Button(top, text="➕ Samples", command=self.select_sample_files).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(3, 0)
        )

        mid = ttk.LabelFrame(parent, text="2. Solvent Conc. [mol/L]", padding=3)
        mid.pack(fill="both", expand=True, padx=3, pady=3)
        cv = tk.Canvas(mid)
        sb = ttk.Scrollbar(mid, command=cv.yview)
        self.scroll_inner = ttk.Frame(cv)
        cv.create_window((0, 0), window=self.scroll_inner, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        self.scroll_inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        bot = ttk.LabelFrame(parent, text="3. Action", padding=3)
        bot.pack(fill="x", padx=3, pady=3)
        ttk.Entry(bot, textvariable=self.file_prefix, width=8).pack(side="left")
        ttk.Button(bot, text="START", command=self.run_processing).pack(side="right")

        self.log_text = scrolledtext.ScrolledText(parent, height=8)
        self.log_text.pack(fill="both", padx=3, pady=3, expand=True)

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def run_processing(self):
        solv = self.solvent_type.get()

        if not self.solvent_path.get() or not self.sample_files:
            return

        df_solv = load_spectrum_df(self.solvent_path.get())
        if df_solv is None:
            messagebox.showerror("Error", f"Failed to load {solv} reference spectrum.")
            return

        y_solv = df_solv['y'].values
        x_solv = df_solv['x'].values
        len_solv = len(x_solv)
        range_solv = (min(x_solv), max(x_solv))

        # Pre-scan verification
        conflicts = []
        active_paths = [p for p, ent in self.conc_entries.items() if ent.get()]

        for path in active_paths:
            fname = os.path.basename(path)
            df_temp = load_spectrum_df(path)

            if df_temp is None:
                conflicts.append(f"• {fname}: File read error")
                continue

            x_temp = df_temp['x'].values
            len_temp = len(x_temp)
            range_temp = (min(x_temp), max(x_temp))

            if len_temp != len_solv:
                conflicts.append(f"• {fname}: Point count mismatch!\n    {solv}: {len_solv}, Sample: {len_temp}")
                continue

            diff_min = abs(range_temp[0] - range_solv[0])
            diff_max = abs(range_temp[1] - range_solv[1])

            if diff_min > 1.0 or diff_max > 1.0:
                conflicts.append(
                    f"• {fname}: Different spectral range!\n"
                    f"    {solv}: {range_solv[1]:.1f}-{range_solv[0]:.1f}\n"
                    f"    Sample: {range_temp[1]:.1f}-{range_temp[0]:.1f}"
                )

        if conflicts:
            report = "\n".join(conflicts[:10])
            if len(conflicts) > 10:
                report += f"\n... and {len(conflicts) - 10} more."

            messagebox.showerror(
                "Spectrum Mismatch",
                f"Cannot perform subtraction. Dimension or range discrepancies detected:\n\n{report}\n\n"
                f"The {solv} reference and sample spectra must share the same resolution and wavenumber range."
            )
            return

        # Processing
        files_to_overwrite = []
        save_dir = os.path.dirname(self.sample_files[0])
        for path in active_paths:
            out_name = f"{self.file_prefix.get()}{os.path.basename(path)}"
            if os.path.exists(os.path.join(save_dir, out_name)):
                files_to_overwrite.append(out_name)

        decision = None
        if files_to_overwrite:
            decision = messagebox.askyesnocancel("Conflict", "Output files already exist. Overwrite?")
            if decision is None:
                return

        plots = []
        processed_count = 0

        for path, ent in self.conc_entries.items():
            try:
                c = float(ent.get().replace(',', '.'))
            except ValueError:
                continue

            df = load_spectrum_df(path)
            if df is None:
                continue

            scaled_solv = y_solv * (c / self.pure_solvent_conc)
            res = df['y'].values - scaled_solv

            plots.append({
                'name': os.path.basename(path),
                'x': df['x'].values,
                'raw': df['y'].values,
                'solvent': scaled_solv,
                'corr': res
            })

            out_path = os.path.join(os.path.dirname(path), f"{self.file_prefix.get()}{os.path.basename(path)}")
            if os.path.exists(out_path) and decision is False:
                continue

            pd.DataFrame({0: df['x'].values, 1: res}).to_csv(
                out_path, sep=';', decimal='.', index=False, header=False, float_format='%.6f'
            )
            processed_count += 1

        self.update_plot_multi(plots)
        self.log(f"Completed successfully ({solv}, C₀={self.pure_solvent_conc:.2f} M) for {processed_count} files.")


# ==============================================================================
# --- CUT MODULE (Range Cropping) ---
# ==============================================================================
class SpectrumCutterApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("Spectrum Range Cutter")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.file_list = []
        self.file_prefix = tk.StringVar(value="CUT_")
        self.range_start = tk.DoubleVar(value=1800.0)
        self.range_end = tk.DoubleVar(value=900.0)
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')

        self.setup_main_layout()

    def log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left = ttk.Frame(self.main_pane)
        self.left.pack_propagate(False)
        self.left.config(width=300)
        self.main_pane.add(self.left, weight=0)

        self.right = ttk.Frame(self.main_pane)
        self.main_pane.add(self.right, weight=1)

        ttk.Button(self.left, text="⬅ Back to Main Menu", command=self.close_window).pack(fill="x", pady=5, padx=5)
        ttk.Button(self.left, text="➕ Add files", command=self.select_files).pack(fill="x", padx=5)
        self.lb = tk.Listbox(self.left, height=10)
        self.lb.pack(fill="both", expand=True, padx=5, pady=5)

        fr = ttk.Frame(self.left)
        fr.pack(fill="x", padx=5)
        ttk.Entry(fr, textvariable=self.range_start, width=8).pack(side="left", expand=True, fill='x')
        ttk.Label(fr, text="-").pack(side="left")
        ttk.Entry(fr, textvariable=self.range_end, width=8).pack(side="left", expand=True, fill='x')

        fr_pref = ttk.Frame(self.left)
        fr_pref.pack(fill='x', padx=5, pady=2)
        ttk.Label(fr_pref, text="Prefix:").pack(side='left')
        ttk.Entry(fr_pref, textvariable=self.file_prefix, width=8).pack(side="left", expand=True, fill='x')

        ttk.Button(self.left, text="CROP & SAVE", command=self.run).pack(fill="x", pady=5, padx=5)
        self.log_text = scrolledtext.ScrolledText(self.left, height=8)
        self.log_text.pack(fill="x", padx=5, pady=5)

        self.fig, self.ax = plt.subplots(figsize=(5, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, self.right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self.right)
        self.rs = RectangleSelector(self.ax, self.zoom, useblit=True, button=[1], interactive=False)
        self.canvas.mpl_connect('button_press_event', self.reset)

    def zoom(self, e1, e2):
        if e1.xdata is None or e2.xdata is None:
            return
        self.ax.set_xlim(max(e1.xdata, e2.xdata), min(e1.xdata, e2.xdata))
        self.ax.set_ylim(min(e1.ydata, e2.ydata), max(e1.ydata, e2.ydata))
        self.canvas.draw()

    def reset(self, e):
        if e.button in (2, 3):
            self.ax.autoscale()
            left, right = self.ax.get_xlim()
            if left < right:
                self.ax.set_xlim(right, left)
            self.canvas.draw()

    def select_files(self):
        files = filedialog.askopenfilenames(title="Select spectra to crop")
        for f in files:
            if f not in self.file_list:
                self.file_list.append(f)
                self.lb.insert(tk.END, os.path.basename(f))

    def run(self):
        try:
            mx = max(self.range_start.get(), self.range_end.get())
            mn = min(self.range_start.get(), self.range_end.get())
        except tk.TclError:
            return

        if not self.file_list:
            return
        folder = os.path.dirname(self.file_list[0])
        existing = [
            f for f in self.file_list
            if os.path.exists(os.path.join(folder, f"{self.file_prefix.get()}{os.path.basename(f)}"))
        ]
        decision = None
        if existing:
            decision = messagebox.askyesnocancel("Conflict", "Output files already exist. Overwrite?")
            if decision is None:
                return

        self.ax.clear()
        saved = 0
        for f in self.file_list:
            df = load_spectrum_df(f)
            if df is None:
                continue
            cut = df[(df['x'] <= mx) & (df['x'] >= mn)]
            if cut.empty:
                continue
            self.ax.plot(cut['x'], cut['y'], label=os.path.basename(f))

            out_path = os.path.join(folder, f"{self.file_prefix.get()}{os.path.basename(f)}")
            if os.path.exists(out_path) and decision is False:
                continue

            cut.to_csv(out_path, sep=';', decimal='.', index=False, header=False, float_format='%.6f')
            saved += 1

        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Absorbance")
        self.ax.set_xlim(mx, mn)
        if saved > 0:
            self.ax.legend()
        self.canvas.draw()
        self.log(f"Cropped and saved {saved} files ({mx:.1f} - {mn:.1f} cm-1).")


# ==============================================================================
# --- BASE MODULE (ALS Baseline Correction) ---
# ==============================================================================
class BaselineCorrectionApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("Baseline Correction (ALS)")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.file_list = []
        self.file_prefix = tk.StringVar(value="BASE_")
        self.param_lambda = tk.DoubleVar(value=100000)
        self.param_p = tk.DoubleVar(value=0.001)
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')

        self.setup_main_layout()

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_panel = ttk.Frame(self.main_pane)
        self.left_panel.pack_propagate(False)
        self.left_panel.config(width=300)
        self.main_pane.add(self.left_panel, weight=0)

        self.right_panel = ttk.Frame(self.main_pane, relief="sunken", borderwidth=1)
        self.main_pane.add(self.right_panel, weight=1)

        self.create_control_widgets(self.left_panel)
        self.create_plot_area(self.right_panel)

    def create_plot_area(self, parent_frame):
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=110)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.ax.set_title("Baseline correction preview", color='gray', fontsize=8)
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)", fontsize=7)
        self.ax.set_ylabel("Absorbance", fontsize=7)
        self.ax.tick_params(axis='both', labelsize=6)
        self.ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.rs = RectangleSelector(
            self.ax, self.on_zoom_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords='pixels', interactive=False,
            props=dict(facecolor='blue', edgecolor='black', alpha=0.2, fill=True)
        )
        self.canvas.mpl_connect('button_press_event', self.on_right_click_reset)

    def on_zoom_select(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return
        self.ax.set_xlim(max(eclick.xdata, erelease.xdata), min(eclick.xdata, erelease.xdata))
        self.ax.set_ylim(min(eclick.ydata, erelease.ydata), max(eclick.ydata, erelease.ydata))
        self.canvas.draw()

    def on_right_click_reset(self, event):
        if event.button in (2, 3):
            self.ax.autoscale(enable=True, axis='both')
            left, right = self.ax.get_xlim()
            if left < right:
                self.ax.set_xlim(right, left)
            self.canvas.draw()

    def select_files(self):
        paths = filedialog.askopenfilenames(title="Select samples for baseline correction")
        if paths:
            for path in paths:
                if path not in self.file_list:
                    self.file_list.append(path)
                    self.listbox.insert(tk.END, os.path.basename(path))
            self.log(f"📂 Added {len(paths)} files.")

    def create_control_widgets(self, parent):
        nav_frame = ttk.Frame(parent)
        nav_frame.pack(fill="x", padx=5, pady=5)
        ttk.Button(nav_frame, text="⬅ Back to Main Menu", command=self.close_window).pack(
            side="left", fill="x", expand=True
        )

        file_frame = ttk.LabelFrame(parent, text="1. Files", padding=5)
        file_frame.pack(fill="x", padx=5, pady=3)
        ttk.Button(file_frame, text="➕ Add files", command=self.select_files).pack(fill="x", pady=2)

        list_frame = ttk.Frame(file_frame)
        list_frame.pack(fill="both", expand=True, pady=2)
        self.listbox = tk.Listbox(list_frame, height=8, selectmode=tk.EXTENDED)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.listbox.yview)
        self.listbox.config(yscrollcommand=scrollbar.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        param_frame = ttk.LabelFrame(parent, text="2. ALS Parameters", padding=5)
        param_frame.pack(fill="x", padx=5, pady=3)
        ttk.Label(param_frame, text="Smoothness (Lambda):").grid(row=0, column=0, padx=2, pady=2, sticky='w')
        ttk.Entry(param_frame, textvariable=self.param_lambda, width=12).grid(
            row=0, column=1, padx=2, pady=2, sticky='ew'
        )
        ttk.Label(param_frame, text="Asymmetry (p):").grid(row=1, column=0, padx=2, pady=2, sticky='w')
        ttk.Entry(param_frame, textvariable=self.param_p, width=12).grid(
            row=1, column=1, padx=2, pady=2, sticky='ew'
        )
        param_frame.grid_columnconfigure(1, weight=1)

        action_frame = ttk.LabelFrame(parent, text="3. Execute", padding=5)
        action_frame.pack(fill="x", padx=5, pady=3)
        ttk.Label(action_frame, text="Prefix:").pack(side="left", padx=2)
        ttk.Entry(action_frame, textvariable=self.file_prefix, width=8).pack(
            side="left", padx=2, expand=True, fill='x'
        )
        ttk.Button(action_frame, text="CORRECT & SAVE", command=self.run_correction).pack(side="right", padx=2)

        log_frame = ttk.LabelFrame(parent, text="Log", padding=5)
        log_frame.pack(fill="both", expand=True, padx=5, pady=3)
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8)
        self.log_text.pack(fill="both", expand=True)

    def run_correction(self):
        if not self.file_list:
            return
        try:
            lam, p = self.param_lambda.get(), self.param_p.get()
        except (ValueError, tk.TclError):
            return

        save_dir = os.path.dirname(self.file_list[0])
        prefix = self.file_prefix.get()

        files_to_overwrite = [
            os.path.basename(path) for path in self.file_list
            if os.path.exists(os.path.join(save_dir, f"{prefix}{os.path.basename(path)}"))
        ]

        decision = None
        if files_to_overwrite:
            decision = messagebox.askyesnocancel("Conflict", "Output files already exist. Overwrite?")
            if decision is None:
                return

        self.ax.clear()
        processed_count = 0
        for i, path in enumerate(self.file_list):
            df = load_spectrum_df(path)
            if df is None:
                continue
            y = df['y'].values
            baseline = baseline_als(y, lam, p)
            y_corr = y - baseline

            label = "Corrected" if i == 0 else ""
            self.ax.plot(df['x'], y, color='gray', alpha=0.3, linewidth=0.8)
            self.ax.plot(df['x'], y_corr, alpha=0.9, linewidth=1.0, label=label)

            out_path = os.path.join(save_dir, f"{prefix}{os.path.basename(path)}")
            if os.path.exists(out_path) and decision is False:
                continue

            pd.DataFrame({0: df['x'], 1: y_corr}).to_csv(
                out_path, index=False, header=False, sep=';', decimal='.', float_format='%.6f'
            )
            processed_count += 1
            self.log(f"OK: {os.path.basename(path)}")

        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)", fontsize=7)
        self.ax.set_ylabel("Absorbance", fontsize=7)
        self.ax.invert_xaxis()
        self.canvas.draw()
        messagebox.showinfo("Done", f"Processed {processed_count} files.")


# ==============================================================================
# --- IDENT MODULE (IR Band Identification) ---
# ==============================================================================
class BandIdentApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("IR Band Identification (Point & Click)")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.current_spectrum = None
        self.current_filename = ""
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')

        self.setup_main_layout()

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_panel = ttk.Frame(self.main_pane)
        self.left_panel.pack_propagate(False)
        self.left_panel.config(width=300)
        self.main_pane.add(self.left_panel, weight=0)

        self.right_panel = ttk.Frame(self.main_pane, relief="sunken", borderwidth=1)
        self.main_pane.add(self.right_panel, weight=1)

        self.create_control_widgets(self.left_panel)
        self.create_plot_area(self.right_panel)

    def create_control_widgets(self, parent):
        ttk.Button(parent, text="⬅ Back to Main Menu", command=self.close_window).pack(fill="x", padx=5, pady=5)

        load_frame = ttk.LabelFrame(parent, text="Load Spectrum", padding=5)
        load_frame.pack(fill="x", padx=5, pady=5)
        ttk.Button(load_frame, text="📂 Open file...", command=self.load_file).pack(fill="x")
        self.lbl_file = ttk.Label(load_frame, text="No file loaded", foreground="gray", anchor="center")
        self.lbl_file.pack(fill="x", pady=2)

        res_frame = ttk.LabelFrame(parent, text="Identification Results", padding=5)
        res_frame.pack(fill="both", expand=True, padx=5, pady=5)

        instr_lbl = ttk.Label(
            res_frame,
            text="RIGHT-CLICK on the plot (or two-finger tap on Mac) to identify the band.",
            wraplength=280,
            foreground="blue"
        )
        instr_lbl.pack(fill="x", pady=5)

        self.res_text = scrolledtext.ScrolledText(res_frame, height=20, font=('Consolas', 9))
        self.res_text.pack(fill="both", expand=True)
        self.res_text.tag_config('bold', font=('Consolas', 9, 'bold'))
        self.res_text.tag_config('underline', underline=True)

    def create_plot_area(self, parent_frame):
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=110)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.ax.set_title("Load a file to begin...", color='gray')
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Absorbance / Transmittance")
        self.ax.grid(True, linestyle='--', alpha=0.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()

        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()

        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect('button_press_event', self.on_click_identify)

    def load_file(self):
        path = filedialog.askopenfilename()
        if not path:
            return

        df = load_spectrum_df(path)
        if df is None:
            messagebox.showerror("Error", "Failed to load file.")
            return

        self.current_spectrum = df
        self.current_filename = os.path.basename(path)
        self.lbl_file.config(text=self.current_filename, foreground="black")

        self.ax.clear()
        self.ax.plot(df['x'], df['y'], color='#2c3e50', linewidth=1.0)
        self.ax.set_title(f"Spectrum: {self.current_filename}")
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Absorbance / Transmittance")
        self.ax.grid(True, linestyle=':', alpha=0.6)
        self.ax.set_xlim(max(df['x']), min(df['x']))

        self.canvas.draw()
        self.res_text.delete(1.0, tk.END)
        self.res_text.insert(tk.END, "Ready. Right-click on a peak to inspect.\n")

    def on_click_identify(self, event):
        if event.button not in (2, 3) or event.inaxes != self.ax:
            return
        x_click = event.xdata
        if x_click is None:
            return

        [line.remove() for line in self.ax.lines if line.get_label() == 'marker']
        self.ax.axvline(x=x_click, color='red', linestyle='--', alpha=0.8, label='marker')
        self.canvas.draw()

        matches = []
        for (high, low, desc) in IR_BAND_DATABASE:
            mx, mn = max(high, low), min(high, low)
            if mn <= x_click <= mx:
                matches.append(f"• {desc}\n  (Range: {int(mx)}-{int(mn)} cm-1)")

        self.res_text.delete(1.0, tk.END)
        header = f"--- SELECTED: {x_click:.1f} cm-1 ---\n\n"
        self.res_text.insert(tk.END, header, 'bold')

        if matches:
            self.res_text.insert(tk.END, "Possible assignments:\n", 'underline')
            for m in matches:
                self.res_text.insert(tk.END, m + "\n")
        else:
            self.res_text.insert(tk.END, "No matches in reference database.\nThis may belong to the fingerprint region or noise.")


# ==============================================================================
# --- SMOL MODULE (Molar Spectra Calculator) ---
# ==============================================================================
class MolarCalcApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("Molar Spectra Calculator (SMOL)")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.file_list = []
        self.sample_widgets = {}
        self.file_prefix = tk.StringVar(value="SMOL_")
        self.molar_mass_var = tk.DoubleVar(value=0.0)

        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')

        self.setup_main_layout()

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_panel = ttk.Frame(self.main_pane)
        self.left_panel.pack_propagate(False)
        self.left_panel.config(width=300)
        self.main_pane.add(self.left_panel, weight=0)

        self.right_panel = ttk.Frame(self.main_pane, relief="sunken", borderwidth=1)
        self.main_pane.add(self.right_panel, weight=1)

        self.create_control_widgets(self.left_panel)
        self.create_plot_area(self.right_panel)

    def create_plot_area(self, parent_frame):
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=110)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.ax.set_title("Waiting for data...", color='gray')
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Molar Absorbance")
        self.ax.grid(True, linestyle='--', alpha=0.5)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.rs = RectangleSelector(
            self.ax, self.on_zoom_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords='pixels', interactive=False,
            props=dict(facecolor='blue', edgecolor='black', alpha=0.2, fill=True)
        )
        self.canvas.mpl_connect('button_press_event', self.on_right_click_reset)

    def on_zoom_select(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return
        self.ax.set_xlim(max(eclick.xdata, erelease.xdata), min(eclick.xdata, erelease.xdata))
        self.ax.set_ylim(min(eclick.ydata, erelease.ydata), max(eclick.ydata, erelease.ydata))
        self.canvas.draw()

    def on_right_click_reset(self, event):
        if event.button in (2, 3):
            self.ax.autoscale(enable=True, axis='both')
            left, right = self.ax.get_xlim()
            if left < right:
                self.ax.set_xlim(right, left)
            self.canvas.draw()

    def create_control_widgets(self, parent):
        ttk.Button(parent, text="⬅ Back to Main Menu", command=self.close_window).pack(fill="x", padx=5, pady=5)

        files_frame = ttk.LabelFrame(parent, text="1. Samples", padding=5)
        files_frame.pack(fill="both", expand=True, padx=5, pady=5)
        ttk.Button(files_frame, text="➕ Add files...", command=self.select_files).pack(fill="x")

        canvas_frame = ttk.Frame(files_frame)
        canvas_frame.pack(fill='both', expand=True, pady=5)
        cv = tk.Canvas(canvas_frame)
        sb = ttk.Scrollbar(canvas_frame, command=cv.yview)
        self.scroll_inner = ttk.Frame(cv)
        cv.create_window((0, 0), window=self.scroll_inner, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        self.scroll_inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        param_frame = ttk.LabelFrame(parent, text="2. Parameters", padding=5)
        param_frame.pack(fill="x", padx=5, pady=5)
        ttk.Label(param_frame, text="Molar mass [g/mol]:").pack(side="left", padx=2)
        ttk.Entry(param_frame, textvariable=self.molar_mass_var, width=10).pack(
            side="left", expand=True, fill="x", padx=2
        )

        action_frame = ttk.LabelFrame(parent, text="3. Execute", padding=5)
        action_frame.pack(fill="x", padx=5, pady=5)
        ttk.Label(action_frame, text="Prefix:").pack(side="left", padx=2)
        ttk.Entry(action_frame, textvariable=self.file_prefix).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(action_frame, text="CALCULATE & SAVE", command=self.run_calculation).pack(side="right")

        log_frame = ttk.LabelFrame(parent, text="Log", padding=3)
        log_frame.pack(fill="x", padx=5, pady=5)
        self.log_text = scrolledtext.ScrolledText(log_frame, height=6)
        self.log_text.pack(fill="both", expand=True)

    def select_files(self):
        paths = filedialog.askopenfilenames(title="Select spectra for molar calculation")
        if paths:
            for path in paths:
                if path not in self.file_list:
                    self.file_list.append(path)
                    self.add_sample_row(path)
            self.log(f"Added {len(paths)} files.")

    def add_sample_row(self, path):
        row_frame = ttk.LabelFrame(self.scroll_inner, text=os.path.basename(path))
        row_frame.pack(fill="x", pady=3, padx=3)

        inputs_frame = ttk.Frame(row_frame)
        inputs_frame.pack(fill='x', pady=2)
        inputs_frame.columnconfigure(1, weight=1)
        inputs_frame.columnconfigure(3, weight=1)

        ttk.Label(inputs_frame, text="Mass [g]:").grid(row=0, column=0, sticky='w')
        mass_entry = ttk.Entry(inputs_frame, width=8)
        mass_entry.grid(row=0, column=1, sticky='ew', padx=2)

        ttk.Label(inputs_frame, text="Density [g/mL]:").grid(row=0, column=2, sticky='w', padx=(5, 0))
        density_entry = ttk.Entry(inputs_frame, width=8)
        density_entry.grid(row=0, column=3, sticky='ew', padx=2)

        result_label = ttk.Label(row_frame, text="Result: -", foreground="blue")
        result_label.pack(fill='x', pady=2, padx=5)

        self.sample_widgets[path] = {
            'mass_entry': mass_entry,
            'density_entry': density_entry,
            'result_label': result_label
        }

    def update_plot(self, datasets):
        self.ax.clear()
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Molar Absorbance")
        self.ax.grid(True, linestyle=':', alpha=0.6)
        colors = plt.cm.viridis(np.linspace(0, 1, len(datasets)))

        for i, data in enumerate(datasets):
            self.ax.plot(data['x'], data['y_molar'], label=data['name'], color=colors[i], linewidth=1.0)

        self.ax.invert_xaxis()
        self.ax.legend(loc='upper right', frameon=True, fontsize=8)
        self.canvas.draw()

    def run_calculation(self):
        if not self.file_list:
            messagebox.showwarning("No files", "Please add spectrum files first.")
            return

        try:
            molar_mass = self.molar_mass_var.get()
            if molar_mass <= 0:
                messagebox.showerror("Input Error", "Molar mass must be a positive number.")
                return
        except tk.TclError:
            messagebox.showerror("Input Error", "Enter a valid molar mass value.")
            return

        save_dir = os.path.dirname(self.file_list[0])
        prefix = self.file_prefix.get()
        files_to_overwrite = [
            os.path.basename(p) for p in self.file_list
            if os.path.exists(os.path.join(save_dir, f"{prefix}{os.path.basename(p)}"))
        ]

        decision = None
        if files_to_overwrite:
            decision = messagebox.askyesnocancel(
                "Conflict",
                f"Files named:\n{', '.join(files_to_overwrite)}\nalready exist. Overwrite?"
            )
            if decision is None:
                self.log("Cancelled.")
                return

        self.log("Starting calculation...")
        plots_data = []
        processed_count = 0

        for path in self.file_list:
            try:
                widgets = self.sample_widgets[path]
                mass = float(widgets['mass_entry'].get().replace(',', '.'))
                density = float(widgets['density_entry'].get().replace(',', '.'))

                n_moles = mass / molar_mass
                if density == 0:
                    self.log(f"ERROR: Density for {os.path.basename(path)} cannot be zero!")
                    widgets['result_label'].config(text="Error: density = 0", foreground="red")
                    continue

                vol_ml = mass / density
                vol_l = vol_ml / 1000.0
                conc = n_moles / vol_l

                df = load_spectrum_df(path)
                if df is None:
                    self.log(f"ERROR: Could not read {os.path.basename(path)}")
                    continue

                if conc == 0:
                    self.log(f"ERROR: Calculated concentration for {os.path.basename(path)} is zero!")
                    widgets['result_label'].config(text="Error: conc = 0", foreground="red")
                    continue

                y_molar = df['y'] / conc

                out_path = os.path.join(save_dir, f"{prefix}{os.path.basename(path)}")
                if os.path.exists(out_path) and decision is False:
                    self.log(f"Skipped saving: {os.path.basename(path)}")
                    continue

                pd.DataFrame({'x': df['x'], 'y_molar': y_molar}).to_csv(
                    out_path, index=False, header=False, sep=';', decimal='.', float_format='%.6f'
                )

                widgets['result_label'].config(text=f"n={n_moles:.4f} mol, C={conc:.4f} M", foreground="green")
                plots_data.append({'name': os.path.basename(path), 'x': df['x'], 'y_molar': y_molar})
                self.log(f"OK: {os.path.basename(path)}")
                processed_count += 1

            except ValueError:
                self.log(f"ERROR: Invalid mass/density for {os.path.basename(path)}")
                self.sample_widgets[path]['result_label'].config(text="Error: invalid input", foreground="red")
            except ZeroDivisionError:
                self.log(f"ERROR: Division by zero for {os.path.basename(path)}.")
                self.sample_widgets[path]['result_label'].config(text="Error: division by zero", foreground="red")
            except Exception as e:
                self.log(f"Unexpected error for {os.path.basename(path)}: {e}")
                self.sample_widgets[path]['result_label'].config(text="Error", foreground="red")

        if plots_data:
            self.update_plot(plots_data)

        messagebox.showinfo("Done", f"Successfully processed and saved {processed_count} files.")


# ==============================================================================
# --- VIEW MODULE (Spectrum Viewer) ---
# ==============================================================================
class SpectrumViewerApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("FTIR Spectrum Viewer")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.spectra_data = {}
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')

        self.setup_main_layout()

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_panel = ttk.Frame(self.main_pane)
        self.left_panel.pack_propagate(False)
        self.left_panel.config(width=300)
        self.main_pane.add(self.left_panel, weight=0)

        self.right_panel = ttk.Frame(self.main_pane, relief="sunken", borderwidth=1)
        self.main_pane.add(self.right_panel, weight=1)

        self.create_control_widgets(self.left_panel)
        self.create_plot_area(self.right_panel)

    def create_control_widgets(self, parent):
        ttk.Button(parent, text="⬅ Back to Main Menu", command=self.close_window).pack(fill="x", padx=5, pady=5)

        files_frame = ttk.LabelFrame(parent, text="Files", padding=5)
        files_frame.pack(fill="both", expand=True, padx=5, pady=5)

        ttk.Button(files_frame, text="➕ Add spectra...", command=self.select_files).pack(fill="x", pady=2)

        list_frame = ttk.Frame(files_frame)
        list_frame.pack(fill='both', expand=True, pady=2)

        self.listbox = tk.Listbox(list_frame)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.listbox.yview)
        self.listbox.config(yscrollcommand=scrollbar.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        ttk.Button(files_frame, text="🗑️ Clear all", command=self.clear_all).pack(fill="x", pady=(5, 0))

    def create_plot_area(self, parent_frame):
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=110)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.ax.set_title("Select files to display", color='gray')
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Absorbance / Transmittance")
        self.ax.grid(True, linestyle='--', alpha=0.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.rs = RectangleSelector(
            self.ax, self.on_zoom_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords='pixels', interactive=False,
            props=dict(facecolor='blue', edgecolor='black', alpha=0.2, fill=True)
        )
        self.canvas.mpl_connect('button_press_event', self.on_right_click_reset)

    def on_zoom_select(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return
        self.ax.set_xlim(max(eclick.xdata, erelease.xdata), min(eclick.xdata, erelease.xdata))
        self.ax.set_ylim(min(eclick.ydata, erelease.ydata), max(eclick.ydata, erelease.ydata))
        self.canvas.draw()

    def on_right_click_reset(self, event):
        if event.button in (2, 3):
            self.ax.autoscale(enable=True, axis='both')
            left, right = self.ax.get_xlim()
            if left < right:
                self.ax.set_xlim(right, left)
            self.canvas.draw()

    def select_files(self):
        paths = filedialog.askopenfilenames(title="Select spectra to view")
        if not paths:
            return

        for path in paths:
            if path not in self.spectra_data:
                df = load_spectrum_df(path)
                if df is not None:
                    self.spectra_data[path] = df
                    self.listbox.insert(tk.END, os.path.basename(path))
                else:
                    messagebox.showwarning(
                        "Load Error",
                        f"Failed to load file:\n{os.path.basename(path)}"
                    )

        if self.spectra_data:
            self.update_plot()

    def update_plot(self):
        self.ax.clear()
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Absorbance / Transmittance")
        self.ax.grid(True, linestyle=':', alpha=0.6)

        colors = plt.cm.viridis(np.linspace(0, 1, max(1, len(self.spectra_data))))

        for i, (path, df) in enumerate(self.spectra_data.items()):
            self.ax.plot(df['x'], df['y'], label=os.path.basename(path), color=colors[i], linewidth=1.0)

        self.ax.invert_xaxis()
        if len(self.spectra_data) > 0:
            self.ax.set_title(f"Loaded {len(self.spectra_data)} spectra")
            if len(self.spectra_data) <= 15:
                self.ax.legend(loc='upper right', frameon=True, fontsize=8)
        else:
            self.ax.set_title("Select files to display", color='gray')

        self.canvas.draw()

    def clear_all(self):
        self.spectra_data.clear()
        self.listbox.delete(0, tk.END)
        self.update_plot()


# ==============================================================================
# --- COMP MODULE (Molar vs. Raw Spectrum Comparer) ---
# ==============================================================================
class SpectrumComparerApp:
    def __init__(self, root, on_close_callback=None):
        self.root = root
        self.on_close_callback = on_close_callback
        self.root.title("Spectrum Comparer (Molar vs. Raw)")
        _maximize_or_resize(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.molar_files = []
        self.normal_files = []
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')

        self.setup_main_layout()

    def close_window(self):
        self.root.destroy()
        if self.on_close_callback:
            self.on_close_callback()

    def setup_main_layout(self):
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.left_panel = ttk.Frame(self.main_pane)
        self.left_panel.pack_propagate(False)
        self.left_panel.config(width=350)
        self.main_pane.add(self.left_panel, weight=0)

        self.right_panel = ttk.Frame(self.main_pane, relief="sunken", borderwidth=1)
        self.main_pane.add(self.right_panel, weight=1)

        self.create_control_widgets(self.left_panel)
        self.create_plot_area(self.right_panel)

    def create_control_widgets(self, parent):
        ttk.Button(parent, text="⬅ Back to Main Menu", command=self.close_window).pack(fill="x", padx=5, pady=5)

        molar_frame = ttk.LabelFrame(parent, text="1. Molar Spectra", padding=5)
        molar_frame.pack(fill="x", padx=5, pady=5)
        ttk.Button(molar_frame, text="➕ Load molar spectra...", command=self.add_molar_files).pack(fill="x")
        self.molar_listbox = tk.Listbox(molar_frame, height=8)
        self.molar_listbox.pack(fill="x", pady=2)

        normal_frame = ttk.LabelFrame(parent, text="2. Raw Spectra", padding=5)
        normal_frame.pack(fill="x", padx=5, pady=5)
        ttk.Button(normal_frame, text="➕ Load raw spectra...", command=self.add_normal_files).pack(fill="x")
        self.normal_listbox = tk.Listbox(normal_frame, height=8)
        self.normal_listbox.pack(fill="x", pady=2)

        action_frame = ttk.LabelFrame(parent, text="3. Actions", padding=5)
        action_frame.pack(fill="x", padx=5, pady=5)
        ttk.Button(action_frame, text="COMPARE", command=self.run_comparison).pack(fill="x", pady=2)
        ttk.Button(action_frame, text="🗑️ Clear lists", command=self.clear_lists).pack(fill="x", pady=2)

    def create_plot_area(self, parent_frame):
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=110)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.ax.set_title("Load files and click 'COMPARE'", color='gray')
        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.grid(True, linestyle='--', alpha=0.5)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.rs = RectangleSelector(
            self.ax, self.on_zoom_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords='pixels', interactive=False,
            props=dict(facecolor='blue', edgecolor='black', alpha=0.2, fill=True)
        )
        self.canvas.mpl_connect('button_press_event', self.on_right_click_reset)

    def on_zoom_select(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return
        self.ax.set_xlim(max(eclick.xdata, erelease.xdata), min(eclick.xdata, erelease.xdata))
        self.ax.set_ylim(min(eclick.ydata, erelease.ydata), max(eclick.ydata, erelease.ydata))
        if hasattr(self, 'ax2'):
            y2_min, y2_max = self.ax2.get_ylim()
            y1_min_new, y1_max_new = self.ax.get_ylim()
            y1_min_orig, y1_max_orig = self.ax.get_ybound()
            denom = (y1_max_orig - y1_min_orig)
            if denom != 0:
                ratio = (y1_max_new - y1_min_new) / denom
                self.ax2.set_ylim(y2_min, y2_min + (y2_max - y2_min) * ratio)
        self.canvas.draw()

    def on_right_click_reset(self, event):
        if event.button in (2, 3):
            self.ax.autoscale(enable=True, axis='both')
            if hasattr(self, 'ax2'):
                self.ax2.autoscale(enable=True, axis='both')
            left, right = self.ax.get_xlim()
            if left < right:
                self.ax.set_xlim(right, left)
            self.canvas.draw()

    def add_molar_files(self):
        files = filedialog.askopenfilenames(title="Select molar spectra")
        if files:
            for f in files:
                self.molar_files.append(f)
                self.molar_listbox.insert(tk.END, os.path.basename(f))

    def add_normal_files(self):
        files = filedialog.askopenfilenames(title="Select raw spectra")
        if files:
            for f in files:
                self.normal_files.append(f)
                self.normal_listbox.insert(tk.END, os.path.basename(f))

    def clear_lists(self):
        self.molar_files.clear()
        self.normal_files.clear()
        self.molar_listbox.delete(0, tk.END)
        self.normal_listbox.delete(0, tk.END)
        self.ax.clear()
        if hasattr(self, 'ax2'):
            self.ax2.remove()
            delattr(self, 'ax2')
        self.ax.set_title("Load files and click 'COMPARE'", color='gray')
        self.canvas.draw()

    def run_comparison(self):
        if not self.molar_files or not self.normal_files:
            messagebox.showerror("Missing Data", "Please load files into both lists.")
            return
        if len(self.molar_files) != len(self.normal_files):
            messagebox.showerror("Mismatch", "Both lists must contain the same number of files.")
            return

        self.ax.clear()
        if hasattr(self, 'ax2'):
            self.ax2.remove()
            delattr(self, 'ax2')

        self.ax2 = self.ax.twinx()
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.molar_files)))

        self.ax.set_xlabel("Wavenumber ($cm^{-1}$)")
        self.ax.set_ylabel("Molar Absorbance", color='blue')
        self.ax2.set_ylabel("Absorbance", color='red')
        self.ax.tick_params(axis='y', labelcolor='blue')
        self.ax2.tick_params(axis='y', labelcolor='red')

        for i, (molar_path, normal_path) in enumerate(zip(self.molar_files, self.normal_files)):
            df_molar = load_spectrum_df(molar_path)
            df_normal = load_spectrum_df(normal_path)

            if df_molar is None or df_normal is None:
                continue

            label = os.path.basename(normal_path)
            self.ax.plot(df_molar['x'], df_molar['y'], label=f"{label} (molar)", color=colors[i], linewidth=1.2)
            self.ax2.plot(
                df_normal['x'], df_normal['y'],
                label=f"{label} (raw)", color=colors[i], linestyle='--', alpha=0.7
            )

        self.ax.invert_xaxis()
        lines, labels = self.ax.get_legend_handles_labels()
        lines2, labels2 = self.ax2.get_legend_handles_labels()
        self.ax.legend(lines + lines2, labels + labels2, loc='upper right', frameon=True, fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw()
