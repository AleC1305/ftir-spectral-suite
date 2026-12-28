import matplotlib
matplotlib.use('TkAgg')  # Required on macOS before importing pyplot

import tkinter as tk
from tkinter import ttk

try:
    from ttkthemes import ThemedTk
    HAS_TTKTHEMES = True
except ImportError:
    HAS_TTKTHEMES = False

from src.preprocessing_gui import (
    SolventSubApp,
    SpectrumCutterApp,
    BaselineCorrectionApp,
    BandIdentApp,
    MolarCalcApp,
    SpectrumViewerApp,
    SpectrumComparerApp,
)
from src.evolutionary_gui import SpectraEvoPro
from src.pub_studio_gui import SpectraPubStudio


class MainLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("Spectral Core & SpectraEvo Pro - Integrated FTIR Suite")
        self.root.geometry("1050x820")

        self.bg_color = "#f4f7f9"
        self.root.configure(bg=self.bg_color)

        style = ttk.Style()
        try:
            style.theme_use('arc')
        except tk.TclError:
            style.theme_use('clam')

        style.configure("Header.TFrame", background="#2c3e50")
        style.configure("Header.TLabel", background="#2c3e50", foreground="white", font=("Segoe UI", 26, "bold"))
        style.configure("Card.TButton", font=("Segoe UI", 11, "bold"), padding=14)
        style.configure("Sub.TLabel", background=self.bg_color, font=("Segoe UI", 10, "italic"), foreground="#5d6d7e")
        style.configure("Group.TLabel", background=self.bg_color, font=("Segoe UI", 13, "bold"), foreground="#2c3e50")

        # --- HEADER ---
        header = ttk.Frame(root, style="Header.TFrame", height=120)
        header.pack(fill="x")
        ttk.Label(header, text="FTIR SPECTRAL SUITE 🧪", style="Header.TLabel").pack(pady=30)

        # --- MAIN GRID CONTAINER ---
        container = ttk.Frame(root, padding=35)
        container.pack(fill="both", expand=True)

        # SECTION 1: PREPROCESSING
        ttk.Label(container, text="📊 DATA PREPROCESSING", style="Group.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 15)
        )
        self.add_dashboard_button(container, "💧 Solvent Sub (WOW)", "H₂O / D₂O subtraction", self.launch_wow, 1, 0)
        self.add_dashboard_button(container, "✂️ Range Cutter (CUT)", "Crop wavenumber ranges", self.launch_cut, 1, 1)
        self.add_dashboard_button(container, "📏 Baseline ALS (BASE)", "ALS baseline correction", self.launch_base, 1, 2)

        # SECTION 2: CHEMICAL & QUANTITATIVE ANALYSIS
        ttk.Label(container, text="🧬 CHEMICAL & QUANTITATIVE ANALYSIS", style="Group.TLabel").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(30, 15)
        )
        self.add_dashboard_button(container, "🧪 Molar Calc (SMOL)", "Molar absorbance spectra", self.launch_smol, 3, 0)
        self.add_dashboard_button(container, "🔎 Band Ident (IDENT)", "IR band assignment", self.launch_ident, 3, 1)
        self.add_dashboard_button(container, "⚖️ Comparer (COMP)", "Molar vs. raw comparison", self.launch_comp, 3, 2)

        # SECTION 3: MULTIVARIATE / EVOLUTIONARY & PUBLICATION TOOLS
        ttk.Label(container, text="📈 EVOLUTIONARY CHEMOMETRICS & PUBLICATION TOOLS", style="Group.TLabel").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(30, 15)
        )
        self.add_dashboard_button(
            container,
            "🚀 SpectraEvo Pro",
            "PCA, K-Means, WFA, EFA, MCR-ALS & 2D-COS",
            self.launch_evo,
            5, 0
        )
        self.add_dashboard_button(
            container,
            "📰 SpectraPub Studio",
            "Publication figures (ACS, RSC, Elsevier, Nature)",
            self.launch_pub_studio,
            5, 1
        )
        self.add_dashboard_button(container, "🖼️ Viewer (VIEW)", "Quick multi-file preview", self.launch_view, 5, 2)

        # --- FOOTER ---
        footer = ttk.Label(
            root,
            text="Integrated FTIR Suite v1.0 | Aleksander Cyckowski | ORCID: 0009-0003-3473-3181",
            style="Sub.TLabel"
        )
        footer.pack(side="bottom", pady=15)

    def add_dashboard_button(self, parent, title, desc, command, row, col, colspan=1):
        frame = ttk.Frame(parent, padding=8)
        frame.grid(row=row, column=col, columnspan=colspan, sticky="nsew", padx=12, pady=5)

        btn = ttk.Button(frame, text=title, style="Card.TButton", command=command)
        btn.pack(fill="x")

        lbl = ttk.Label(frame, text=desc, style="Sub.TLabel")
        lbl.pack(pady=(5, 0))

        parent.grid_columnconfigure(col, weight=1)

    def open_module(self, app_class):
        self.root.withdraw()
        new_window = tk.Toplevel(self.root)
        app_class(new_window, on_close_callback=self.root.deiconify)

    def launch_wow(self):
        self.open_module(SolventSubApp)

    def launch_cut(self):
        self.open_module(SpectrumCutterApp)

    def launch_base(self):
        self.open_module(BaselineCorrectionApp)

    def launch_smol(self):
        self.open_module(MolarCalcApp)

    def launch_ident(self):
        self.open_module(BandIdentApp)

    def launch_comp(self):
        self.open_module(SpectrumComparerApp)

    def launch_view(self):
        self.open_module(SpectrumViewerApp)

    def launch_evo(self):
        self.open_module(SpectraEvoPro)

    def launch_pub_studio(self):
        self.open_module(SpectraPubStudio)


if __name__ == "__main__":
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    if HAS_TTKTHEMES:
        root = ThemedTk(theme="arc")
    else:
        root = tk.Tk()

    app = MainLauncher(root)
    root.mainloop()
