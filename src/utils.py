import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

# ==============================================================================
# --- PHYSICAL CONSTANTS & KNOWLEDGE BASE ---
# ==============================================================================
H2O_MOLAR_MASS = 18.02
H2O_DENSITY = 997.0       # g/L at 25°C
D2O_MOLAR_MASS = 20.03
D2O_DENSITY = 1104.4      # g/L at 25°C
REF_TEMPERATURE = "25°C"

# IR band reference database: (Max wavenumber, Min wavenumber, Description)
IR_BAND_DATABASE = [
    (3700, 3200, "O-H stretching (Alcohols, Phenols) - s, br; free O-H ~3600 cm-1 (sh)"),
    (3500, 3300, "N-H stretching (Amines, Amides) - m; primary: 2 bands, secondary: 1 band"),
    (3300, 2500, "O-H stretching (Carboxylic acids) - s, very broad (usually overlaps C-H)"),
    (3100, 3000, "C-H stretching (sp2 - Alkenes, Aromatics) - m to w, >3000 cm-1"),
    (3000, 2840, "C-H stretching (sp3 - Alkanes) - s, <3000 cm-1 (asymmetric & symmetric CH2, CH3)"),
    (2850, 2700, "C-H stretching (Aldehydes) - m, often Fermi doublet ~2820 and ~2720 cm-1"),
    (2600, 2550, "S-H stretching (Thiols / Mercaptans) - w, sh"),
    (2300, 2200, "O=C=O (Carbon dioxide) - atmospheric interference, sharp doublet"),
    (2260, 2210, "C≡N stretching (Nitriles) - m to w, sh"),
    (2260, 2100, "C≡C stretching (Alkynes) - m to w, sh (weak or absent in symmetric alkynes)"),
    (1870, 1800, "C=O stretching (Acid anhydrides) - s, two bands (sym. & asym.)"),
    (1815, 1785, "C=O stretching (Acid chlorides) - s"),
    (1750, 1735, "C=O stretching (Saturated aliphatic esters) - s"),
    (1730, 1715, "C=O stretching (alpha,beta-unsaturated / aromatic esters) - s"),
    (1725, 1705, "C=O stretching (Saturated aliphatic aldehydes) - s"),
    (1715, 1680, "C=O stretching (Saturated aliphatic ketones) - s"),
    (1710, 1685, "C=O stretching (Carboxylic acids, dimer) - s"),
    (1690, 1630, "C=O stretching (Amides - Amide I band) - s"),
    (1680, 1620, "C=C stretching (Alkenes) - m to w, v"),
    (1650, 1580, "N-H bending (Primary amines) - m, br"),
    (1600, 1450, "C=C stretching (Aromatic ring) - m to w, typically 2-3 sharp bands"),
    (1570, 1515, "NO2 asymmetric stretching (Nitro compounds) - s"),
    (1550, 1480, "N-H bending (Secondary amides - Amide II band) - m, br"),
    (1475, 1430, "C-H asymmetric bending (Alkanes, -CH3) - m"),
    (1465, 1450, "C-H scissoring bending (Alkanes, -CH2-) - m"),
    (1390, 1370, "C-H symmetric 'umbrella' bending (Alkanes, -CH3) - m, often doublet for gem-dimethyl"),
    (1380, 1340, "NO2 symmetric stretching (Nitro compounds) - s"),
    (1320, 1000, "C-N stretching (Amines) - m to w"),
    (1300, 1000, "C-O stretching (Alcohols, Esters, Ethers, Acids) - s, very intense"),
    (1250, 1020, "C-O stretching (Esters) - two bands, asym. & sym."),
    (1150, 1085, "C-O stretching (Tertiary alcohols) - s"),
    (1125, 1085, "C-O stretching (Secondary alcohols) - s"),
    (1085, 1050, "C-O stretching (Primary alcohols) - s"),
    (1150, 1070, "C-O-C asymmetric stretching (Ethers) - s"),
    (1300, 1150, "S=O stretching (Sulfoxides, Sulfones, Sulfates, Sulfonamides) - s"),
    (1000, 650, "C-H out-of-plane ('oop') bending (Aromatics) - s, diagnostic for substitution pattern"),
    (995, 985, "C-H 'oop' bending (Vinyl alkene, R-CH=CH2) - s, two bands"),
    (970, 960, "C-H 'oop' bending (trans-Alkene, R-CH=CH-R') - s"),
    (730, 675, "C-H 'oop' bending (cis-Alkene, R-CH=CH-R') - m, br"),
    (800, 600, "C-Cl stretching (Organochlorine compounds) - s"),
    (700, 500, "C-Br stretching (Organobromine compounds) - s"),
    (600, 500, "C-I stretching (Organoiodine compounds) - s"),
]


# ==============================================================================
# --- MATHEMATICAL ALGORITHMS (ALS) ---
# ==============================================================================
def baseline_als(y, lam, p=0.001, niter=10):
    """Asymmetric Least Squares (ALS) baseline estimation."""
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


# ==============================================================================
# --- SPECTRUM FILE LOADER ---
# ==============================================================================
def load_spectrum_df(filepath):
    """
    Loads a 2-column spectrum file (CSV, TXT, DPT) while automatically detecting
    headers and European (';', ',') vs International (',', '.') vs whitespace formats.
    """
    df = None
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            first_line = f.readline()
            has_header = any(c.isalpha() for c in first_line)
        header_arg = 0 if has_header else None

        # Attempt 1: European format (sep=';', decimal=',')
        try:
            df_attempt = pd.read_csv(
                filepath, sep=';', decimal=',', header=header_arg,
                engine='python', encoding='utf-8-sig',
                on_bad_lines='skip', skipinitialspace=True
            )
            if len(df_attempt.columns) >= 2:
                for col in df_attempt.columns[:2]:
                    if df_attempt[col].dtype == 'object':
                        df_attempt[col] = (
                            df_attempt[col].astype(str)
                            .str.replace(',', '.', regex=False)
                            .str.replace(r'[^\d.-]', '', regex=True)
                        )
                        df_attempt[col] = pd.to_numeric(df_attempt[col], errors='coerce')

                valid_vals = df_attempt.iloc[:, 0].dropna()
                if not valid_vals.empty and pd.api.types.is_numeric_dtype(valid_vals):
                    df = df_attempt
        except Exception:
            pass

        # Attempt 2: International format (sep=',', decimal='.')
        if df is None:
            try:
                df_attempt = pd.read_csv(
                    filepath, sep=',', decimal='.', header=header_arg,
                    engine='python', encoding='utf-8-sig',
                    on_bad_lines='skip', skipinitialspace=True
                )
                if len(df_attempt.columns) >= 2 and pd.api.types.is_numeric_dtype(df_attempt.iloc[:, 0].dropna()):
                    df = df_attempt
            except Exception:
                pass

        # Attempt 3: Whitespace / Tab separated (sep='\s+', decimal='.')
        if df is None:
            try:
                df_attempt = pd.read_csv(
                    filepath, sep=r'\s+', decimal='.', header=header_arg,
                    engine='python', encoding='utf-8-sig',
                    on_bad_lines='skip', skipinitialspace=True
                )
                if len(df_attempt.columns) >= 2 and pd.api.types.is_numeric_dtype(df_attempt.iloc[:, 0].dropna()):
                    df = df_attempt
            except Exception:
                pass

        if df is None:
            return None

        df = df.iloc[:, [0, 1]].copy()
        df.columns = ['x', 'y']
        df['x'] = pd.to_numeric(df['x'], errors='coerce')
        df['y'] = pd.to_numeric(df['y'], errors='coerce')
        df.dropna(inplace=True)

        return df if not df.empty else None

    except Exception:
        return None
