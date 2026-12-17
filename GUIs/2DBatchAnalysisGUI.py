"""Batch analysis of a series of 2D THz scans (thz2d acquisition program): temperature, field or polarization
dependence (or any other parameter), in one GUI.

Run with:  streamlit run 2DBatchAnalysisGUI.py   (from the GUIs folder)

The scans are chosen and loaded in the sidebar, with the dependence and the parameter of each scan (read from the
file names when possible, editable). Every scan is processed exactly as in 2DAnalysisGUI.py, with the same settings
(analysis_config.json in the data folder is shared by both GUIs). Everything updates live. Tabs:
 1. Overview            processing settings, summary of every scan, maps of one scan, grid of 2D spectra
 2. Cross Sections      one cut of the 2D spectrum for every scan, cut-vs-parameter map, band values and their trend
 3. Peak Fits           the same line-shape fit on a curve of every scan (2D cut, projection, NL spectrum,
                        filtered spectrum, linear absorption): centres, widths, amplitudes, areas
 4. Filter Dynamics     the Gaussian-filtered signal of every scan against τ, decay fits for every scan
 5. Linear THz-TDS      absorption (or reflection) of pulses A and B of every scan against a reference
 6. Compare Parameters  every fitted / extracted quantity against the parameter (and against each other), trend fits
 7. Report & Export
"""

import os
import re
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # gui2d_common.py sits next to this file
import gui2d_common as C                                            # noqa: E402
from gui2d_common import W, put, ss, memo, rerun_with, ensure_option, base_layout, heatmap   # noqa: E402
from mcgillthz import twodim_fits as tf                             # noqa: E402
from mcgillthz.fft_utils import do_fft                              # noqa: E402
from mcgillthz.tds_analysis import get_T_tds                        # noqa: E402

st.set_page_config(page_title="2D THz Batch Analysis", layout="wide")
st.title("2D THz Batch Analysis")
st.markdown("""
    <style>
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div { margin-top: -0.4rem; }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap: 0.4rem !important; }
    </style>
    """, unsafe_allow_html=True)

MODES = ['Temperature', 'Field', 'Polarization', 'Other']
MODE_UNITS = {'Temperature': 'K', 'Polarization': '°'}
FIELD_X = ['Field A (%)', 'Field B (%)', 'A·B / 100 (%)']
PF_SOURCES = ['2D cross section (Tab 2)', 'Projection on ν_t', 'Projection on ν_τ', 'NL spectrum at τ',
              'Filtered spectrum at τ', 'Linear absorption, pulse A', 'Linear absorption, pulse B']

# ==========================================
# DEFAULTS
# ==========================================
IMPORT_DEFAULTS = {'imp_folder': '', 'b_scans': [], 'zero_reference': 'AB max', 'time_convention': 'steady',
                   'b_mode': 'Temperature', 'b_other_name': 'Parameter', 'b_other_unit': '', 'b_field_x': FIELD_X[1]}
# processing (same keys as 2DAnalysisGUI)
PROC_DEFAULTS = {
    'view_background': False, 'view_leak': False, 'still_bg_apply': False,
    'still_t_min': 8.0, 'still_t_max': 10.0, 'still_tau_min': 4.0, 'still_tau_max': 5.0,
    'fft_window_type': 'hann', 'fft_tukey_alpha': 0.5, 'fft_min_time': -10.0, 'fft_max_time': 10.0, 'fft_pad_p2': 2,
    'win_w_type': 'tukey', 'win_tukey_alpha': 0.5, 'win_min_time': -5.0, 'win_max_time': 10.0,
    'win_min_tau': -5.0, 'win_max_tau': 5.0, 'win_flat_tau_start': -4.0, 'win_flat_tau_end': 4.0,
    'win_sub_baseline': False, 'win_t_base_min': -9.0, 'win_t_base_max': -8.0,
    'fft2d_Nt': 1024, 'fft2d_Ntau': 512, 'f5_norm': 'None', 'fft2d_norm_floor': 2.0, 'f5_xmax': 3.0, 'f5_ymax': 3.0,
    'gauss_center_t': 1.0, 'gauss_center_tau': 1.0, 'gauss_fwhm_t': 0.3, 'gauss_fwhm_tau': 0.3,
    't7_fft_win': 'hann', 't7_tukey_alpha': 0.5, 't7_fft_min_t': -5.0, 't7_fft_max_t': 10.0, 't7_fft_pad': 2,
    'g_norm': 'None', 'pk_min_f': 0.15,
}
BATCH_DEFAULTS = {
    'b_cmap': 'viridis', 'b_view': None, 'b_grid_part': 'Amplitude', 'b_grid_same': False,
    # cross sections
    'b_cs_type': C.LINE_TYPES[0], 'b_cs_m': 1.0, 'b_cs_b': 0.0, 'b_cs_c': 1.0, 'b_cs_part': 'Amplitude',
    'b_cs_xaxis': C.CUT_X[0], 'b_cs_offset': 0.0, 'b_cs_norm': False, 'b_band_method': 'Maximum', 'b_band_c': 1.0,
    'b_band_w': 0.2,
    # peak fits
    'b_pf_source': PF_SOURCES[0], 'b_pf_tau': 0.0, 'b_pf_shape': 'Lorentzian', 'b_pf_n': 1, 'b_pf_base': 'Constant',
    'b_pf_sign': 'Positive', 'b_pf_xmin': 0.3, 'b_pf_xmax': 2.5, 'b_pf_chain': False, 'b_pf_view': None,
    # dynamics
    'b_g_track': False, 'b_g_source': 'Kinetics at ν_t', 'b_g_freq': 1.0, 'b_g_band': 0.05, 'b_g_part': 'Amplitude',
    'b_g_tmin': -5.0, 'b_g_tmax': 10.0, 'b_g_model': 'Mono-exponential', 'b_g_auto_start': True, 'b_g_start': 0.0,
    'b_g_end': 5.0, 'b_g_fixc': False, 'b_g_view': None, 'b_g_norm_curves': False,
    # linear THz-TDS
    'b_ref': 'None', 'b_tds_tau': 0.0, 'b_tds_refl': False, 'b_tds_fit_range': [0.3, 1.0], 'b_tds_fmax': 3.0,
    'b_tds_ch': 'B',
    # compare
    'b_cmp_q': [], 'b_cmp_norm': False, 'b_cmp_x2': None, 'b_cmp_y2': None, 'b_cmp_trend_q': None, 'b_cmp_polar': False,
}
ANALYSIS_DEFAULTS = {**PROC_DEFAULTS, **BATCH_DEFAULTS}
DEFAULTS = {**IMPORT_DEFAULTS, **ANALYSIS_DEFAULTS}
CONFIG_KEYS = list(ANALYSIS_DEFAULTS) + ['zero_reference', 'time_convention', 'b_mode', 'b_other_name',
                                         'b_other_unit', 'b_field_x']
SESSION = {'bscans': {}, 'b_loaded': [], 'loaded_folder': None, 'data_version': 0, 'import_msgs': [],
           'b_table': [], 'b_ver': 0}
for _k, _v in SESSION.items():
    if _k not in ss:
        ss[_k] = _v

C.begin_run(DEFAULTS)


def coerce(k, v):
    d = DEFAULTS.get(k)
    try:
        if isinstance(d, bool):
            return bool(v)
        if isinstance(d, int):
            return int(v)
        if isinstance(d, float):
            return float(v)
        if isinstance(d, list):
            return list(v) if isinstance(v, (list, tuple)) else d
    except (TypeError, ValueError):
        return d
    return v


# ==========================================
# PARAMETERS FROM FILE NAMES
# ==========================================
def _num(s):
    return float(s.replace('p', '.'))


def guess_value(name, mode):
    """The parameter of a scan read from its name (None when not found)."""
    if mode == 'Temperature':
        m = re.findall(r'(\d+(?:[.p]\d+)?)\s*K(?![a-zA-Z])', name)
        return _num(m[-1]) if m else None
    if mode == 'Polarization':
        m = re.findall(r'(-?\d+(?:[.p]\d+)?)\s*(?:deg|°|degrees)', name, re.I) or \
            re.findall(r'(?:pol|angle|theta|hwp|ang)[_=\-\s]?(-?\d+(?:[.p]\d+)?)', name, re.I)
        return _num(m[-1]) if m else None
    if mode == 'Other':
        m = re.findall(r'(-?\d+(?:\.\d+)?)', name)
        return float(m[-1]) if m else None
    return None


def guess_field(name, ch):
    """Field of pulse A or B in % of the full field, from names like ..._A50_B100_... or ...A50pct... (None if absent)."""
    m = re.findall(rf'(?:^|[_\-\s]){ch}[_=\-]?(\d+(?:[.p]\d+)?)\s*(?:%|pct|percent)?(?=$|[_\-\s])', name, re.I)
    return _num(m[-1]) if m else None


def build_table(names, mode, old):
    """Rows of the parameter table, keeping the values already in `old` for the same scans."""
    prev = {r['Scan']: r for r in (old or [])}
    rows = []
    for n in names:
        r = dict(prev.get(n, {}))
        r['Scan'] = n
        r.setdefault('Use', True)
        if mode == 'Field':
            if r.get('Field A (%)') is None:
                r['Field A (%)'] = guess_field(n, 'A') or 100.0
            if r.get('Field B (%)') is None:
                r['Field B (%)'] = guess_field(n, 'B') or 100.0
        key = f"{mode}"
        if r.get(key) is None and mode != 'Field':
            v = guess_value(n, mode)
            r[key] = v if v is not None else (0.0 if mode == 'Polarization' else np.nan)
        rows.append(r)
    return rows


def param_label():
    if ss.b_mode == 'Field':
        return ss.b_field_x
    if ss.b_mode == 'Other':
        return f"{ss.b_other_name}" + (f" ({ss.b_other_unit})" if ss.b_other_unit else "")
    return f"{ss.b_mode} ({MODE_UNITS[ss.b_mode]})"


def param_of(row):
    if ss.b_mode == 'Field':
        a, b = float(row.get('Field A (%)') or np.nan), float(row.get('Field B (%)') or np.nan)
        return {FIELD_X[0]: a, FIELD_X[1]: b, FIELD_X[2]: a * b / 100.0}[ss.b_field_x]
    v = row.get(ss.b_mode)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def fmt_param(v):
    unit = {'Temperature': ' K', 'Polarization': '°', 'Field': ' %'}.get(ss.b_mode, f" {ss.b_other_unit}".rstrip())
    return f"{v:g}{unit}" if np.isfinite(v) else "?"


# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.header("1. Data")
c1, c2 = st.sidebar.columns([1, 3])
if c1.button("📁", help="Browse for the data folder", width="stretch"):
    chosen = C.select_folder()
    if chosen:
        rerun_with({'imp_folder': chosen})
W(c2.text_input, "Data folder", key='imp_folder', label_visibility="collapsed", placeholder="Path to the data folder")
folder = ss.imp_folder.strip()
scans, n_old = C.list_scans(folder) if folder and os.path.isdir(folder) else ([], 0)
if folder and not os.path.isdir(folder):
    st.sidebar.error("Folder not found.")
elif folder and not scans:
    st.sidebar.warning("No 2D scans of the acquisition program here."
                       + (f" {n_old} set(s) of old LabVIEW data: use the legacy batch GUI." if n_old else ""))
W(st.sidebar.radio, "Dependence", MODES, key='b_mode', horizontal=True,
  help="What changes from scan to scan. The value of each scan is read from its file name when possible "
       "(e.g. 10K, 7.5K, A50_B100, 45deg) and can be edited in the table.")
if ss.b_mode == 'Other':
    c1, c2 = st.sidebar.columns([2, 1])
    W(c1.text_input, "Parameter name", key='b_other_name')
    W(c2.text_input, "Unit", key='b_other_unit')
if ss.b_mode == 'Field':
    W(st.sidebar.radio, "x axis", FIELD_X, key='b_field_x', horizontal=True,
      help="The field of pulse A, of pulse B, or their product (for a χ(3) signal ∝ E_A²E_B or E_A·E_B, the "
           "trend fits find the power law).")
if scans:
    preferred = C.preferred_scans(scans)
    put('b_scans', [n for n in (ss.b_scans or []) if n in scans] or preferred)
    W(st.sidebar.multiselect, "Scans", scans, key='b_scans',
      help="By default one file set per scan (export of the average > export > average > first repetition).")
    if n_old:
        st.sidebar.caption(f"{n_old} set(s) of old LabVIEW data are not listed (legacy GUIs).")
    if ss.b_table is None or [r['Scan'] for r in ss.b_table] != list(ss.b_scans) or \
            (ss.b_mode == 'Field') != any('Field A (%)' in r for r in ss.b_table) or \
            (ss.b_mode != 'Field' and any(ss.b_mode not in r for r in ss.b_table)):
        ss.b_table = build_table(ss.b_scans, ss.b_mode, ss.b_table)
        ss.b_ver += 1
    cols = ['Use', 'Scan'] + (['Field A (%)', 'Field B (%)'] if ss.b_mode == 'Field' else [ss.b_mode])
    ed = st.sidebar.data_editor(pd.DataFrame(ss.b_table)[cols], key=f"b_table_ed_{ss.b_ver}", hide_index=True,
                                width="stretch", disabled=['Scan'],
                                column_config={'Use': st.column_config.CheckboxColumn("✓", width=30),
                                               'Scan': st.column_config.TextColumn(width=150),
                                               **{k: st.column_config.NumberColumn(k.replace(' (%)', ' %').replace(
                                                   'Temperature', 'T (K)').replace('Polarization', 'θ (°)'),
                                                   width=70, format="%g") for k in cols[2:]}})
    live = ed.to_dict('records')
    for r, full in zip(live, ss.b_table):
        full.update(r)
    c1, c2 = st.sidebar.columns(2)
    W(c1.selectbox, "Time zeros", ['AB max', 'header'], key='zero_reference')
    W(c2.selectbox, "Convention", ['steady', 'moving'], key='time_convention',
      format_func=lambda v: {'steady': 'Steady NL', 'moving': 'Moving NL'}[v])
if st.sidebar.button("📥 Load scans", type="primary", width="stretch", disabled=not (scans and ss.b_scans)):
    loaded, errs = {}, []
    bar = st.sidebar.progress(0.0, text="Loading…")
    cfg_import = {'zero_reference': ss.zero_reference, 'time_convention': ss.time_convention}
    for i, n in enumerate(ss.b_scans):
        try:
            loaded[n] = C.load_thz2d_scan(os.path.join(folder, n), cfg_import)
        except Exception as e:      # noqa: BLE001
            errs.append(f"{n}: {type(e).__name__}: {e}")
        bar.progress((i + 1) / len(ss.b_scans), text=f"Loaded {n}")
    if loaded:
        ss.bscans = loaded
        ss.b_loaded = list(loaded)
        ss.loaded_folder = folder
        ss.data_version += 1
        C.clear_memo()
        first = loaded[list(loaded)[0]]
        t = first.NL['time'].values.astype(float)
        taus = np.asarray(first.NL.columns[1:].astype(float))
        lab_t, lab_tau = first.lab_time_range, first.lab_tau_range
        span = float(np.ptp(taus))
        pending = {'still_t_min': round(max(lab_t[0], lab_t[1] - 2.0), 3), 'still_t_max': round(lab_t[1], 3),
                   'still_tau_min': round(max(lab_tau[0], lab_tau[1] - 1.0), 3), 'still_tau_max': round(lab_tau[1], 3),
                   'fft_min_time': float(t.min()), 'fft_max_time': float(t.max()),
                   'win_min_time': float(t.min()), 'win_max_time': float(t.max()),
                   'win_min_tau': float(taus.min()), 'win_max_tau': float(taus.max()),
                   'win_flat_tau_start': round(float(taus.min()) + 0.1 * span, 3),
                   'win_flat_tau_end': round(float(taus.max()) - 0.1 * span, 3),
                   'win_t_base_min': float(t.min()), 'win_t_base_max': round(float(t.min()) + 1.0, 3),
                   't7_fft_min_t': float(t.min()), 't7_fft_max_t': float(t.max()),
                   'b_g_tmin': float(t.min()), 'b_g_tmax': float(t.max()), 'b_g_end': float(taus.max())}
        msgs = []
        cfg = C.load_config_file(folder)
        if cfg:
            vals, note = C.apply_config(cfg, CONFIG_KEYS, first.time_convention)
            vals = {k: coerce(k, v) for k, v in vals.items() if k in ANALYSIS_DEFAULTS}
            pending.update(vals)
            msgs.append(f"Loaded {len(vals)} parameters from `{C.CONFIG_NAME}` (shared with 2DAnalysisGUI).")
            if note:
                msgs.append(note)
        ss.import_msgs = msgs + [f"Not loaded: {e}" for e in errs]
        rerun_with(pending)
    else:
        st.sidebar.error("No scan could be loaded:\n\n" + "\n\n".join(errs))

if ss.bscans:
    st.sidebar.success(f"**{len(ss.bscans)} scans loaded** from `{os.path.basename(str(ss.loaded_folder).rstrip(os.sep))}`")
    if set(ss.b_loaded) != set(ss.b_scans or []):
        st.sidebar.warning("The scan selection changed: press **Load scans** to load it.")
    for m in ss.import_msgs:
        st.sidebar.info(m)

st.sidebar.divider()
st.sidebar.header("2. Configuration")
c1, c2 = st.sidebar.columns(2)
cfg_folder = ss.loaded_folder or folder
if c1.button("💾 Save Config", width="stretch", disabled=not cfg_folder):
    try:
        C.save_config_file(cfg_folder, {k: ss[k] for k in CONFIG_KEYS})
        st.sidebar.success(f"Saved `{C.CONFIG_NAME}`.")
    except Exception as e:      # noqa: BLE001
        st.sidebar.error(f"Failed to save config: {e}")
if c2.button("📂 Load Config", width="stretch", disabled=not cfg_folder):
    try:
        cfg = C.load_config_file(cfg_folder)
        if cfg is None:
            st.sidebar.warning(f"No `{C.CONFIG_NAME}` in the data folder.")
        else:
            conv = next(iter(ss.bscans.values())).time_convention if ss.bscans else ss.time_convention
            vals, note = C.apply_config(cfg, CONFIG_KEYS, conv)
            vals = {k: coerce(k, v) for k, v in vals.items() if k in ANALYSIS_DEFAULTS or k in ('b_mode', 'b_field_x',
                                                                                             'b_other_name', 'b_other_unit')}
            ss.import_msgs = [f"Loaded {len(vals)} parameters from `{C.CONFIG_NAME}`."] + ([note] if note else [])
            rerun_with(vals)
    except Exception as e:      # noqa: BLE001
        st.sidebar.error(f"Failed to load config: {e}")


# ==========================================
# SCANS IN USE, ORDERED BY THE PARAMETER
# ==========================================
rows_by_scan = {r['Scan']: r for r in ss.b_table}
USED = []
for n in ss.b_loaded:
    r = rows_by_scan.get(n)
    if n in ss.bscans and (r is None or r.get('Use', True)):
        USED.append((n, param_of(r) if r else np.nan))
USED.sort(key=lambda p: (np.isnan(p[1]), p[1]))
NAMES = [n for n, _ in USED]
XV = np.array([v for _, v in USED], float)
XL = param_label()
if NAMES:
    COL = dict(zip(NAMES, C.value_colors(np.nan_to_num(XV, nan=np.nanmin(XV) if np.isfinite(XV).any() else 0.0),
                                         ss.b_cmap) if np.isfinite(XV).any() else C.sequence_colors(len(NAMES), ss.b_cmap)))
LBL = {n: f"{fmt_param(v)} · {n}" for n, v in USED}
XOF = dict(USED)


# ==========================================
# PROCESSING (per scan, cached)
# ==========================================
def keys_nl():
    return [ss.data_version, ss.view_background, ss.view_leak, ss.still_bg_apply, ss.still_t_min, ss.still_t_max,
            ss.still_tau_min, ss.still_tau_max]


def keys_win():
    return keys_nl() + [ss[k] for k in ('win_w_type', 'win_tukey_alpha', 'win_min_time', 'win_max_time', 'win_min_tau',
                                        'win_max_tau', 'win_flat_tau_start', 'win_flat_tau_end', 'win_sub_baseline',
                                        'win_t_base_min', 'win_t_base_max')]


def keys_fft():
    return keys_win() + [ss.fft2d_Nt, ss.fft2d_Ntau]


def get_nl(n):
    r, e = memo(f'b_nl_{n}', keys_nl(), lambda: C.compute_nl(ss.bscans[n], ss))
    return r['nl'] if r else ss.bscans[n].NL


def get_fft(n):
    """Windowed NL, 2D FFT and the normalized 2D spectrum of scan n."""
    scan = ss.bscans[n]

    def run():
        win = C.compute_windowed(get_nl(n), ss)
        F = C.compute_fft2d(win, scan, ss)
        spectra = {ch: C.pulse_spectrum(scan, ch, ss) for ch in ('A', 'B')}
        F['Zn'] = C.normalize(F['ft'], ss.f5_norm, spectra, F['freq_t'], float(ss.fft2d_norm_floor))
        F['win'] = win
        return F
    F, e = memo(f'b_fft_{n}', keys_fft() + [ss.f5_norm, ss.fft2d_norm_floor], run)
    if e:
        st.error(f"{n}: {e}")
    return F


def filter_centre(n):
    """Filter centre of scan n: the common one, or (tracking) the largest amplitude within ± FWHM of it."""
    ct, ctau = float(ss.gauss_center_t), float(ss.gauss_center_tau)
    if not ss.b_g_track:
        return ct, ctau
    F = get_fft(n)
    if F is None:
        return ct, ctau
    ft, ftau = F['freq_t'], F['freq_tau']
    mt = np.abs(ft - ct) <= ss.gauss_fwhm_t
    mtau = np.abs(ftau - ctau) <= ss.gauss_fwhm_tau
    if not mt.any() or not mtau.any():
        return ct, ctau
    A = np.abs(F['Zn'][np.ix_(mtau, mt)])
    if not np.isfinite(A).any():
        return ct, ctau
    i, j = np.unravel_index(np.nanargmax(A), A.shape)
    return float(ft[mt][j]), float(ftau[mtau][i])


def get_filtered(n):
    """(centre, filtered NL, (f, Z_tf normalized)) of scan n."""
    scan = ss.bscans[n]
    cen = filter_centre(n)

    def run():
        F = get_fft(n)
        s = dict(ss, gauss_center_t=cen[0], gauss_center_tau=cen[1])
        filt = C.compute_filtered(F, F['win'], scan, s)
        f, Z, spectra = C.filtered_tf(filt, scan, s)
        return filt, (f, C.normalize(Z, ss.g_norm, spectra, f, float(ss.fft2d_norm_floor)))
    key = keys_fft() + [ss.f5_norm, ss.fft2d_norm_floor, cen, ss.gauss_fwhm_t, ss.gauss_fwhm_tau, ss.t7_fft_win,
                        ss.t7_tukey_alpha, ss.t7_fft_min_t, ss.t7_fft_max_t, ss.t7_fft_pad, ss.g_norm]
    r, e = memo(f'b_filt_{n}', key, run)
    if e:
        st.error(f"{n}: {e}")
        return cen, None, None
    return cen, r[0], r[1]


def fft_set():
    return dict(window=C.window_arg(ss.fft_window_type, ss.fft_tukey_alpha), min_time=float(ss.fft_min_time),
                max_time=float(ss.fft_max_time), pad_power2=int(ss.fft_pad_p2))


def trace(df, tau):
    col = C.nearest_col(df, tau)
    return df['time'].values.astype(float), df[col].values.astype(float)


def no_data():
    st.info("👈 Select a folder and the scans in the sidebar, set their parameters, then press **Load scans**.")


def cut_of(n):
    """The cross section of Tab 2 for scan n: (x, complex values)."""
    F = get_fft(n)
    if F is None:
        return np.array([]), np.array([])
    line = {'type': ss.b_cs_type, 'm': ss.b_cs_m, 'b': ss.b_cs_b, 'c': ss.b_cs_c}
    return C.line_cut(F['Zn'], F['freq_t'], F['freq_tau'], line, ss.b_cs_xaxis, (0.0, float(ss.f5_xmax)))


def cut_xlabel():
    return "ν_τ (THz)" if (ss.b_cs_type == C.LINE_TYPES[1] or ss.b_cs_xaxis == C.CUT_X[1]) else "ν_t (THz)"


def line_name():
    return (f"ν_τ = {ss.b_cs_m:g}·ν_t + {ss.b_cs_b:g} THz" if ss.b_cs_type == C.LINE_TYPES[0]
            else f"ν_t = {ss.b_cs_c:g} THz")


REF = {}


def reference():
    if ss.b_ref == 'None' or not ss.loaded_folder:
        return None
    r, e = memo('b_ref', [ss.loaded_folder, ss.b_ref, ss.zero_reference, ss.time_convention],
                lambda: C.load_reference_scan(os.path.join(ss.loaded_folder, ss.b_ref),
                                              {'zero_reference': ss.zero_reference, 'time_convention': ss.time_convention}))
    if e:
        REF['error'] = e
    return r


def transmission(n):
    """{ch: T array (freq, amp, phase)} of scan n against the reference at τ = b_tds_tau."""
    ref = reference()
    if ref is None:
        return None
    scan = ss.bscans[n]

    def run():
        out = {}
        for ch in ('A', 'B'):
            t, y = trace(getattr(scan, ch), ss.b_tds_tau)
            rt, ry = trace(getattr(ref, ch), ss.b_tds_tau)
            ry = np.interp(t, rt, ry, left=0.0, right=0.0)
            fs, fr = do_fft(np.array([t, y]), **fft_set()), do_fft(np.array([t, ry]), **fft_set())
            out[ch] = get_T_tds(np.array([t, ry]), fr, np.array([t, y]), fs, freqs_for_fit=list(ss.b_tds_fit_range))
        return out
    key = [ss.data_version, ss.b_ref, ss.b_tds_tau, list(ss.b_tds_fit_range)] + list(fft_set().values())
    r, e = memo(f'b_T_{n}', key, run)
    if e:
        st.error(f"{n}: {e}")
    return r


def absorption(n, ch):
    T = transmission(n)
    if not T:
        return None
    f, amp, ph = T[ch][0], T[ch][1], T[ch][2]
    m = f > 0
    if ss.b_tds_refl:
        den = 1 + amp ** 2 - 2 * amp * np.cos(ph)
        den = np.where(den == 0, np.nan, den)
        return f[m], ((4 * np.pi * f / 29.9792458) * (2 * amp * np.sin(ph) / den))[m]
    return f[m], -np.log(np.clip(amp[m], 1e-10, None))


def pf_curve(n):
    """The curve of scan n fitted in Tab 3: (x, y, x label, y label)."""
    src = ss.b_pf_source
    if src == PF_SOURCES[0]:
        x, z = cut_of(n)
        return x, C.part_of(z, ss.b_cs_part), cut_xlabel(), ss.b_cs_part.lower()
    if src in PF_SOURCES[1:3]:
        F = get_fft(n)
        A = np.abs(F['Zn'])
        mtau = np.abs(F['freq_tau']) <= ss.f5_ymax
        fp = (F['freq_t'] >= 0) & (F['freq_t'] <= ss.f5_xmax)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if src == PF_SOURCES[1]:
                return F['freq_t'][fp], np.nansum(A[np.ix_(mtau, fp)], axis=0), "ν_t (THz)", "Σ |Z| over ν_τ"
            return F['freq_tau'][mtau], np.nansum(A[np.ix_(mtau, fp)], axis=1), "ν_τ (THz)", "Σ |Z| over ν_t > 0"
    if src == PF_SOURCES[3]:
        t, y = trace(get_nl(n), ss.b_pf_tau)
        f = do_fft(np.array([t, y]), **fft_set())
        return f[0], f[1], "ν_t (THz)", "|FFT NL|"
    if src == PF_SOURCES[4]:
        _, _, tfz = get_filtered(n)
        if tfz is None:
            return np.array([]), np.array([]), "ν_t (THz)", ""
        f, Z = tfz
        taus = np.asarray(ss.bscans[n].NL.columns[1:].astype(float))
        i = int(np.argmin(np.abs(taus - ss.b_pf_tau)))
        return f, C.part_of(Z[i], ss.b_g_part), "ν_t (THz)", f"filtered {ss.b_g_part.lower()}"
    ch = src[-1]
    a = absorption(n, ch)
    if a is None:
        return np.array([]), np.array([]), "frequency (THz)", ""
    return a[0], a[1], "frequency (THz)", "α (cm⁻¹)" if ss.b_tds_refl else "−ln|T|"


# ==========================================
# TABS
# ==========================================
tabs = st.tabs(["1\\. Overview", "2\\. Cross Sections", "3\\. Peak Fits", "4\\. Filter Dynamics", "5\\. Linear THz-TDS",
                "6\\. Compare Parameters", "7\\. Report & Export"])
RESULTS = {}    # quantity name -> {'values': {scan: v}, 'errors': {scan: e}}


def add_result(q, n, v, e=np.nan):
    d = RESULTS.setdefault(q, {'values': {}, 'errors': {}})
    d['values'][n] = float(v) if v is not None and np.isfinite(v) else np.nan
    d['errors'][n] = float(e) if e is not None and np.isfinite(e) else np.nan


# ------------------------------------------------------------------------------------------------- TAB 1
with tabs[0]:
    st.header("1. Overview")
    if not NAMES:
        no_data()
    else:
        with st.expander("⚙️ Processing settings (the keys of 2DAnalysisGUI: one `analysis_config.json` for both)",
                         expanded=False):
            st.markdown("**Background**")
            c = st.columns([1, 1, 1.2, 1, 1, 1, 1])
            W(c[0].checkbox, "Leaked bg present", key='view_background')
            W(c[1].checkbox, "A-leak present", key='view_leak')
            W(c[2].checkbox, "Remove still background", key='still_bg_apply')
            W(c[3].number_input, "lab t min", step=0.1, key='still_t_min', format="%.2f")
            W(c[4].number_input, "lab t max", step=0.1, key='still_t_max', format="%.2f")
            W(c[5].number_input, "τ min", step=0.1, key='still_tau_min', format="%.2f")
            W(c[6].number_input, "τ max", step=0.1, key='still_tau_max', format="%.2f")
            st.markdown("**2D window and FFT**")
            c = st.columns(8)
            ensure_option('win_w_type', C.T_WINDOWS, 'tukey')
            W(c[0].selectbox, "Window t", C.T_WINDOWS, key='win_w_type')
            W(c[1].number_input, "Tukey α", 0.0, 1.0, step=0.05, key='win_tukey_alpha')
            W(c[2].number_input, "t min", step=0.5, key='win_min_time', format="%.2f")
            W(c[3].number_input, "t max", step=0.5, key='win_max_time', format="%.2f")
            W(c[4].number_input, "τ min", step=0.1, key='win_min_tau', format="%.2f")
            W(c[5].number_input, "flat from τ", step=0.1, key='win_flat_tau_start', format="%.2f")
            W(c[6].number_input, "flat to τ", step=0.1, key='win_flat_tau_end', format="%.2f")
            W(c[7].number_input, "τ max", step=0.1, key='win_max_tau', format="%.2f")
            c = st.columns(8)
            W(c[0].checkbox, "Subtract baseline", key='win_sub_baseline')
            W(c[1].number_input, "baseline from", step=0.5, key='win_t_base_min', format="%.2f")
            W(c[2].number_input, "baseline to", step=0.5, key='win_t_base_max', format="%.2f")
            opts = C.pow2_options(64, 16384)
            for k in ('fft2d_Nt', 'fft2d_Ntau'):
                put(k, min(opts, key=lambda o: abs(o - int(ss[k]))))
            W(c[3].selectbox, "N along t", opts, key='fft2d_Nt')
            W(c[4].selectbox, "N along τ", opts, key='fft2d_Ntau')
            W(c[5].selectbox, "Normalization", C.NORMS, key='f5_norm')
            W(c[6].number_input, "Floor (%)", 0.0, 50.0, step=0.5, key='fft2d_norm_floor')
            W(c[7].number_input, "ν max (THz)", 0.2, 50.0, step=0.5, key='f5_xmax',
              help="Probe-frequency range shown (and of the cuts).")
            st.markdown("**Linear FFT (NL spectra, THz-TDS)**")
            c = st.columns(5)
            ensure_option('fft_window_type', C.WINDOWS, 'hann')
            W(c[0].selectbox, "Window", C.WINDOWS, key='fft_window_type')
            W(c[1].number_input, "Tukey α ", 0.0, 1.0, step=0.05, key='fft_tukey_alpha')
            W(c[2].number_input, "t min ", step=0.5, key='fft_min_time', format="%.2f")
            W(c[3].number_input, "t max ", step=0.5, key='fft_max_time', format="%.2f")
            W(c[4].number_input, "Zero pad 2ⁿ", 1, 16, step=1, key='fft_pad_p2')
            st.caption("The Gaussian filter is set in Tab 4. Changing a setting reprocesses every scan (cached).")

        # summary
        rows = []
        bar = st.progress(0.0, text="Processing…") if len(NAMES) > 3 else None
        for i, n in enumerate(NAMES):
            scan = ss.bscans[n]
            nl = get_nl(n)
            F = get_fft(n)
            Z = nl.iloc[:, 1:].values
            row = {'Scan': n, XL: XOF[n], 'max |NL| (%)': float(np.nanmax(np.abs(Z))),
                   'NL RMS (%)': float(np.sqrt(np.nanmean(Z ** 2))),
                   'max |A| (%)': float(np.nanmax(np.abs(scan.A.iloc[:, 1:].values))),
                   'max |B| (%)': float(np.nanmax(np.abs(scan.B.iloc[:, 1:].values))), 'data': scan.view_note()}
            if F is not None:
                ft, ftau = F['freq_t'], F['freq_tau']
                mt = (ft >= ss.pk_min_f) & (ft <= ss.f5_xmax)
                mtau = np.abs(ftau) <= ss.f5_ymax
                A = np.abs(F['Zn'][np.ix_(mtau, mt)])
                if np.isfinite(A).any():
                    a, b = np.unravel_index(np.nanargmax(A), A.shape)
                    row.update({'2D peak ν_t (THz)': float(ft[mt][b]), '2D peak ν_τ (THz)': float(ftau[mtau][a]),
                                '2D peak amplitude': float(A[a, b])})
            rows.append(row)
            for q in ('max |NL| (%)', 'NL RMS (%)', 'max |A| (%)', 'max |B| (%)', '2D peak ν_t (THz)',
                      '2D peak ν_τ (THz)', '2D peak amplitude'):
                if q in row:
                    add_result(f"Overview: {q}", n, row[q])
            if bar:
                bar.progress((i + 1) / len(NAMES), text=f"Processed {n}")
        if bar:
            bar.empty()
        summ = pd.DataFrame(rows)
        st.dataframe(summ, hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.4g") for k in summ.columns
                                    if k not in ('Scan', 'data')})
        C.csv_download(st, "📥 Summary (CSV)", summ, "batch_summary.csv", 'b1_dl')

        c1, c2, c3 = st.columns([3, 1, 1])
        put('b_view', ss.b_view if ss.b_view in NAMES else NAMES[0])
        W(c1.select_slider, "Scan", NAMES, key='b_view', format_func=lambda n: LBL.get(n, n))
        ensure_option('b_cmap', C.SEQ_CMAPS, 'viridis')
        W(c2.selectbox, "Colours of the series", C.SEQ_CMAPS, key='b_cmap')
        W(c3.selectbox, "2D value", C.PARTS[:3], key='b_grid_part')
        n = ss.b_view
        F = get_fft(n)
        cols = st.columns(2)
        x, y, Z = C.df_map(get_nl(n))
        lo, hi = C.auto_limits(Z, 'div')
        fig = heatmap(Z, x, y, "t (ps)" if ss.time_convention == 'steady' else "t' (ps)", "τ (ps)", "%", 'bwr', lo, hi,
                      title=f"NL · {LBL[n]}", height=430, uirev='b1_nl')
        cols[0].plotly_chart(fig, width="stretch", key='b1_nl')
        if F is not None:
            Zp = C.part_of(F['Zn'], ss.b_grid_part)
            xr, yr = (0.0, float(ss.f5_xmax)), (-float(ss.f5_ymax), float(ss.f5_ymax))
            kind = C.limit_kind(ss.b_grid_part)
            lo, hi = C.auto_limits(Zp[np.ix_((F['freq_tau'] >= yr[0]) & (F['freq_tau'] <= yr[1]),
                                             (F['freq_t'] >= xr[0]) & (F['freq_t'] <= xr[1]))], kind)
            fig = heatmap(Zp, F['freq_t'], F['freq_tau'], "ν_t (THz)", "ν_τ (THz)", ss.b_grid_part.lower(),
                          C.default_cmap(ss.b_grid_part), lo, hi, title=f"2D spectrum · {LBL[n]}", height=430, xr=xr, yr=yr,
                          uirev='b1_2d')
            C.add_guides(fig, xr[1], yr[1], color='white' if kind == 'seq' else 'black')
            cols[1].plotly_chart(fig, width="stretch", key='b1_2d')

        st.subheader("2D spectra of all scans")
        ncol = min(4, len(NAMES))
        nrow = int(np.ceil(len(NAMES) / ncol))
        fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=[LBL[n_] for n_ in NAMES], horizontal_spacing=0.04,
                            vertical_spacing=0.12 / max(nrow, 1) + 0.04)
        zmax = 0.0
        tiles = []
        for n_ in NAMES:
            F_ = get_fft(n_)
            if F_ is None:
                tiles.append(None)
                continue
            mt = (F_['freq_t'] >= 0) & (F_['freq_t'] <= ss.f5_xmax)
            mtau = np.abs(F_['freq_tau']) <= ss.f5_ymax
            Zt = C.part_of(F_['Zn'][np.ix_(mtau, mt)], ss.b_grid_part)
            tiles.append((F_['freq_t'][mt], F_['freq_tau'][mtau], Zt))
            zmax = max(zmax, float(np.nanpercentile(np.abs(Zt), 99.9)) if np.isfinite(Zt).any() else 0)
        W(st.checkbox, "Same colour scale for all", key='b_grid_same')
        for i, tl in enumerate(tiles):
            if tl is None:
                continue
            if ss.b_grid_same:
                lo, hi = (-zmax, zmax) if ss.b_grid_part != 'Amplitude' else (0, zmax)
            else:
                lo, hi = C.auto_limits(tl[2], C.limit_kind(ss.b_grid_part))
            fig.add_trace(go.Heatmap(x=tl[0], y=tl[1], z=tl[2], zmin=lo, zmax=hi, showscale=False,
                                     colorscale=C.plotly_cmap(C.default_cmap(ss.b_grid_part))), i // ncol + 1, i % ncol + 1)
        base_layout(fig, height=280 * nrow + 60, title=f"{ss.b_grid_part} of the 2D spectra (ν_t across, ν_τ up)",
                    has_legend=False, uirev='b1_grid')
        st.plotly_chart(fig, width="stretch", key='b1_grid')
        C.register_fig("2D spectra of all scans", fig)

# ------------------------------------------------------------------------------------------------- TAB 2
with tabs[1]:
    st.header("2. Cross Sections")
    if not NAMES:
        no_data()
    else:
        c = st.columns([1.6, 0.8, 0.8, 0.8, 1, 1.4])
        W(c[0].selectbox, "Line", C.LINE_TYPES, key='b_cs_type')
        vert = ss.b_cs_type == C.LINE_TYPES[1]
        W(c[1].number_input, "m", step=0.1, key='b_cs_m', disabled=vert, format="%.3f")
        W(c[2].number_input, "b (THz)", step=0.05, key='b_cs_b', disabled=vert, format="%.3f")
        W(c[3].number_input, "c (THz)", step=0.05, key='b_cs_c', disabled=not vert, format="%.3f")
        W(c[4].selectbox, "Value", C.PARTS, key='b_cs_part')
        W(c[5].radio, "x axis", C.CUT_X, key='b_cs_xaxis', disabled=vert)
        c = st.columns(3)
        W(c[0].number_input, "Waterfall offset", step=0.1, key='b_cs_offset', format="%.3g",
          help="Each curve is shifted up by this amount × its index.")
        W(c[1].checkbox, "Normalize each to its maximum", key='b_cs_norm')
        cuts = {}
        for n in NAMES:
            x, z = cut_of(n)
            if len(x):
                cuts[n] = (x, C.part_of(z, ss.b_cs_part))
        xl = cut_xlabel()
        fig = go.Figure()
        for i, (n, (x, y)) in enumerate(cuts.items()):
            yy = y / np.nanmax(np.abs(y)) if ss.b_cs_norm and np.nanmax(np.abs(y)) > 0 else y
            fig.add_trace(go.Scatter(x=x, y=yy + i * ss.b_cs_offset, name=fmt_param(XOF[n]), line=dict(color=COL[n])))
        fig.update_xaxes(title_text=xl)
        fig.update_yaxes(title_text=ss.b_cs_part.lower() + (" (normalized)" if ss.b_cs_norm else ""))
        cols = st.columns([3, 2])
        cols[0].plotly_chart(base_layout(fig, height=480, title=f"Cross sections along {line_name()}", uirev='b2_cuts'),
                             width="stretch", key='b2_cuts')
        C.register_fig("Cross sections", fig)
        if cuts and np.isfinite(XV).all() and len(cuts) > 1:
            xg = list(cuts.values())[0][0]
            M = np.array([np.interp(xg, x, y, left=np.nan, right=np.nan) for x, y in cuts.values()])
            yv = np.array([XOF[n] for n in cuts])
            o = np.argsort(yv)
            kind = C.limit_kind(ss.b_cs_part)
            lo, hi = C.auto_limits(M, kind)
            figm = heatmap(M[o], xg, yv[o], xl, XL, ss.b_cs_part.lower(), C.default_cmap(ss.b_cs_part), lo, hi,
                           title="Cross section against the parameter", height=480, uirev='b2_map')
            cols[1].plotly_chart(figm, width="stretch", key='b2_map')
            C.register_fig("Cross section vs parameter", figm)

        st.subheader("Band value", help="One number per scan from its cross section, against the parameter.")
        c = st.columns([1.4, 1, 1])
        W(c[0].selectbox, "Method", C.BAND_METHODS, key='b_band_method')
        W(c[1].number_input, "Centre (THz)", step=0.05, key='b_band_c', format="%.3f")
        W(c[2].number_input, "Width (THz)", 0.0, 20.0, step=0.05, key='b_band_w', format="%.3f")
        q = f"Cut {ss.b_band_method.lower()} ({line_name()}, {ss.b_band_c:g} ± {ss.b_band_w / 2:g} THz)"
        for n, (x, y) in cuts.items():
            add_result(q, n, C.band_value(x, y, ss.b_band_c, ss.b_band_w, ss.b_band_method))
        fig.add_vrect(x0=ss.b_band_c - ss.b_band_w / 2, x1=ss.b_band_c + ss.b_band_w / 2, fillcolor='gray', opacity=0.12,
                      line_width=0)
        if cuts:
            vals = RESULTS[q]['values']
            C.trend_fit_panel('b2_trend', [XOF[n] for n in vals], list(vals.values()), None, XL, q,
                              mode=ss.b_mode, title="Band value against the parameter",
                              polar=ss.b_mode == 'Polarization' and ss.b_cmp_polar)

# ------------------------------------------------------------------------------------------------- TAB 3
PEAK_QUANT = ['centre', 'fwhm', 'amplitude', 'area']
with tabs[2]:
    st.header("3. Peak Fits")
    if not NAMES:
        no_data()
    else:
        st.caption("The same line-shape model is fitted to one curve of every scan. Starting values are guessed from "
                   "each curve (most prominent peaks), or taken from the previous scan's fit (**chain**), which keeps "
                   "the peaks in the same order through the series.")
        c = st.columns([2, 1])
        W(c[0].selectbox, "Curve", PF_SOURCES, key='b_pf_source',
          help="2D cross section: the line of Tab 2. NL spectrum: |FFT| of the NL at τ (linear FFT settings). "
               "Filtered spectrum: the Gaussian-filtered signal of Tab 4 at τ. Linear absorption: Tab 5 (reference needed).")
        taus0 = np.asarray(ss.bscans[NAMES[0]].NL.columns[1:].astype(float))
        W(c[1].number_input, "τ (ps)", step=0.1, key='b_pf_tau', format="%.3f",
          disabled=ss.b_pf_source not in (PF_SOURCES[3], PF_SOURCES[4]))
        c = st.columns([1.2, 0.7, 1, 1, 1, 1, 1])
        W(c[0].selectbox, "Line shape", tf.LINESHAPES, key='b_pf_shape')
        W(c[1].number_input, "Peaks", 1, 6, step=1, key='b_pf_n')
        W(c[2].selectbox, "Baseline", list(tf.BASELINES), key='b_pf_base')
        W(c[3].selectbox, "Peak sign", tf.PEAK_SIGNS, key='b_pf_sign')
        W(c[4].number_input, "Fit from", step=0.05, key='b_pf_xmin', format="%.3f")
        W(c[5].number_input, "Fit to", step=0.05, key='b_pf_xmax', format="%.3f")
        W(c[6].checkbox, "Chain", key='b_pf_chain', help="Start each fit from the previous scan's result.")
        shape, npk, base, sign = ss.b_pf_shape, int(ss.b_pf_n), ss.b_pf_base, ss.b_pf_sign
        lo, hi = sorted((float(ss.b_pf_xmin), float(ss.b_pf_xmax)))
        names = tf.peak_param_names(shape, npk, base)
        curves = {n: pf_curve(n) for n in NAMES}
        fits, errs, prev = {}, {}, None
        for n in NAMES:
            x, y, xl, yl = curves[n]
            x, y = np.asarray(x, float), np.asarray(y, float)
            m = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (x <= hi)
            if m.sum() < len(names) + 2:
                errs[n] = "not enough points in the fit range"
                prev = None
                continue
            p0 = None
            if ss.b_pf_chain and prev is not None:
                p0 = prev
            key = [C.arr_hash(x[m], y[m]), shape, npk, base, sign, lo, hi, None if p0 is None else list(p0)]

            def run(xx=x[m], yy=y[m], p0_=p0):
                lb = ub = None
                if p0_ is not None:
                    _, lb, ub, _ = tf.guess_peaks(xx, yy, shape, npk, base, sign)
                    lb, ub = np.minimum(lb, p0_), np.maximum(ub, p0_)
                return tf.fit_peaks(xx, yy, shape, npk, base, p0=p0_, lb=lb, ub=ub, sign=sign)
            r, e = memo(f'b_pf_{n}', key, run)
            if e:
                errs[n] = e
                prev = None
                continue
            fits[n] = r
            prev = r['params']
            for pk in r['table']:
                for qn in PEAK_QUANT:
                    add_result(f"Peak fit ({ss.b_pf_source}): peak {pk['peak']} {qn}", n, pk[qn], pk.get(f"{qn}_err"))
                if 'eta' in pk:
                    add_result(f"Peak fit ({ss.b_pf_source}): peak {pk['peak']} η", n, pk['eta'], pk['eta_err'])
            add_result(f"Peak fit ({ss.b_pf_source}): R²", n, r['r2'])
        if errs:
            st.warning("Not fitted: " + "; ".join(f"{k} ({v})" for k, v in errs.items()))
        xl, yl = curves[NAMES[0]][2], curves[NAMES[0]][3]
        if fits:
            ncol = min(4, len(NAMES))
            nrow = int(np.ceil(len(NAMES) / ncol))
            fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=[LBL[n] for n in NAMES], horizontal_spacing=0.05,
                                vertical_spacing=0.12 / max(nrow, 1) + 0.05)
            for i, n in enumerate(NAMES):
                x, y = np.asarray(curves[n][0], float), np.asarray(curves[n][1], float)
                m = (x >= lo - 0.2 * (hi - lo)) & (x <= hi + 0.2 * (hi - lo))
                r_, c_ = i // ncol + 1, i % ncol + 1
                fig.add_trace(go.Scatter(x=x[m], y=y[m], mode='lines', line=dict(color=COL[n], width=1.5),
                                         showlegend=False), r_, c_)
                if n in fits:
                    xf = np.linspace(lo, hi, 300)
                    fig.add_trace(go.Scatter(x=xf, y=fits[n]['curve'](xf), mode='lines', showlegend=False,
                                             line=dict(color='black', dash='dash', width=1.5)), r_, c_)
            base_layout(fig, height=230 * nrow + 70, title=f"Fits ({shape}, {npk} peak(s), {base.lower()} baseline)",
                        has_legend=False, uirev='b3_grid')
            st.plotly_chart(fig, width="stretch", key='b3_grid')
            C.register_fig("Peak fits", fig)

            c1, c2 = st.columns([2, 1])
            put('b_pf_view', ss.b_pf_view if ss.b_pf_view in fits else list(fits)[0])
            W(c1.select_slider, "Inspect", list(fits), key='b_pf_view', format_func=lambda n: LBL.get(n, n))
            n = ss.b_pf_view
            r = fits[n]
            x, y = np.asarray(curves[n][0], float), np.asarray(curves[n][1], float)
            m = (x >= lo) & (x <= hi)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.04)
            fig.add_trace(go.Scatter(x=x[m], y=y[m], mode='lines+markers', marker=dict(size=4), name='data',
                                     line=dict(color=COL[n])), 1, 1)
            xf = np.linspace(lo, hi, 600)
            fig.add_trace(go.Scatter(x=xf, y=r['curve'](xf), name=f"fit (R² = {r['r2']:.4f})",
                                     line=dict(color='black', dash='dash')), 1, 1)
            bl = r['curve'](xf) - np.sum(r['components'](xf), axis=0)
            for j, comp in enumerate(r['components'](xf)):
                fig.add_trace(go.Scatter(x=xf, y=comp + bl, name=f"peak {j + 1}",
                                         line=dict(color=C.PEAK_COLORS[j % 6], width=1.2)), 1, 1)
            fig.add_trace(go.Scatter(x=x[m], y=y[m] - r['curve'](x[m]), mode='markers', marker=dict(size=4, color=COL[n]),
                                     showlegend=False), 2, 1)
            fig.update_xaxes(title_text=xl, row=2, col=1)
            fig.update_yaxes(title_text=yl, row=1, col=1)
            fig.update_yaxes(title_text="residual", row=2, col=1)
            st.plotly_chart(base_layout(fig, height=440, title=LBL[n], uirev='b3_one'), width="stretch", key='b3_one')

            # parameters against the dependence
            rows = []
            for n_, r_ in fits.items():
                for pk in r_['table']:
                    rows.append({'Scan': n_, XL: XOF[n_], 'Peak': pk['peak'], 'Centre': pk['centre'],
                                 '± centre': pk['centre_err'], 'FWHM': pk['fwhm'], '± FWHM': pk['fwhm_err'],
                                 'Amplitude': pk['amplitude'], '± amplitude': pk['amplitude_err'],
                                 'Area': pk['area'], '± area': pk['area_err'], 'R²': r_['r2']})
            tab = pd.DataFrame(rows)
            fig = make_subplots(rows=1, cols=4, subplot_titles=['Centre', 'FWHM', 'Amplitude', 'Area'],
                                horizontal_spacing=0.07)
            for j in range(1, npk + 1):
                sub = tab[tab['Peak'] == j].sort_values(XL)
                for k, qn in enumerate(['Centre', 'FWHM', 'Amplitude', 'Area']):
                    fig.add_trace(go.Scatter(x=sub[XL], y=sub[qn], mode='markers+lines', name=f"peak {j}",
                                             legendgroup=f"p{j}", showlegend=k == 0,
                                             marker=dict(color=C.PEAK_COLORS[(j - 1) % 6], size=8),
                                             line=dict(color=C.PEAK_COLORS[(j - 1) % 6], dash='dot'),
                                             error_y=dict(type='data', array=sub[f'± {qn.lower()}' if qn != 'FWHM' else '± FWHM'],
                                                          visible=True)), 1, k + 1)
                    fig.update_xaxes(title_text=XL, row=1, col=k + 1)
            st.plotly_chart(base_layout(fig, height=380, title="Fit parameters against the parameter", uirev='b3_par'),
                            width="stretch", key='b3_par')
            C.register_fig("Peak-fit parameters", fig)
            st.dataframe(tab, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.4g") for k in tab.columns
                                        if k not in ('Scan', 'Peak')})
            C.csv_download(st, "📥 Peak fits (CSV)", tab, "batch_peak_fits.csv", 'b3_dl')
            st.caption("Errors are 1σ from the covariance of each fit. Trend fits of any of these quantities: Tab 6.")

# ------------------------------------------------------------------------------------------------- TAB 4
with tabs[3]:
    st.header("4. Filter Dynamics")
    if not NAMES:
        no_data()
    else:
        c = st.columns([1, 1, 1, 1, 1.3])
        W(c[0].number_input, "Centre ν_t (THz)", step=0.01, key='gauss_center_t', format="%.4f")
        W(c[1].number_input, "Centre ν_τ (THz)", step=0.01, key='gauss_center_tau', format="%.4f")
        W(c[2].number_input, "FWHM ν_t (THz)", 0.005, 20.0, step=0.01, key='gauss_fwhm_t', format="%.4f")
        W(c[3].number_input, "FWHM ν_τ (THz)", 0.005, 20.0, step=0.01, key='gauss_fwhm_tau', format="%.4f")
        W(c[4].checkbox, "Track the peak in each scan", key='b_g_track',
          help="Centre each scan's filter on its largest amplitude within ± FWHM of the centre above (for peaks that "
               "shift with the parameter).")
        with st.expander("FFT along t of the filtered NL, normalization"):
            c = st.columns(6)
            ensure_option('t7_fft_win', C.WINDOWS, 'hann')
            W(c[0].selectbox, "Window", C.WINDOWS, key='t7_fft_win')
            W(c[1].number_input, "Tukey α", 0.0, 1.0, step=0.05, key='t7_tukey_alpha')
            W(c[2].number_input, "t min (ps)", step=0.5, key='t7_fft_min_t', format="%.2f")
            W(c[3].number_input, "t max (ps)", step=0.5, key='t7_fft_max_t', format="%.2f")
            W(c[4].number_input, "Zero pad 2ⁿ", 1, 16, step=1, key='t7_fft_pad')
            W(c[5].selectbox, "Normalization", C.NORMS, key='g_norm')
        c = st.columns([1.6, 1, 1, 1, 1, 1])
        srcs = ['Kinetics at ν_t', 'Envelope peak', 'RMS']
        W(c[0].radio, "Quantity", srcs, key='b_g_source', horizontal=True)
        kin = ss.b_g_source == srcs[0]
        W(c[1].number_input, "ν_t (THz)", step=0.05, key='b_g_freq', format="%.3f", disabled=not kin)
        W(c[2].number_input, "Band (THz)", 0.0, 5.0, step=0.01, key='b_g_band', format="%.3f", disabled=not kin)
        W(c[3].selectbox, "Value", C.PARTS, key='b_g_part', disabled=not kin)
        W(c[4].number_input, "t from (ps)", step=0.5, key='b_g_tmin', format="%.2f", disabled=kin)
        W(c[5].number_input, "t to (ps)", step=0.5, key='b_g_tmax', format="%.2f", disabled=kin)
        series, centres = {}, {}
        for n in NAMES:
            cen, filt, tfz = get_filtered(n)
            if filt is None:
                continue
            centres[n] = cen
            taus = np.asarray(filt.columns[1:].astype(float))
            if kin:
                f, Z = tfz
                sel = np.abs(f - ss.b_g_freq) <= ss.b_g_band / 2 if ss.b_g_band > 0 else np.zeros(len(f), bool)
                if not sel.any():
                    sel = np.zeros(len(f), bool)
                    sel[np.argmin(np.abs(f - ss.b_g_freq))] = True
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    series[n] = (taus, C.part_of(np.nanmean(Z[:, sel], axis=1), ss.b_g_part))
            else:
                series[n] = C.envelope_vs_tau(filt, float(ss.b_g_tmin), float(ss.b_g_tmax),
                                              'RMS' if ss.b_g_source == 'RMS' else 'Envelope peak')
        ylab = f"{ss.b_g_part.lower()} at {ss.b_g_freq:g} THz" if kin else f"{ss.b_g_source.lower()} (%)"
        W(st.checkbox, "Normalize each curve to its maximum |value|", key='b_g_norm_curves')
        fig = go.Figure()
        for n, (tx, yv) in series.items():
            yy = yv / np.nanmax(np.abs(yv)) if ss.b_g_norm_curves and np.nanmax(np.abs(yv)) > 0 else yv
            fig.add_trace(go.Scatter(x=tx, y=yy, name=fmt_param(XOF[n]), line=dict(color=COL[n])))
        fig.update_xaxes(title_text="τ (ps)")
        fig.update_yaxes(title_text=ylab)
        st.plotly_chart(base_layout(fig, height=430, title="Filtered signal against the excitation delay", uirev='b4_kin'),
                        width="stretch", key='b4_kin')
        C.register_fig("Filter dynamics", fig)
        if ss.b_g_track and centres:
            st.caption("Filter centres: " + ", ".join(f"{fmt_param(XOF[n])}: ({c_[0]:.3g}, {c_[1]:.3g})"
                                                      for n, c_ in centres.items()) + " THz")

        st.subheader("Decay fits", help="The same decay model fitted to every scan's curve. Γ = 1/(πτ) is the "
                     "linewidth that corresponds to a decay time τ of a field (amplitude).")
        c = st.columns([1.5, 1.1, 1, 1, 1])
        W(c[0].selectbox, "Model", list(tf.DECAY_MODELS), key='b_g_model',
          help="\n\n".join(f"{k}: {v}" for k, v in tf.DECAY_FORMULAS.items()))
        W(c[1].checkbox, "τ_s at each extremum", key='b_g_auto_start')
        W(c[2].number_input, "τ_s (ps)", step=0.1, key='b_g_start', format="%.3f", disabled=ss.b_g_auto_start)
        W(c[3].number_input, "τ_end (ps)", step=0.5, key='b_g_end', format="%.3f")
        W(c[4].checkbox, "Offset C = 0", key='b_g_fixc')
        dfits, derrs = {}, {}
        for n, (tx, yv) in series.items():
            start = None if ss.b_g_auto_start else float(ss.b_g_start)
            r, e = memo(f'b_dec_{n}', [C.arr_hash(tx, yv), ss.b_g_model, start, ss.b_g_end, ss.b_g_fixc],
                        lambda tx=tx, yv=yv, start=start: tf.fit_decay(tx, yv, ss.b_g_model, start, float(ss.b_g_end),
                                                                       fix_offset=bool(ss.b_g_fixc)))
            if e:
                derrs[n] = e
                continue
            dfits[n] = r
            for nm, v, er in zip(r['names'], r['params'], r['errors']):
                add_result(f"Decay ({ss.b_g_model}): {nm}" + (f" ({tf.DECAY_UNITS[nm]})" if tf.DECAY_UNITS.get(nm) else ""),
                           n, v, er)
            for nm, (g, ge) in r['linewidths'].items():
                add_result(f"Decay ({ss.b_g_model}): Γ from {nm} (THz)", n, g, ge)
            add_result(f"Decay ({ss.b_g_model}): R²", n, r['r2'])
        if derrs:
            st.warning("Not fitted: " + "; ".join(f"{k} ({v})" for k, v in derrs.items()))
        if dfits:
            cols = st.columns([1, 1])
            with cols[0]:
                put('b_g_view', ss.b_g_view if ss.b_g_view in dfits else list(dfits)[0])
                W(st.select_slider, "Inspect", list(dfits), key='b_g_view', format_func=lambda n: LBL.get(n, n))
                n = ss.b_g_view
                r = dfits[n]
                tx, yv = series[n]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=tx, y=yv, mode='lines+markers', marker=dict(size=4), name='data',
                                         line=dict(color=COL[n])))
                xc = np.linspace(r['start'], r['end'], 500)
                fig.add_trace(go.Scatter(x=xc, y=r['curve'](xc), name=f"fit (R² = {r['r2']:.4f})",
                                         line=dict(color='black', dash='dash')))
                fig.add_vline(x=r['start'], line=dict(color='gray', dash='dot'))
                fig.update_xaxes(title_text="τ (ps)")
                fig.update_yaxes(title_text=ylab)
                st.plotly_chart(base_layout(fig, height=400, title=LBL[n], uirev='b4_one'), width="stretch", key='b4_one')
                C.register_fig("Decay fit (one scan)", fig)
            with cols[1]:
                pnames = [nm for nm in tf.DECAY_MODELS[ss.b_g_model] if nm.startswith('tau') or nm in ('f', 'beta')]
                fig = make_subplots(rows=len(pnames), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                                    subplot_titles=[f"{nm} ({tf.DECAY_UNITS.get(nm, '')})".replace(" ()", "")
                                                    for nm in pnames])
                ns = sorted(dfits, key=lambda n_: XOF[n_])
                for i, nm in enumerate(pnames):
                    j = dfits[ns[0]]['names'].index(nm)
                    fig.add_trace(go.Scatter(x=[XOF[n_] for n_ in ns], y=[dfits[n_]['params'][j] for n_ in ns],
                                             mode='markers+lines', marker=dict(size=8, color='#1f77b4'),
                                             line=dict(dash='dot', color='#1f77b4'), showlegend=False,
                                             error_y=dict(type='data', array=[dfits[n_]['errors'][j] for n_ in ns],
                                                          visible=True)), i + 1, 1)
                fig.update_xaxes(title_text=XL, row=len(pnames), col=1)
                st.plotly_chart(base_layout(fig, height=max(320, 230 * len(pnames)), title="Decay parameters",
                                            has_legend=False, uirev='b4_par'), width="stretch", key='b4_par')
                C.register_fig("Decay parameters", fig)
            tab = pd.DataFrame([{'Scan': n_, XL: XOF[n_], **{nm: v for nm, v in zip(r_['names'], r_['params'])},
                                 **{f"± {nm}": e_ for nm, e_ in zip(r_['names'], r_['errors'])},
                                 **{f"Γ({nm}) (THz)": g[0] for nm, g in r_['linewidths'].items()},
                                 'τ_s': r_['start'], 'R²': r_['r2']} for n_, r_ in dfits.items()])
            st.dataframe(tab, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.4g") for k in tab.columns if k != 'Scan'})
            C.csv_download(st, "📥 Decay fits (CSV)", tab, "batch_decay_fits.csv", 'b4_dl')

# ------------------------------------------------------------------------------------------------- TAB 5
with tabs[4]:
    st.header("5. Linear THz-TDS")
    if not NAMES:
        no_data()
    else:
        refs = ['None'] + C.list_blocks(ss.loaded_folder) + C.list_scans(ss.loaded_folder)[0]
        ensure_option('b_ref', refs, 'None')
        c = st.columns([2, 1, 1, 1])
        W(c[0].selectbox, "Reference", refs, key='b_ref', help="A block (.npz) or a scan of the folder.")
        W(c[1].number_input, "τ (ps)", step=0.1, key='b_tds_tau', format="%.3f")
        W(c[2].number_input, "Max frequency (THz)", 0.5, 50.0, step=0.5, key='b_tds_fmax')
        W(c[3].toggle, "Reflection", key='b_tds_refl')
        fmax = float(ss.b_tds_fmax)
        fr = np.clip(np.asarray(ss.b_tds_fit_range, float), 0.05, max(fmax, 0.2))
        put('b_tds_fit_range', (float(min(fr)), float(max(max(fr), min(fr) + 0.05))))
        c1, c2 = st.columns([3, 1])
        W(c1.slider, "Phase-fit range (THz)", 0.05, max(fmax, 0.2), step=0.05, key='b_tds_fit_range')
        W(c2.radio, "Pulse", ['A', 'B'], key='b_tds_ch', horizontal=True)
        ref = reference()
        if REF.get('error'):
            st.error(f"Reference not loaded: {REF['error']}")
        if ref is None:
            st.info("Choose a reference to compute the absorption of every scan.")
        else:
            curves = {}
            for n in NAMES:
                a = absorption(n, ss.b_tds_ch)
                if a is not None:
                    m = a[0] <= fmax
                    curves[n] = (a[0][m], a[1][m])
            yl = "α (cm⁻¹)" if ss.b_tds_refl else "−ln|T|"
            fig = go.Figure()
            for n, (f, y) in curves.items():
                fig.add_trace(go.Scatter(x=f, y=y, name=fmt_param(XOF[n]), line=dict(color=COL[n])))
            fig.update_xaxes(title_text="frequency (THz)", range=[0, fmax])
            fig.update_yaxes(title_text=yl)
            cols = st.columns([3, 2])
            cols[0].plotly_chart(base_layout(fig, height=460, title=f"Absorption of pulse {ss.b_tds_ch} at τ = "
                                             f"{ss.b_tds_tau:g} ps", uirev='b5_abs'), width="stretch", key='b5_abs')
            C.register_fig("Linear absorption", fig)
            if len(curves) > 1 and np.isfinite(XV).all():
                fg = list(curves.values())[0][0]
                M = np.array([np.interp(fg, f, y, left=np.nan, right=np.nan) for f, y in curves.values()])
                yv = np.array([XOF[n] for n in curves])
                o = np.argsort(yv)
                lo, hi = C.auto_limits(M, 'seq')
                cols[1].plotly_chart(heatmap(M[o], fg, yv[o], "frequency (THz)", XL, yl, 'viridis', lo, hi,
                                             title="Absorption against the parameter", height=460, uirev='b5_map'),
                                     width="stretch", key='b5_map')
            exp = pd.concat([pd.DataFrame({f"{n} f (THz)": v[0], f"{n} {yl}": v[1]}) for n, v in curves.items()], axis=1)
            C.csv_download(st, "📥 Absorption (CSV)", exp, "batch_absorption.csv", 'b5_dl')
            st.caption("Peak fits of these spectra: Tab 3, curve 'Linear absorption'.")

# ------------------------------------------------------------------------------------------------- TAB 6
with tabs[5]:
    st.header("6. Compare Parameters")
    if not NAMES:
        no_data()
    elif not RESULTS:
        st.info("No quantities yet.")
    else:
        st.caption("Every quantity extracted in the other tabs (with their current settings), for each scan. "
                   "Plot them against the parameter, against each other, and fit trends.")
        qs = list(RESULTS)
        table = pd.DataFrame({'Scan': NAMES, XL: [XOF[n] for n in NAMES]})
        for q in qs:
            table[q] = [RESULTS[q]['values'].get(n, np.nan) for n in NAMES]
            if any(np.isfinite(RESULTS[q]['errors'].get(n, np.nan)) for n in NAMES):
                table[f"± {q}"] = [RESULTS[q]['errors'].get(n, np.nan) for n in NAMES]
        put('b_cmp_q', [q for q in (ss.b_cmp_q or []) if q in qs] or qs[:1])
        W(st.multiselect, "Quantities", qs, key='b_cmp_q')
        c1, c2 = st.columns(2)
        W(c1.checkbox, "Normalize (each to its maximum |value|) and overlay", key='b_cmp_norm')
        if ss.b_mode == 'Polarization':
            W(c2.checkbox, "Polar plot", key='b_cmp_polar')
        sel = ss.b_cmp_q
        x = np.array([XOF[n] for n in NAMES])
        if sel:
            if ss.b_cmp_norm or len(sel) == 1:
                fig = go.Figure()
                for i, q in enumerate(sel):
                    y = np.array(table[q], float)
                    e = np.array(table[f"± {q}"], float) if f"± {q}" in table else None
                    s_ = np.nanmax(np.abs(y)) if ss.b_cmp_norm and np.nanmax(np.abs(y)) > 0 else 1.0
                    col = C.PEAK_COLORS[i % 6] if len(sel) > 1 else '#1f77b4'
                    if ss.b_mode == 'Polarization' and ss.b_cmp_polar:
                        fig.add_trace(go.Scatterpolar(r=y / s_, theta=x, mode='markers+lines', name=q,
                                                      marker=dict(size=8, color=col)))
                    else:
                        fig.add_trace(go.Scatter(x=x, y=y / s_, mode='markers+lines', name=q, marker=dict(size=8, color=col),
                                                 line=dict(color=col, dash='dot'),
                                                 error_y=dict(type='data', array=e / s_, visible=True) if e is not None else None))
                fig.update_xaxes(title_text=XL)
                fig.update_yaxes(title_text="normalized" if ss.b_cmp_norm else sel[0])
                h = 460
            else:
                fig = make_subplots(rows=len(sel), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                    subplot_titles=sel)
                for i, q in enumerate(sel):
                    y = np.array(table[q], float)
                    e = np.array(table[f"± {q}"], float) if f"± {q}" in table else None
                    fig.add_trace(go.Scatter(x=x, y=y, mode='markers+lines', showlegend=False,
                                             marker=dict(size=8, color=C.PEAK_COLORS[i % 6]),
                                             line=dict(color=C.PEAK_COLORS[i % 6], dash='dot'),
                                             error_y=dict(type='data', array=e, visible=True) if e is not None else None),
                                  i + 1, 1)
                fig.update_xaxes(title_text=XL, row=len(sel), col=1)
                h = max(380, 230 * len(sel))
            st.plotly_chart(base_layout(fig, height=h, title="Against the parameter", uirev='b6_vs'), width="stretch",
                            key='b6_vs')
            C.register_fig("Compared quantities", fig)

        st.subheader("Trend fit")
        ensure_option('b_cmp_trend_q', qs)
        W(st.selectbox, "Quantity", qs, key='b_cmp_trend_q')
        q = ss.b_cmp_trend_q
        y = np.array(table[q], float)
        e = np.array(table[f"± {q}"], float) if f"± {q}" in table else None
        res = C.trend_fit_panel('b6_trend', x, y, e, XL, q, mode=ss.b_mode, title=q,
                                polar=ss.b_mode == 'Polarization' and ss.b_cmp_polar)
        if res is not None:
            C.register_fig(f"Trend fit: {q}", res.get('fig'))

        st.subheader("Quantity against quantity")
        c1, c2 = st.columns(2)
        ensure_option('b_cmp_x2', qs)
        ensure_option('b_cmp_y2', qs, qs[1] if len(qs) > 1 else qs[0])
        W(c1.selectbox, "x", qs, key='b_cmp_x2')
        W(c2.selectbox, "y", qs, key='b_cmp_y2')
        xq, yq = np.array(table[ss.b_cmp_x2], float), np.array(table[ss.b_cmp_y2], float)
        fig = go.Figure(go.Scatter(x=xq, y=yq, mode='markers+text', text=[fmt_param(v) for v in x],
                                   textposition='top center', marker=dict(size=11, color=[COL[n] for n in NAMES]),
                                   error_x=dict(type='data', array=table.get(f"± {ss.b_cmp_x2}"), visible=True)
                                   if f"± {ss.b_cmp_x2}" in table else None,
                                   error_y=dict(type='data', array=table.get(f"± {ss.b_cmp_y2}"), visible=True)
                                   if f"± {ss.b_cmp_y2}" in table else None))
        fig.update_xaxes(title_text=ss.b_cmp_x2)
        fig.update_yaxes(title_text=ss.b_cmp_y2)
        st.plotly_chart(base_layout(fig, height=420, has_legend=False, uirev='b6_xy'), width="stretch", key='b6_xy')
        with st.expander("All quantities (table)"):
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.4g") for k in table.columns if k != 'Scan'})
        C.csv_download(st, "📥 All quantities (CSV)", table, "batch_quantities.csv", 'b6_dl')

# ------------------------------------------------------------------------------------------------- TAB 7
with tabs[6]:
    st.header("7. Report & Export")
    if not NAMES:
        no_data()
    else:
        figs = ss.get('_report_figs', {})
        names = list(figs)
        if 'b_rep_sel' not in ss:
            put('b_rep_sel', names)
        put('b_rep_sel', [n for n in ss.b_rep_sel if n in names])
        W(st.multiselect, "Figures", names, key='b_rep_sel')
        lines = [f"Folder: {ss.loaded_folder}", f"Created: {datetime.now():%Y-%m-%d %H:%M}",
                 f"Dependence: {XL}", "Scans: " + "; ".join(LBL[n] for n in NAMES),
                 f"2D FFT: window {ss.win_w_type}, {ss.fft2d_Nt}×{ss.fft2d_Ntau} points, normalization {ss.f5_norm}"]
        sel = {n: figs[n] for n in ss.b_rep_sel if n in figs}
        c1, c2 = st.columns(2)
        c1.download_button("📄 HTML report (interactive)", C.figures_html(sel, "2D THz batch analysis", lines),
                           file_name="batch_report.html", mime="text/html", width="stretch", disabled=not sel)
        if c2.button("📑 Build PDF report", width="stretch", disabled=not sel):
            try:
                with st.spinner("Rendering figures…"):
                    ss['_bpdf'] = C.figures_pdf(sel, "2D THz batch analysis", lines)
            except Exception as e:      # noqa: BLE001
                ss['_bpdf'] = None
                st.error(f"PDF export failed ({type(e).__name__}: {e}). The HTML report needs no extra software.")
        if ss.get('_bpdf'):
            c2.download_button("📥 Download PDF", ss['_bpdf'], file_name="batch_report.pdf", mime="application/pdf",
                               width="stretch")
