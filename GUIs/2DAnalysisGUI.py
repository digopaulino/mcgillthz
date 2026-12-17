"""2D THz spectroscopy analysis of one scan of the thz2d acquisition program.

Run with:  streamlit run 2DAnalysisGUI.py   (from the GUIs folder)

The data are loaded in the sidebar; every tab updates live (no "compute" buttons): the analysis steps are cached and
only recalculated when their inputs change. Tabs:
 1. Time Domain           maps of A, B, AB and NL, traces and spectra at one delay, NL / pulse amplitudes vs τ
 2. Background & Leak     leaked background and pulse-A leak (present or removed), still-background removal
 3. Linear THz-TDS        spectra of A, B, AB, NL at one delay; transmission / reflection against a reference scan,
                          absorption or optical constants, peak fits of the absorption
 4. Windowing             the 2D window before the 2D FFT
 5. 2D FFT                2D spectrum (amplitude / real / imaginary / phase, pulse-spectrum normalization),
                          time-frequency map, projections
 6. Cross Sections        cuts of the 2D spectrum along lines, peak fits of a cut
 7. Peak Widths           cuts through a 2D peak along ν_t, ν_τ, diagonal and anti-diagonal, line-shape fits (FWHM)
 8. Gaussian Filter       one 2D peak isolated with a Gaussian filter, its time-domain and time-frequency maps,
                          spectra at chosen delays, kinetics, and decay fits (exponentials, damped oscillation)
 9. χ Explorer            frequencies of the wave-mixing terms of χ(2) ... χ(7) on the 2D spectrum
10. Report & Export       PDF / HTML report of the figures, processed data (npz, CSV)

The parameters are kept in analysis_config.json in the data folder (same keys as the legacy 2D GUIs).
"""

import io
import json
import os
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
from gui2d_common import W, put, ss, memo, rerun_with, ensure_option, base_layout, heatmap, add_trace_err
from mcgillthz.fft_utils import do_fft
from mcgillthz.tds_analysis import get_T_tds

st.set_page_config(page_title="2D THz Analysis", layout="wide")
st.title("2D THz Spectroscopy Analysis")
st.markdown("""
    <style>
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div { margin-top: -0.4rem; }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap: 0.4rem !important; }
    [data-testid="stLayoutWrapper"]:has(> .st-key-t1_sticky) { position: sticky; top: 3.75rem; z-index: 999; }
    [data-testid="stLayoutWrapper"]:has(> .st-key-t3_sticky) { position: sticky; top: 3.75rem; z-index: 999; }
    .st-key-t1_sticky, .st-key-t3_sticky { background: #ffffff; padding: 0.4rem 0 0.9rem 0;
                                          border-bottom: 1px solid rgba(49, 51, 63, 0.15); }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# DEFAULTS
# ==========================================
IMPORT_DEFAULTS = {'imp_folder': '', 'imp_scan': None, 'zero_reference': 'AB max', 'time_convention': 'steady',
                   'imp_ref': 'None'}
ANALYSIS_DEFAULTS = {
    # Tab 1
    't1_min_t': -5.0, 't1_max_t': 10.0, 't1_tau': 0.0, 't1_nl_mult': 1.0, 't1_cmap': 'bwr',
    # Tab 2
    'view_background': False, 'view_leak': False, 'still_bg_apply': False,
    'still_t_min': 8.0, 'still_t_max': 10.0, 'still_tau_min': 4.0, 'still_tau_max': 5.0, 't2_tau': 0.0,
    # Tab 3
    'fft_window_type': 'hann', 'fft_tukey_alpha': 0.5, 'fft_min_time': -10.0, 'fft_max_time': 10.0, 'fft_pad_p2': 2,
    'tds_tau': 0.0, 'tds_nl_mult': 1.0, 'tds_max_freq': 3.0, 'tds_log': False, 'tds_is_reflection': False,
    'tds_fit_range': [0.3, 1.0], 'tds_phase_offset': True, 'tds_fit_on': False, 'tds_fit_curve': 'Absorption, pulse B',
    # Tab 4
    'win_w_type': 'tukey', 'win_tukey_alpha': 0.5, 'win_min_time': -5.0, 'win_max_time': 10.0,
    'win_min_tau': -5.0, 'win_max_tau': 5.0, 'win_flat_tau_start': -4.0, 'win_flat_tau_end': 4.0,
    'win_sub_baseline': False, 'win_t_base_min': -9.0, 'win_t_base_max': -8.0, 'win_tau_show': 0.0,
    # Tab 5
    'fft2d_Nt': 1024, 'fft2d_Ntau': 512, 'f5_part': 'Amplitude', 'f5_norm': 'None', 'fft2d_norm_floor': 2.0,
    'f5_log': False, 'f5_xmax': 3.0, 'f5_ymax': 3.0, 'f5_negative': False, 'f5_guides': True, 'f5_smooth': False,
    'f5_tf_on': True,
    # Tab 6
    'cs_part': 'Amplitude', 'cs_xaxis': C.CUT_X[0], 'cs_fit_on': False, 'cs_fit_line': '',
    # Tab 7
    'pk_center_t': 1.0, 'pk_center_tau': 1.0, 'pk_part': 'Amplitude', 'pk_span': 1.0, 'pk_cut': 'Along ν_t',
    'pk_min_f': 0.15,
    # Tab 8
    'gauss_center_t': 1.0, 'gauss_center_tau': 1.0, 'gauss_fwhm_t': 0.3, 'gauss_fwhm_tau': 0.3,
    't7_fft_win': 'hann', 't7_tukey_alpha': 0.5, 't7_fft_min_t': -5.0, 't7_fft_max_t': 10.0, 't7_fft_pad': 2,
    'g_norm': 'None', 'g_taus': '0, 1, 2', 'g_freqs': '1.0', 'g_band': 0.05, 'g_dyn_source': 'Kinetics at ν_t',
    'g_dyn_part': 'Amplitude', 'g_env_tmin': -5.0, 'g_env_tmax': 10.0,
    # Tab 9
    'chi_nuA': 1.0, 'chi_nuB': 1.0, 'chi_orders': ['χ(3)'], 'chi_part': 'Amplitude',
}
DEFAULTS = {**IMPORT_DEFAULTS, **ANALYSIS_DEFAULTS}
CONFIG_KEYS = list(ANALYSIS_DEFAULTS) + ['zero_reference', 'time_convention']
SESSION = {'scan': None, 'scan_label': None, 'loaded_folder': None, 'data_version': 0, 'import_msgs': [],
           'cs_table': None, 'cs_ver': 0, 'pk_results': {}}
for _k, _v in SESSION.items():
    if _k not in ss:
        ss[_k] = _v

C.begin_run(DEFAULTS)


def coerce(k, v):
    """A config value with the type of its default (number inputs refuse mixed int / float)."""
    d = ANALYSIS_DEFAULTS.get(k, IMPORT_DEFAULTS.get(k))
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
# HELPERS
# ==========================================
def taus_of(df):
    return [round(float(c), 6) for c in df.columns[1:]]


def tlabel(scan=None):
    scan = scan or ss.scan
    return "t' = t − τ (ps)" if getattr(scan, 'time_convention', 'steady') == 'moving' else "t (ps)"


def nearest(options, v):
    options = list(options)
    return options[int(np.argmin(np.abs(np.asarray(options, float) - float(v))))] if options else v


def trace(df, tau):
    col = C.nearest_col(df, tau)
    return df['time'].values.astype(float), df[col].values.astype(float)


def fft_settings():
    return dict(window=C.window_arg(ss.fft_window_type, ss.fft_tukey_alpha), min_time=float(ss.fft_min_time),
                max_time=float(ss.fft_max_time), pad_power2=int(ss.fft_pad_p2))


def fft1(t, y):
    """[freq, amplitude, phase] of one trace with the FFT settings of Tab 3."""
    return do_fft(np.array([t, y]), **fft_settings())


def set_dynamic_defaults(scan):
    """Defaults that depend on the data: plot and window ranges, still-background window, delay sliders."""
    t = scan.NL['time'].values.astype(float)
    taus = np.asarray(taus_of(scan.NL))
    t_lo, t_hi = float(t.min()), float(t.max())
    lab_t, lab_tau = scan.lab_time_range, scan.lab_tau_range
    tau_lo, tau_hi = float(taus.min()), float(taus.max())
    span = tau_hi - tau_lo
    tau0 = float(nearest(taus, 0.0))
    return {
        't1_min_t': t_lo, 't1_max_t': t_hi, 't1_tau': tau0, 't2_tau': tau0, 'tds_tau': tau0, 'win_tau_show': tau0,
        'still_t_min': round(max(lab_t[0], lab_t[1] - 2.0), 3), 'still_t_max': round(lab_t[1], 3),
        'still_tau_min': round(max(lab_tau[0], lab_tau[1] - 1.0), 3), 'still_tau_max': round(lab_tau[1], 3),
        'fft_min_time': t_lo, 'fft_max_time': t_hi,
        'win_min_time': t_lo, 'win_max_time': t_hi, 'win_min_tau': tau_lo, 'win_max_tau': tau_hi,
        'win_flat_tau_start': round(tau_lo + 0.1 * span, 3), 'win_flat_tau_end': round(tau_hi - 0.1 * span, 3),
        'win_t_base_min': t_lo, 'win_t_base_max': round(t_lo + 1.0, 3),
        't7_fft_min_t': t_lo, 't7_fft_max_t': t_hi, 'g_env_tmin': t_lo, 'g_env_tmax': t_hi,
        'g_taus': ", ".join(f"{v:g}" for v in np.unique(np.round(np.linspace(max(tau_lo, 0.0), tau_hi, 4), 2))),
    }


def pulse_peaks(scan):
    """Frequencies of the largest spectral amplitude of pulses A and B at τ ≈ 0 (for the χ explorer)."""
    out = {}
    for ch in ('A', 'B'):
        t, y = trace(getattr(scan, ch), 0.0)
        f = do_fft(np.array([t, y]), window='hann', pad_power2=12)
        m = f[0] > 0.05
        out[ch] = float(f[0][m][np.argmax(f[1][m])]) if m.any() else 1.0
    return out


def strongest_peak(Z, ft, ftau, x_lo, x_hi, y_lo, y_hi):
    """(ν_t, ν_τ) of the largest |Z| inside the box."""
    mt = (ft >= x_lo) & (ft <= x_hi)
    mtau = (ftau >= y_lo) & (ftau <= y_hi)
    if not mt.any() or not mtau.any():
        return None
    A = np.abs(Z[np.ix_(mtau, mt)])
    if not np.isfinite(A).any():
        return None
    i, j = np.unravel_index(np.nanargmax(A), A.shape)
    return float(ft[mt][j]), float(ftau[mtau][i])


def no_data():
    st.info("👈 Select a folder and a scan in the sidebar, then press **Load data**.")


def fmt_ps(v):
    try:
        return f"{float(v):g} ps"
    except (TypeError, ValueError):
        return str(v)


# ==========================================
# SIDEBAR: DATA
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
    st.sidebar.warning("No 2D scans of the acquisition program (`NAME_A.csv`, `NAME_B.csv`, `NAME_AB.csv`) here."
                       + (f" {n_old} set(s) of old LabVIEW data: open them with the legacy GUIs (2D_legacy/old_data)."
                          if n_old else ""))
if scans:
    preferred = C.preferred_scans(scans)
    ensure_option('imp_scan', scans, preferred[0] if preferred else scans[0])
    W(st.sidebar.selectbox, "Scan", scans, key='imp_scan',
      format_func=lambda n: n + ("" if n in preferred else "  ·  (other set)"),
      help="Each scan's preferred file set (export of the average > export > average > first repetition) is listed "
           "plainly; the other sets of the same scan are marked.")
    if n_old:
        st.sidebar.caption(f"{n_old} set(s) of old LabVIEW data in this folder are not listed (legacy GUIs).")
    c1, c2 = st.sidebar.columns(2)
    W(c1.selectbox, "Time zeros", ['AB max', 'header'], key='zero_reference',
      help="AB max: t = 0 and τ = 0 at the largest |AB|. header: t = 0 at the header's time-zero pixel, τ = 0 at the "
           "stage's Δτ = 0.")
    W(c2.selectbox, "Convention", ['steady', 'moving'], key='time_convention',
      format_func=lambda v: {'steady': 'Steady NL', 'moving': 'Moving NL'}[v],
      help="Steady nonlinearity: t is the lab probe time and pulse A arrives at t ≈ −τ.\n\n"
           "Moving nonlinearity: t' = t − τ, so pulse A and the nonlinear signal stay at the same t' for every τ "
           "(pulse B moves to t' = −τ).")
    refs = ['None'] + C.list_blocks(folder) + [n for n in scans if n != ss.imp_scan]
    ensure_option('imp_ref', refs, 'None')
    W(st.sidebar.selectbox, "Reference for linear THz-TDS (Tab 3)", refs, key='imp_ref',
      help="A block saved by the acquisition program (.npz) or another 2D scan: its A and B traces are the reference "
           "of the transmission (or reflection) in Tab 3. Loaded when chosen.")
if st.sidebar.button("📥 Load data", type="primary", width="stretch", disabled=not scans):
    try:
        cfg_import = {'zero_reference': ss.zero_reference, 'time_convention': ss.time_convention}
        scan = C.load_thz2d_scan(os.path.join(folder, ss.imp_scan), cfg_import)
        ss.scan = scan
        ss.scan_label = ss.imp_scan
        ss.loaded_folder = folder
        ss.data_version += 1
        ss.pk_results = {}
        C.clear_memo()
        pending = set_dynamic_defaults(scan)
        pk = pulse_peaks(scan)
        pending.update(chi_nuA=round(pk['A'], 3), chi_nuB=round(pk['B'], 3))
        msgs = []
        cfg = C.load_config_file(folder)
        if cfg:
            vals, note = C.apply_config(cfg, CONFIG_KEYS, scan.time_convention)
            vals = {k: coerce(k, v) for k, v in vals.items() if k in ANALYSIS_DEFAULTS}
            pending.update(vals)
            msgs.append(f"Loaded {len(vals)} analysis parameters from `{C.CONFIG_NAME}`.")
            if note:
                msgs.append(note)
            if isinstance(cfg.get('cs_table'), list) and cfg.get('time_convention', 'steady') == scan.time_convention:
                ss.cs_table = cfg['cs_table']
                ss.cs_ver += 1
        ss.import_msgs = msgs
        pending['_auto_center'] = True
        rerun_with(pending)
    except Exception as e:      # noqa: BLE001
        st.sidebar.error(f"Import failed: {type(e).__name__}: {e}")

scan = ss.scan
if scan is not None:
    C.apply_view(scan, ss)
    taus_all = np.asarray(taus_of(scan.NL))
    st.sidebar.success(f"**{ss.scan_label}**  \n{len(taus_all)} delays, τ = {taus_all.min():g} … {taus_all.max():g} ps  \n"
                       f"{len(scan.NL)} probe times, {tlabel().split(' (')[0]} = {scan.NL['time'].min():.2f} … "
                       f"{scan.NL['time'].max():.2f} ps  \n{scan.metadata.get('time convention', '')}")
    for m in ss.import_msgs:
        st.sidebar.info(m)

st.sidebar.divider()
st.sidebar.header("2. Configuration")
c1, c2 = st.sidebar.columns(2)
cfg_folder = ss.loaded_folder or folder
if c1.button("💾 Save Config", width="stretch", disabled=not cfg_folder):
    try:
        vals = {k: ss[k] for k in CONFIG_KEYS}
        if ss.cs_table:
            vals['cs_table'] = ss.get('_cs_live') or ss.cs_table
        C.save_config_file(cfg_folder, vals)
        st.sidebar.success(f"Saved `{C.CONFIG_NAME}`.")
    except Exception as e:      # noqa: BLE001
        st.sidebar.error(f"Failed to save config: {e}")
if c2.button("📂 Load Config", width="stretch", disabled=not cfg_folder):
    try:
        cfg = C.load_config_file(cfg_folder)
        if cfg is None:
            st.sidebar.warning(f"No `{C.CONFIG_NAME}` in the data folder.")
        else:
            conv = scan.time_convention if scan is not None else ss.time_convention
            vals, note = C.apply_config(cfg, CONFIG_KEYS, conv)
            vals = {k: coerce(k, v) for k, v in vals.items() if k in ANALYSIS_DEFAULTS}
            ss.import_msgs = [f"Loaded {len(vals)} analysis parameters from `{C.CONFIG_NAME}`."] + ([note] if note else [])
            if scan is not None and (cfg.get('zero_reference', scan.zero) != scan.zero):
                ss.import_msgs.append(f"The config uses the '{cfg.get('zero_reference')}' time zeros: choose them in "
                                      "the sidebar and load the data again to use them.")
            if isinstance(cfg.get('cs_table'), list) and cfg.get('time_convention', 'steady') == conv:
                ss.cs_table = cfg['cs_table']
                ss.cs_ver += 1
            rerun_with(vals)
    except Exception as e:      # noqa: BLE001
        st.sidebar.error(f"Failed to load config: {e}")
st.sidebar.caption(f"`{C.CONFIG_NAME}` in the data folder holds every analysis parameter (shared with the batch GUI).")


# ==========================================
# PROCESSING (cached, recomputed when an input changes)
# ==========================================
P = {}      # results of this run
if scan is not None:
    dv = ss.data_version
    k_nl = [dv, ss.view_background, ss.view_leak, ss.still_bg_apply, ss.still_t_min, ss.still_t_max,
            ss.still_tau_min, ss.still_tau_max]
    NLr, e = memo('nl', k_nl, lambda: C.compute_nl(scan, ss))
    P['nl_err'] = e or (NLr or {}).get('error')
    P['NL'] = NLr['nl'] if NLr else scan.NL
    P['NLr'] = NLr
    k_win = k_nl + [ss[k] for k in ('win_w_type', 'win_tukey_alpha', 'win_min_time', 'win_max_time', 'win_min_tau',
                                    'win_max_tau', 'win_flat_tau_start', 'win_flat_tau_end', 'win_sub_baseline',
                                    'win_t_base_min', 'win_t_base_max')]
    P['win'], P['win_err'] = memo('win', k_win, lambda: C.compute_windowed(P['NL'], ss))
    k_fft = k_win + [ss.fft2d_Nt, ss.fft2d_Ntau]
    if P['win'] is not None:
        P['F'], P['fft_err'] = memo('fft2d', k_fft, lambda: C.compute_fft2d(P['win'], scan, ss))
    else:
        P['F'], P['fft_err'] = None, P['win_err']
    k_pulse = [dv, ss.win_w_type, ss.win_tukey_alpha, ss.win_min_time, ss.win_max_time, ss.fft2d_Nt]
    P['spectra'], _ = memo('pulses', k_pulse, lambda: {ch: C.pulse_spectrum(scan, ch, ss) for ch in ('A', 'B')})

    def norm2d(Z, freq, method=None):
        return C.normalize(Z, method or ss.f5_norm, P['spectra'] or {}, freq, float(ss.fft2d_norm_floor))

    if P['F'] is not None:
        F = P['F']
        k_norm = k_fft + [ss.f5_norm, ss.fft2d_norm_floor] + k_pulse
        P['Zn'], _ = memo('fft2d_norm', k_norm, lambda: norm2d(F['ft'], F['freq_t']))
        k_filt = k_fft + [ss.gauss_center_t, ss.gauss_center_tau, ss.gauss_fwhm_t, ss.gauss_fwhm_tau]
        P['filt'], P['filt_err'] = memo('filt', k_filt, lambda: C.compute_filtered(F, P['win'], scan, ss))
        k_ftf = k_filt + [ss.t7_fft_win, ss.t7_tukey_alpha, ss.t7_fft_min_t, ss.t7_fft_max_t, ss.t7_fft_pad]
        if P['filt'] is not None:
            P['ftf'], P['ftf_err'] = memo('ftf', k_ftf, lambda: C.filtered_tf(P['filt'], scan, ss))
        # centre the peak-width and filter tabs on the strongest peak after loading a scan
        if ss.pop('_auto_center', False):
            pk = strongest_peak(P['Zn'], F['freq_t'], F['freq_tau'], max(ss.pk_min_f, 0.05), ss.f5_xmax, -ss.f5_ymax, ss.f5_ymax)
            if pk is not None:
                rerun_with({'pk_center_t': round(pk[0], 4), 'pk_center_tau': round(pk[1], 4),
                            'gauss_center_t': round(pk[0], 4), 'gauss_center_tau': round(pk[1], 4),
                            'g_freqs': f"{pk[0]:.3g}"})
    P['k_fft'] = k_fft


# ==========================================
# TABS
# ==========================================
tabs = st.tabs(["1\\. Time Domain", "2\\. Background & Leak", "3\\. Linear THz-TDS", "4\\. Windowing", "5\\. 2D FFT",
                "6\\. Cross Sections", "7\\. Peak Widths", "8\\. Gaussian Filter", "9\\. χ Explorer", "10\\. Report & Export"])

# ------------------------------------------------------------------------------------------------- TAB 1
with tabs[0]:
    st.header("1. Time Domain")
    if scan is None:
        no_data()
    else:
        NL = P['NL']
        t, taus, _ = C.df_map(NL)
        md = scan.metadata
        c = st.columns(6)
        c[0].metric("Delays", f"{len(taus)}")
        c[1].metric("τ range", f"{taus.min():g} … {taus.max():g} ps")
        c[2].metric("Delay step", f"{np.median(np.diff(taus)):.3g} ps")
        c[3].metric("Probe step", f"{1e3 * np.median(np.diff(t)):.3g} fs")
        c[4].metric("Max |NL|", f"{np.nanmax(np.abs(NL.iloc[:, 1:].values)):.3g} %")
        c[5].metric("Max |A|, |B|", f"{np.nanmax(np.abs(scan.A.iloc[:, 1:].values)):.3g}, "
                                     f"{np.nanmax(np.abs(scan.B.iloc[:, 1:].values)):.3g} %")
        with st.expander("Scan information (header)"):
            st.dataframe(pd.DataFrame({'Field': list(md), 'Value': [str(v) for v in md.values()]}), hide_index=True,
                         width="stretch")
        if P['nl_err']:
            st.warning(P['nl_err'])

        c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
        W(c1.number_input, f"{tlabel().split(' (')[0]} min (ps)", step=0.5, key='t1_min_t', format="%.2f")
        W(c2.number_input, f"{tlabel().split(' (')[0]} max (ps)", step=0.5, key='t1_max_t', format="%.2f")
        ensure_option('t1_cmap', C.CMAPS, 'bwr')
        W(c3.selectbox, "Colour map", C.CMAPS, key='t1_cmap')
        W(c4.number_input, "NL multiplier (traces)", min_value=0.1, step=1.0, key='t1_nl_mult', format="%.3g",
          help="The NL trace is multiplied by this factor in the trace plot (it is much weaker than the pulses).")
        xr = (float(ss.t1_min_t), float(ss.t1_max_t))
        st.caption("Maps of the analysed data: " + scan.view_note()
                   + (", still background removed" if ss.still_bg_apply and P['NLr'] and P['NLr']['still'] is not None else "")
                   + ". The colour scale of each map is symmetric about zero (99.9th percentile of |value|).")
        cols = st.columns(2)
        for i, (name, df) in enumerate([('A', scan.A), ('B', scan.B), ('AB', scan.AB), ('NL', NL)]):
            x, y, Z = C.df_map(df)
            sel = (x >= xr[0]) & (x <= xr[1])
            lo, hi = C.auto_limits(Z[:, sel] if sel.any() else Z, 'div')
            fig = heatmap(Z, x, y, tlabel(), 'τ (ps)', '%', ss.t1_cmap, lo, hi, title=name, height=380, xr=xr,
                          uirev=f't1_{name}', xunit='ps', yunit='ps')
            fig.add_hline(y=float(ss.t1_tau), line=dict(color='black', width=1, dash='dot'))
            cols[i % 2].plotly_chart(fig, width="stretch", key=f't1_map_{name}')
            C.register_fig(f"Time domain: {name}", fig)

        with st.container(key='t1_sticky'):
            put('t1_tau', nearest(taus, ss.t1_tau))
            W(st.select_slider, "Excitation delay τ", options=list(taus), key='t1_tau', format_func=fmt_ps)
        tau = float(ss.t1_tau)
        fig = go.Figure()
        for ch, df, mult in (('A', scan.A, 1), ('B', scan.B, 1), ('AB', scan.AB, 1), ('NL', NL, float(ss.t1_nl_mult))):
            tt, yy = trace(df, tau)
            name = ch if mult == 1 else f"NL × {mult:g}"
            fig.add_trace(go.Scatter(x=tt, y=yy * mult, name=name, line=dict(color=C.COLORS[ch], width=1.6)))
        fig.update_xaxes(title_text=tlabel(), range=list(xr))
        fig.update_yaxes(title_text="signal (%)")
        base_layout(fig, height=420, title=f"Traces at τ = {tau:g} ps", uirev='t1_traces')
        st.plotly_chart(fig, width="stretch", key='t1_traces')
        C.register_fig("Time domain: traces", fig)

        # amplitude of the pulses and of the NL against τ
        rows = []
        for ch, df in (('A', scan.A), ('B', scan.B), ('NL', NL)):
            _, _, Z = C.df_map(df)
            rows.append((ch, np.nanmax(np.abs(Z), axis=1), np.sqrt(np.nanmean(Z ** 2, axis=1))))
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for ch, pk, rms in rows:
            sec = ch == 'NL'
            fig.add_trace(go.Scatter(x=taus, y=pk, name=f"max |{ch}|", line=dict(color=C.COLORS[ch])), secondary_y=sec)
            if sec:
                fig.add_trace(go.Scatter(x=taus, y=rms, name="RMS NL", line=dict(color=C.COLORS[ch], dash='dot')),
                              secondary_y=True)
        fig.update_xaxes(title_text="τ (ps)")
        fig.update_yaxes(title_text="pulses (%)", secondary_y=False)
        fig.update_yaxes(title_text="NL (%)", secondary_y=True)
        base_layout(fig, height=360, title="Amplitudes against the excitation delay", uirev='t1_amps')
        st.plotly_chart(fig, width="stretch", key='t1_amps')
        st.caption("A drift of max |A| or max |B| with τ points to a change of the pulses during the scan; the NL "
                   "RMS shows where the nonlinear signal lives in τ.")

# ------------------------------------------------------------------------------------------------- TAB 2
with tabs[1]:
    st.header("2. Background & Leak")
    if scan is None:
        no_data()
    else:
        st.markdown(f"**Leaked background:** {scan.background_note}  \n**Pulse-A leak:** {scan.leak_note}")
        c1, c2 = st.columns(2)
        W(c1.toggle, "Leaked background present", key='view_background', disabled=not scan.has_background,
          help="Off: the leaked background (the _bg.csv trace) is removed from AB and NL (default). On: put back.")
        W(c2.toggle, "Pulse-A leak present", key='view_leak', disabled=not scan.has_leak,
          help="Off: the leak removed by the export (NAME_leak.csv) stays removed (default). On: put back.")
        st.caption(f"Data used by every tab: **{scan.view_note()}**.")
        if scan.has_background or scan.has_leak:
            t, taus, _ = C.df_map(scan.NL)
            tau_opts = list(taus)
            put('t2_tau', nearest(tau_opts, ss.t2_tau))
            cols = st.columns(2)
            proc = scan.channel_view('NL', False, False)
            raw = scan.channel_view('NL', scan.has_background, scan.has_leak)
            x, y, Zp = C.df_map(proc)
            _, _, Zr = C.df_map(raw)
            lo, hi = C.auto_limits(Zr - Zp, 'div')
            fig = heatmap(Zr - Zp, x, y, tlabel(), 'τ (ps)', '%', 'bwr', lo, hi, title="Removed (background + leak)",
                          height=380, uirev='t2_removed')
            cols[0].plotly_chart(fig, width="stretch", key='t2_removed')
            with cols[1]:
                W(st.select_slider, "Compare at τ", options=tau_opts, key='t2_tau', format_func=fmt_ps)
                fig = go.Figure()
                for lbl, df, col, dash in (("processed", proc, '#1f77b4', 'solid'), ("as measured", raw, '#7f7f7f', 'dot')):
                    tt, yy = trace(df, ss.t2_tau)
                    fig.add_trace(go.Scatter(x=tt, y=yy, name=lbl, line=dict(color=col, dash=dash)))
                fig.update_xaxes(title_text=tlabel())
                fig.update_yaxes(title_text="NL (%)")
                st.plotly_chart(base_layout(fig, height=320, uirev='t2_cmp'), width="stretch", key='t2_cmp')
            if scan.has_background and getattr(scan, 'bg_df', None) is not None:
                bg = scan.bg_df
                fig = go.Figure()
                for col in bg.columns[1:]:
                    fig.add_trace(go.Scatter(x=bg.iloc[:, 0], y=bg[col], name=str(col)))
                fig.update_xaxes(title_text="lab probe time t (ps)")
                fig.update_yaxes(title_text="%")
                with st.expander("Leaked-background block"):
                    st.plotly_chart(base_layout(fig, height=320, title="Background block (lab time)"), width="stretch",
                                    key='t2_bgblock')

        st.subheader("Still background", help="A background that stays at the same lab probe time for every τ "
                     "(e.g. a leak of pulse B or a scattered pulse), as the B2 window of the old GUIs.")
        st.caption("The NL averaged over the delays of the window (lab probe time t, steady-convention τ) is "
                   "subtracted from every delay, zero outside its probe-time range. Pick a window without nonlinear "
                   "signal (e.g. the last delays, where pulse A no longer overlaps the window).")
        c = st.columns([1.2, 1, 1, 1, 1, 1.1])
        W(c[0].toggle, "Remove still background", key='still_bg_apply')
        W(c[1].number_input, "lab t min (ps)", step=0.1, key='still_t_min', format="%.3f")
        W(c[2].number_input, "lab t max (ps)", step=0.1, key='still_t_max', format="%.3f")
        W(c[3].number_input, "τ min (ps)", step=0.1, key='still_tau_min', format="%.3f")
        W(c[4].number_input, "τ max (ps)", step=0.1, key='still_tau_max', format="%.3f")
        if c[5].button("↺ Default window", width="stretch", help="Last 2 ps of the lab probe time, last ps of τ."):
            d = set_dynamic_defaults(scan)
            rerun_with({k: d[k] for k in ('still_t_min', 'still_t_max', 'still_tau_min', 'still_tau_max')})
        # window drawn on the (lab frame) NL map
        lab_nl = scan.channel_view('NL', scan.view['background'], scan.view['leak'])
        x, y, Z = C.df_map(lab_nl)
        lo, hi = C.auto_limits(Z, 'div')
        fig = heatmap(Z, x, y, tlabel(), 'τ (ps)', '%', 'bwr', lo, hi, title="NL with the still-background window",
                      height=420, uirev='t2_still_map')
        t0_, t1_ = sorted((float(ss.still_t_min), float(ss.still_t_max)))
        u0, u1 = sorted((float(ss.still_tau_min), float(ss.still_tau_max)))
        if scan.time_convention == 'moving':     # window is a parallelogram in t' = t − τ, with τ' = −τ
            xs = [t0_ + u0, t1_ + u0, t1_ + u1, t0_ + u1, t0_ + u0]
            ys = [-u0, -u0, -u1, -u1, -u0]
        else:
            xs, ys = [t0_, t1_, t1_, t0_, t0_], [u0, u0, u1, u1, u0]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines', line=dict(color='black', width=2), name='window',
                                 showlegend=False))
        cols = st.columns([3, 2])
        cols[0].plotly_chart(fig, width="stretch", key='t2_still_map')
        NLr = P['NLr']
        with cols[1]:
            if NLr and NLr['profile'] is not None:
                prof = NLr['profile']
                fig = go.Figure(go.Scatter(x=prof['time'], y=prof.iloc[:, 1], line=dict(color='#9467bd'),
                                           name='still background'))
                fig.update_xaxes(title_text="lab probe time t (ps)")
                fig.update_yaxes(title_text="%")
                st.plotly_chart(base_layout(fig, height=300, title=f"Still background ({NLr['n']} delays averaged)",
                                            has_legend=False), width="stretch", key='t2_profile')
                C.register_fig("Still background", fig)
            elif ss.still_bg_apply:
                st.warning(P['nl_err'] or "No still background computed.")
            else:
                st.info("Switch on **Remove still background** to compute it.")

# ------------------------------------------------------------------------------------------------- TAB 3
with tabs[2]:
    st.header("3. Linear THz-TDS")
    if scan is None:
        no_data()
    else:
        c = st.columns([1.2, 0.8, 1, 1, 0.8, 1])
        ensure_option('fft_window_type', C.WINDOWS, 'hann')
        W(c[0].selectbox, "FFT window", C.WINDOWS, key='fft_window_type')
        W(c[1].number_input, "Tukey α", 0.0, 1.0, step=0.05, key='fft_tukey_alpha', disabled=ss.fft_window_type != 'tukey')
        W(c[2].number_input, "FFT t min (ps)", step=0.5, key='fft_min_time', format="%.2f")
        W(c[3].number_input, "FFT t max (ps)", step=0.5, key='fft_max_time', format="%.2f")
        W(c[4].number_input, "Zero pad 2ⁿ", 1, 16, step=1, key='fft_pad_p2',
          help="Padded to 2ⁿ points (or to the next power of 2 if the trace is longer).")
        W(c[5].number_input, "Max frequency (THz)", 0.5, 50.0, step=0.5, key='tds_max_freq')
        taus = taus_of(scan.NL)
        with st.container(key='t3_sticky'):
            put('tds_tau', nearest(taus, ss.tds_tau))
            c1, c2, c3 = st.columns([4, 1, 1])
            W(c1.select_slider, "Excitation delay τ", options=taus, key='tds_tau', format_func=fmt_ps)
            W(c2.number_input, "NL multiplier", min_value=0.1, step=1.0, key='tds_nl_mult', format="%.3g")
            W(c3.checkbox, "Log amplitude", key='tds_log')
        tau = float(ss.tds_tau)
        fmax = float(ss.tds_max_freq)
        tr = {ch: trace(df, tau) for ch, df in (('A', scan.A), ('B', scan.B), ('AB', scan.AB), ('NL', P['NL']))}
        ffts = {ch: fft1(*tr[ch]) for ch in tr}

        # reference
        ref, ref_err = None, None
        if ss.imp_ref != 'None' and ss.loaded_folder:
            ref, ref_err = memo('ref', [ss.loaded_folder, ss.imp_ref, ss.zero_reference, ss.time_convention],
                                lambda: C.load_reference_scan(os.path.join(ss.loaded_folder, ss.imp_ref),
                                                              {'zero_reference': ss.zero_reference,
                                                               'time_convention': ss.time_convention}))
            if ref_err:
                st.error(f"Reference not loaded: {ref_err}")
        rtr, rfft = {}, {}
        if ref is not None:
            tt = tr['A'][0]
            for ch in ('A', 'B'):
                rt, ry = trace(getattr(ref, ch), tau)     # nearest delay (a block has only one)
                rtr[ch] = (tt, np.interp(tt, rt, ry, left=0.0, right=0.0))   # reference on the scan's time axis
                rfft[ch] = fft1(*rtr[ch])

        # time and spectra
        fig = make_subplots(rows=2, cols=2, subplot_titles=["Pulses A and B", "Spectra of A and B",
                                                            "AB and NL", "Spectra of AB and NL"],
                            vertical_spacing=0.14, horizontal_spacing=0.08)
        mult = float(ss.tds_nl_mult)
        for ch, row in (('A', 1), ('B', 1), ('AB', 2), ('NL', 2)):
            m = mult if ch == 'NL' else 1.0
            nm = ch if m == 1 else f"NL × {m:g}"
            fig.add_trace(go.Scatter(x=tr[ch][0], y=tr[ch][1] * m, name=nm, legendgroup=ch,
                                     line=dict(color=C.COLORS[ch])), row=row, col=1)
            fig.add_trace(go.Scatter(x=ffts[ch][0], y=ffts[ch][1] * m, name=nm, legendgroup=ch, showlegend=False,
                                     line=dict(color=C.COLORS[ch])), row=row, col=2)
        for ch in rtr:
            fig.add_trace(go.Scatter(x=rtr[ch][0], y=rtr[ch][1], name=f"ref {ch}", legendgroup=f"r{ch}",
                                     line=dict(color=C.COLORS[ch], dash='dot', width=1.2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=rfft[ch][0], y=rfft[ch][1], name=f"ref {ch}", legendgroup=f"r{ch}",
                                     showlegend=False, line=dict(color=C.COLORS[ch], dash='dot', width=1.2)), row=1, col=2)
        for r in (1, 2):
            fig.add_vrect(x0=ss.fft_min_time, x1=ss.fft_max_time, fillcolor='gray', opacity=0.06, line_width=0, row=r, col=1)
            fig.update_xaxes(title_text=tlabel(), row=r, col=1)
            fig.update_xaxes(title_text="frequency (THz)", range=[0, fmax], row=r, col=2)
            fig.update_yaxes(title_text="%", row=r, col=1)
            fig.update_yaxes(title_text="|FFT|", type='log' if ss.tds_log else 'linear', row=r, col=2)
        base_layout(fig, height=700, title=f"Traces and spectra at τ = {tau:g} ps", uirev='t3_spec')
        st.plotly_chart(fig, width="stretch", key='t3_spec')
        C.register_fig("Linear: traces and spectra", fig)

        st.subheader("Transmission / reflection")
        if ref is None:
            st.info("Choose a **Reference for linear THz-TDS** in the sidebar (a block .npz or another scan) to get the "
                    "transmission or reflection of pulses A and B.")
        else:
            st.caption(f"Reference: `{ss.imp_ref}`, put on the probe-time axis of the scan. Both are zeroed with the "
                       f"'{ss.zero_reference}' time zeros: use the **header** zeros if the pulse delay between "
                       "reference and sample matters (phase, refractive index).")
            c1, c2, c3 = st.columns([1, 2, 1])
            W(c1.toggle, "Reflection geometry", key='tds_is_reflection')
            fr = np.clip(np.asarray(ss.tds_fit_range, float), 0.05, max(fmax, 0.2))
            put('tds_fit_range', (float(min(fr)), float(max(max(fr), min(fr) + 0.05))))
            W(c2.slider, "Frequency range of the phase fit (THz)", 0.05, max(fmax, 0.2), step=0.05, key='tds_fit_range',
              help="Range used to unwrap the phase (get_T_tds): pick one without absorption lines.")
            W(c3.checkbox, "Remove 2πfΔt (pulse delay)", key='tds_phase_offset')
            T = {}
            for ch in ('A', 'B'):
                try:
                    T[ch] = get_T_tds(np.array(rtr[ch]), rfft[ch], np.array(tr[ch]), ffts[ch],
                                      freqs_for_fit=list(ss.tds_fit_range))
                except Exception as e:      # noqa: BLE001
                    st.error(f"Transmission of pulse {ch}: {e}")
            if T:
                lbl = 'Reflection' if ss.tds_is_reflection else 'Transmission'
                fig = make_subplots(rows=1, cols=2, subplot_titles=[f"|{lbl[0]}|", "phase (rad)"])
                for ch, Tc in T.items():
                    f = Tc[0]
                    dt = (tr[ch][0][np.argmax(tr[ch][1])] - rtr[ch][0][np.argmax(rtr[ch][1])]) if ss.tds_phase_offset else 0.0
                    m = f <= fmax
                    fig.add_trace(go.Scatter(x=f[m], y=Tc[1][m], name=f"pulse {ch}", line=dict(color=C.COLORS[ch])), 1, 1)
                    fig.add_trace(go.Scatter(x=f[m], y=(Tc[2] - 2 * np.pi * f * dt)[m], name=f"pulse {ch}", showlegend=False,
                                             line=dict(color=C.COLORS[ch], dash='dash')), 1, 2)
                fig.update_xaxes(title_text="frequency (THz)", range=[0, fmax])
                st.plotly_chart(base_layout(fig, height=400, title=f"{lbl} at τ = {tau:g} ps", uirev='t3_T'),
                                width="stretch", key='t3_T')
                C.register_fig(f"Linear: {lbl.lower()}", fig)

                curves = {}
                c_light = 29.9792458    # cm/ps
                fig = make_subplots(rows=1, cols=2 if ss.tds_is_reflection else 1,
                                    subplot_titles=["refractive index n", "absorption α (cm⁻¹)"] if ss.tds_is_reflection else None)
                for ch, Tc in T.items():
                    f = Tc[0]
                    m = (f > 0) & (f <= fmax)
                    if ss.tds_is_reflection:
                        R, phi = Tc[1], Tc[2]
                        den = 1 + R ** 2 - 2 * R * np.cos(phi)
                        den = np.where(den == 0, np.nan, den)
                        n = (1 - R ** 2) / den
                        alpha = (4 * np.pi * f / c_light) * (2 * R * np.sin(phi) / den)
                        fig.add_trace(go.Scatter(x=f[m], y=n[m], name=f"pulse {ch}", line=dict(color=C.COLORS[ch])), 1, 1)
                        fig.add_trace(go.Scatter(x=f[m], y=alpha[m], name=f"pulse {ch}", showlegend=False,
                                                 line=dict(color=C.COLORS[ch])), 1, 2)
                        curves[f"α, pulse {ch}"] = (f[m], alpha[m], "α (cm⁻¹)")
                        curves[f"n, pulse {ch}"] = (f[m], n[m], "n")
                    else:
                        ab = -np.log(np.clip(Tc[1], 1e-10, None))
                        fig.add_trace(go.Scatter(x=f[m], y=ab[m], name=f"pulse {ch}", line=dict(color=C.COLORS[ch])))
                        curves[f"Absorption, pulse {ch}"] = (f[m], ab[m], "−ln|T|")
                fig.update_xaxes(title_text="frequency (THz)", range=[0, fmax])
                if not ss.tds_is_reflection:
                    fig.update_yaxes(title_text="−ln|T|  (∝ α·d for a thick slab)")
                st.plotly_chart(base_layout(fig, height=400, title="Optical constants (thick slab, normal incidence)"
                                            if ss.tds_is_reflection else "Absorption", uirev='t3_abs'),
                                width="stretch", key='t3_abs')
                C.register_fig("Linear: absorption", fig)
                csv_df = pd.DataFrame({'freq (THz)': T[list(T)[0]][0]})
                for ch, Tc in T.items():
                    csv_df[f'|{lbl[0]}| {ch}'] = Tc[1]
                    csv_df[f'phase {ch} (rad)'] = Tc[2]
                C.csv_download(st, f"📥 {lbl} (CSV)", csv_df, f"{ss.scan_label}_{lbl.lower()}_tau{tau:g}.csv", 't3_dl')

                with st.expander("📈 Peak fit of the absorption (line positions and widths)", expanded=bool(ss.tds_fit_on)):
                    W(st.toggle, "Fit", key='tds_fit_on')
                    if ss.tds_fit_on:
                        names = list(curves)
                        ensure_option('tds_fit_curve', names)
                        W(st.selectbox, "Curve", names, key='tds_fit_curve')
                        x, y, ylab = curves[ss.tds_fit_curve]
                        C.peak_fit_panel('tdsfit', x, y, "frequency (THz)", ylab, title=ss.tds_fit_curve,
                                         x_default=(0.2, min(fmax, float(np.nanmax(x)))))

# ------------------------------------------------------------------------------------------------- TAB 4
with tabs[3]:
    st.header("4. Windowing")
    if scan is None:
        no_data()
    else:
        st.caption("The NL is multiplied by a window along the probe time t (a standard window between t min and "
                   "t max) and a flat-top cosine taper along τ (rising from τ min to the flat start, falling from the "
                   "flat end to τ max) before the 2D FFT. A baseline (mean over its t range) can be subtracted first.")
        c = st.columns(4)
        ensure_option('win_w_type', C.T_WINDOWS, 'tukey')
        W(c[0].selectbox, "Window along t", C.T_WINDOWS, key='win_w_type')
        W(c[1].number_input, "Tukey α", 0.0, 1.0, step=0.05, key='win_tukey_alpha', disabled=ss.win_w_type != 'tukey')
        W(c[2].number_input, "t min (ps)", step=0.5, key='win_min_time', format="%.2f")
        W(c[3].number_input, "t max (ps)", step=0.5, key='win_max_time', format="%.2f")
        c = st.columns(4)
        W(c[0].number_input, "τ min (ps)", step=0.1, key='win_min_tau', format="%.2f")
        W(c[1].number_input, "flat from τ (ps)", step=0.1, key='win_flat_tau_start', format="%.2f")
        W(c[2].number_input, "flat to τ (ps)", step=0.1, key='win_flat_tau_end', format="%.2f")
        W(c[3].number_input, "τ max (ps)", step=0.1, key='win_max_tau', format="%.2f")
        c = st.columns(4)
        W(c[0].checkbox, "Subtract baseline", key='win_sub_baseline')
        W(c[1].number_input, "baseline t from (ps)", step=0.5, key='win_t_base_min', format="%.2f",
          disabled=not ss.win_sub_baseline)
        W(c[2].number_input, "baseline t to (ps)", step=0.5, key='win_t_base_max', format="%.2f",
          disabled=not ss.win_sub_baseline)
        if c[3].button("↺ Full range", width="stretch"):
            d = set_dynamic_defaults(scan)
            rerun_with({k: d[k] for k in d if k.startswith('win_')})
        if P['win_err']:
            st.error(f"Windowing failed: {P['win_err']}")
        elif P['win'] is not None:
            cols = st.columns(2)
            x, y, Z0 = C.df_map(P['NL'])
            _, _, Zw = C.df_map(P['win'])
            lo, hi = C.auto_limits(Z0, 'div')
            for col, Z, nm in ((cols[0], Z0, "NL before windowing"), (cols[1], Zw, "NL after windowing")):
                fig = heatmap(Z, x, y, tlabel(), 'τ (ps)', '%', 'bwr', lo, hi, title=nm, height=400, uirev=f't4_{nm}')
                col.plotly_chart(fig, width="stretch", key=f't4_{nm}')
            C.register_fig("Windowed NL", fig)
            wt, wtau = C.window_profiles(P['NL'], ss)
            put('win_tau_show', nearest(list(y), ss.win_tau_show))
            W(st.select_slider, "Trace at τ", options=list(y), key='win_tau_show', format_func=fmt_ps)
            fig = make_subplots(rows=1, cols=2, subplot_titles=["along t", "along τ"],
                                specs=[[{"secondary_y": True}, {}]])
            t0, y0 = trace(P['NL'], ss.win_tau_show)
            _, y1 = trace(P['win'], ss.win_tau_show)
            fig.add_trace(go.Scatter(x=t0, y=y0, name="NL", line=dict(color=C.COLORS['NL'])), 1, 1, secondary_y=False)
            fig.add_trace(go.Scatter(x=t0, y=y1, name="windowed NL", line=dict(color=C.COLORS['data'])), 1, 1, secondary_y=False)
            fig.add_trace(go.Scatter(x=x, y=wt, name="window", line=dict(color='black', dash='dash')), 1, 1, secondary_y=True)
            fig.add_trace(go.Scatter(x=y, y=wtau, name="window", showlegend=False, line=dict(color='black', dash='dash')), 1, 2)
            fig.add_vline(x=float(ss.win_tau_show), line=dict(color='gray', dash='dot'), row=1, col=2)
            fig.update_xaxes(title_text=tlabel(), row=1, col=1)
            fig.update_xaxes(title_text="τ (ps)", row=1, col=2)
            fig.update_yaxes(title_text="%", row=1, col=1, secondary_y=False)
            fig.update_yaxes(title_text="window", range=[0, 1.05], row=1, col=1, secondary_y=True)
            fig.update_yaxes(title_text="window", range=[0, 1.05], row=1, col=2)
            st.plotly_chart(base_layout(fig, height=380, title="Window profiles", uirev='t4_prof'), width="stretch", key='t4_prof')

# ------------------------------------------------------------------------------------------------- TAB 5
with tabs[4]:
    st.header("5. 2D FFT")
    if scan is None:
        no_data()
    elif P.get('F') is None:
        st.error(f"2D FFT failed: {P.get('fft_err')}")
    else:
        F = P['F']
        c = st.columns([1, 1, 1.2, 1.4, 1])
        opts = C.pow2_options(64, 16384)
        for k in ('fft2d_Nt', 'fft2d_Ntau'):
            put(k, nearest(opts, ss[k]))
        W(c[0].selectbox, "N along t", opts, key='fft2d_Nt', help="Points of the zero-padded FFT along t.")
        W(c[1].selectbox, "N along τ", opts, key='fft2d_Ntau', help="Points of the zero-padded FFT along τ.")
        W(c[2].selectbox, "Show", C.PARTS, key='f5_part')
        W(c[3].selectbox, "Normalization", C.NORMS, key='f5_norm',
          help="Pulse FFT: the 2D spectrum divided by the spectrum of pulse A or B along ν_t (×2, as the legacy GUIs), "
               "i.e. a nonlinear response function. The pulse that stays at the same probe time is averaged over τ; "
               "the one that moves is taken at τ = 0. Pulse power: divided by Σ|P(ν)|.")
        W(c[4].number_input, "Floor (% of max)", 0.0, 50.0, step=0.5, key='fft2d_norm_floor',
          disabled='FFT' not in ss.f5_norm, help="Where the pulse amplitude is below this fraction of its maximum the "
                                                 "normalized spectrum is blanked (avoids dividing by noise).")
        c = st.columns([1, 1, 1, 1, 1, 1])
        W(c[0].number_input, "ν_t max (THz)", 0.2, 50.0, step=0.5, key='f5_xmax')
        W(c[1].number_input, "|ν_τ| max (THz)", 0.2, 50.0, step=0.5, key='f5_ymax')
        W(c[2].checkbox, "Negative ν_t", key='f5_negative', help="The map is point-symmetric: Z(−ν) = Z(ν)*.")
        W(c[3].checkbox, "Log₁₀ scale", key='f5_log', disabled=ss.f5_part == 'Phase')
        W(c[4].checkbox, "Guide lines", key='f5_guides', help="ν_τ = 0, ±ν_t, 2ν_t.")
        W(c[5].checkbox, "Smooth", key='f5_smooth')
        Zn = P['Zn']
        Z = C.part_of(Zn, ss.f5_part)
        log = ss.f5_log and ss.f5_part != 'Phase'
        if log:
            Z = C.log_of(Z)
        xr = (-float(ss.f5_xmax) if ss.f5_negative else 0.0, float(ss.f5_xmax))
        yr = (-float(ss.f5_ymax), float(ss.f5_ymax))
        mt = (F['freq_t'] >= xr[0]) & (F['freq_t'] <= xr[1])
        mtau = (F['freq_tau'] >= yr[0]) & (F['freq_tau'] <= yr[1])
        kind = C.limit_kind(ss.f5_part, log=log)
        cmap, lo, hi = C.color_controls('f5c', Z[np.ix_(mtau, mt)], kind, C.default_cmap(ss.f5_part))
        zl = ("log₁₀ " if log else "") + ss.f5_part.lower() + ("" if ss.f5_norm == 'None' else " (normalized)")
        fig = heatmap(Z, F['freq_t'], F['freq_tau'], "probe frequency ν_t (THz)", "excitation frequency ν_τ (THz)", zl,
                      cmap, lo, hi, title=f"2D spectrum · {ss.scan_label}", height=620, xr=xr, yr=yr, uirev='t5_map',
                      xunit='THz', yunit='THz', smooth=ss.f5_smooth)
        if ss.f5_guides:
            C.add_guides(fig, xr[1], yr[1], color='white' if kind == 'seq' else 'black')
        fig.update_yaxes(scaleanchor=None)
        cols = st.columns([3, 2])
        cols[0].plotly_chart(fig, width="stretch", key='t5_map')
        C.register_fig("2D spectrum", fig)
        with cols[1]:
            # projections of |Z|
            A = np.abs(Zn)
            fp = F['freq_t'] >= 0
            pr_t = np.nansum(A[np.ix_(mtau, fp)], axis=0)
            pr_tau = np.nansum(A[np.ix_(mtau, fp & mt)], axis=1)
            fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2)
            fig.add_trace(go.Scatter(x=F['freq_t'][fp], y=pr_t, name="Σ over ν_τ", line=dict(color='#1f77b4')), 1, 1)
            fig.add_trace(go.Scatter(x=F['freq_tau'][mtau], y=pr_tau, name="Σ over ν_t > 0", line=dict(color='#d62728')), 2, 1)
            fig.update_xaxes(title_text="ν_t (THz)", range=[0, xr[1]], row=1, col=1)
            fig.update_xaxes(title_text="ν_τ (THz)", range=list(yr), row=2, col=1)
            st.plotly_chart(base_layout(fig, height=520, title="Projections of the amplitude", uirev='t5_proj'),
                            width="stretch", key='t5_proj')
            C.register_fig("2D spectrum projections", fig)
            t_, tau_ = P['win']['time'].values, np.asarray(taus_of(P['win']))
            st.caption(f"Resolution (no padding): Δν_t = {1 / np.ptp(t_):.3g} THz, Δν_τ = {1 / np.ptp(tau_):.3g} THz. "
                       f"Nyquist: ν_t ≤ {0.5 / np.median(np.diff(t_)):.3g} THz, ν_τ ≤ {0.5 / np.median(np.diff(tau_)):.3g} THz. "
                       f"Grid: {len(F['freq_t'])} × {len(F['freq_tau'])} points.")
        exp_df = pd.DataFrame(C.part_of(Zn, ss.f5_part)[np.ix_(mtau, mt)], index=F['freq_tau'][mtau],
                              columns=F['freq_t'][mt])
        exp_df.index.name = 'nu_tau (THz) \\ nu_t (THz)'
        st.download_button("📥 Shown 2D spectrum (CSV)", exp_df.to_csv(), file_name=f"{ss.scan_label}_2Dspectrum.csv",
                           mime="text/csv", key='t5_dl')

        st.subheader("Time-frequency map", help="FFT of the NL along the probe time at every τ, with the FFT settings "
                     "of Tab 3 (window, range, padding), normalized as the 2D spectrum.")
        W(st.toggle, "Show", key='f5_tf_on')
        if ss.f5_tf_on:
            k_tf = P['k_fft'][:8] + [ss.fft_window_type, ss.fft_tukey_alpha, ss.fft_min_time, ss.fft_max_time,
                                     ss.fft_pad_p2, ss.f5_norm, ss.fft2d_norm_floor]
            tfm, e = memo('tf_map', k_tf, lambda: C.complex_fft_all(P['NL'], **{
                'window': fft_settings()['window'], 'tmin': float(ss.fft_min_time), 'tmax': float(ss.fft_max_time),
                'pad': int(ss.fft_pad_p2)}))
            if e:
                st.error(e)
            else:
                f_, Ztf = tfm
                Ztf = norm2d(Ztf, f_)
                Zp = C.part_of(Ztf, ss.f5_part)
                if log:
                    Zp = C.log_of(Zp)
                taus_ = np.asarray(taus_of(P['NL']))
                mf = (f_ >= 0) & (f_ <= xr[1])
                lo2, hi2 = C.auto_limits(Zp[:, mf], kind)
                fig = heatmap(Zp, f_, taus_, "probe frequency ν_t (THz)", "τ (ps)", zl, cmap, lo2, hi2,
                              title="Time-frequency map of the NL", height=480, xr=(0, xr[1]), uirev='t5_tf',
                              xunit='THz', yunit='ps', smooth=ss.f5_smooth)
                st.plotly_chart(fig, width="stretch", key='t5_tf')
                C.register_fig("Time-frequency map", fig)

# ------------------------------------------------------------------------------------------------- TAB 6
LINE_PRESETS = [
    {'Show': True, 'Name': 'ν_τ = 0', 'Type': C.LINE_TYPES[0], 'm': 0.0, 'b': 0.0, 'c': 0.0},
    {'Show': True, 'Name': 'ν_τ = ν_t', 'Type': C.LINE_TYPES[0], 'm': 1.0, 'b': 0.0, 'c': 0.0},
    {'Show': False, 'Name': 'ν_τ = −ν_t', 'Type': C.LINE_TYPES[0], 'm': -1.0, 'b': 0.0, 'c': 0.0},
    {'Show': False, 'Name': 'ν_τ = 2ν_t', 'Type': C.LINE_TYPES[0], 'm': 2.0, 'b': 0.0, 'c': 0.0},
    {'Show': False, 'Name': 'ν_t = 1 THz', 'Type': C.LINE_TYPES[1], 'm': 0.0, 'b': 0.0, 'c': 1.0},
]
with tabs[5]:
    st.header("6. Cross Sections")
    if scan is None:
        no_data()
    elif P.get('F') is None:
        st.error("No 2D FFT (Tab 5).")
    else:
        F = P['F']
        st.caption("Cuts of the 2D spectrum (with the normalization of Tab 5) along lines ν_τ = m·ν_t + b or "
                   "ν_t = c. Edit the table: add rows, untick **Show** to hide a line.")
        if not ss.cs_table:
            ss.cs_table = [dict(r) for r in LINE_PRESETS]
        c1, c2 = st.columns([3, 1])
        with c1:
            ed = st.data_editor(pd.DataFrame(ss.cs_table), key=f"cs_editor_{ss.cs_ver}", num_rows="dynamic",
                                hide_index=True, width="stretch",
                                column_config={'Type': st.column_config.SelectboxColumn(options=C.LINE_TYPES, required=True),
                                               'Show': st.column_config.CheckboxColumn(default=True),
                                               'm': st.column_config.NumberColumn(format="%.3f", default=1.0),
                                               'b': st.column_config.NumberColumn("b (THz)", format="%.3f", default=0.0),
                                               'c': st.column_config.NumberColumn("c (THz)", format="%.3f", default=1.0)})
        lines = []
        for r in ed.to_dict('records'):
            r = {k: (v if not (isinstance(v, float) and np.isnan(v)) else None) for k, v in r.items()}
            if r.get('Type') not in C.LINE_TYPES:
                r['Type'] = C.LINE_TYPES[0]
            for k_, d_ in (('m', 0.0), ('b', 0.0), ('c', 1.0)):
                r[k_] = float(r[k_]) if r.get(k_) is not None else d_
            r['Name'] = r.get('Name') or (f"ν_τ = {r['m']:g}ν_t + {r['b']:g}" if r['Type'] == C.LINE_TYPES[0]
                                          else f"ν_t = {r['c']:g}")
            r['Show'] = bool(r.get('Show', True))
            lines.append(r)
        ss['_cs_live'] = lines
        with c2:
            W(st.selectbox, "Value", C.PARTS, key='cs_part')
            W(st.radio, "Cut x axis", C.CUT_X, key='cs_xaxis', help="For ν_τ = m·ν_t + b lines. Vertical lines always use ν_τ.")
            if st.button("↺ Preset lines", width="stretch"):
                ss.cs_table = [dict(r) for r in LINE_PRESETS]
                ss.cs_ver += 1
                rerun_with()
        shown = [r for r in lines if r['Show']]
        colors = C.sequence_colors(max(len(shown), 1), 'tab10' if len(shown) <= 10 else 'viridis', end=1.0) \
            if len(shown) > 1 else ['#d62728']
        Zn = P['Zn']
        xr = (0.0, float(ss.f5_xmax))
        yr = (-float(ss.f5_ymax), float(ss.f5_ymax))
        Zmap = np.abs(Zn)
        cols = st.columns([1, 1])
        fig = heatmap(Zmap, F['freq_t'], F['freq_tau'], "ν_t (THz)", "ν_τ (THz)", "amplitude", ss.get('f5c_cmap', 'jet'),
                      None, None, title="Lines on the 2D amplitude", height=520, xr=xr, yr=yr, uirev='t6_map',
                      xunit='THz', yunit='THz')
        cuts = {}
        figc = go.Figure()
        for r, col in zip(shown, colors):
            line = {'type': r['Type'], 'm': r['m'], 'b': r['b'], 'c': r['c']}
            vt, vtau = C.line_points(line, F['freq_t'], F['freq_tau'], xr)
            fig.add_trace(go.Scatter(x=vt, y=vtau, mode='lines', name=r['Name'], line=dict(color=col, width=2)))
            x, z = C.line_cut(Zn, F['freq_t'], F['freq_tau'], line, ss.cs_xaxis, xr)
            if len(x) == 0:
                continue
            y = C.part_of(z, ss.cs_part)
            cuts[r['Name']] = (x, y)
            figc.add_trace(go.Scatter(x=x, y=y, name=r['Name'], line=dict(color=col)))
        fig.update_layout(showlegend=False)
        cols[0].plotly_chart(fig, width="stretch", key='t6_map')
        any_vertical = any(r['Type'] == C.LINE_TYPES[1] for r in shown)
        xl = "ν_τ (THz)" if (ss.cs_xaxis == C.CUT_X[1] or (any_vertical and len(shown) == 1)) else "ν_t (THz)"
        figc.update_xaxes(title_text=xl + (" (vertical lines: ν_τ)" if any_vertical and xl.startswith("ν_t") else ""))
        figc.update_yaxes(title_text=ss.cs_part.lower())
        cols[1].plotly_chart(base_layout(figc, height=520, title="Cross sections", uirev='t6_cuts'), width="stretch",
                             key='t6_cuts')
        C.register_fig("Cross sections: lines", fig)
        C.register_fig("Cross sections", figc)
        if cuts:
            exp = pd.concat([pd.DataFrame({f"{n} x (THz)": v[0], f"{n} {ss.cs_part}": v[1]}) for n, v in cuts.items()], axis=1)
            C.csv_download(st, "📥 Cross sections (CSV)", exp, f"{ss.scan_label}_cross_sections.csv", 't6_dl')
            with st.expander("📈 Peak fit of a cross section", expanded=bool(ss.cs_fit_on)):
                W(st.toggle, "Fit", key='cs_fit_on')
                if ss.cs_fit_on:
                    ensure_option('cs_fit_line', list(cuts))
                    W(st.selectbox, "Cross section", list(cuts), key='cs_fit_line')
                    x, y = cuts[ss.cs_fit_line]
                    C.peak_fit_panel('csfit', x, y, xl, ss.cs_part.lower(), title=ss.cs_fit_line,
                                     defaults={'sign': 'Positive' if ss.cs_part == 'Amplitude' else 'Either'})

# ------------------------------------------------------------------------------------------------- TAB 7
PK_CUTS = ['Along ν_t', 'Along ν_τ', 'Diagonal', 'Anti-diagonal']
with tabs[6]:
    st.header("7. Peak Widths")
    if scan is None:
        no_data()
    elif P.get('F') is None:
        st.error("No 2D FFT (Tab 5).")
    else:
        F = P['F']
        Zn = P['Zn']
        st.caption("Four cuts through one peak of the 2D spectrum (normalized as in Tab 5): along ν_t (ν_τ fixed), "
                   "along ν_τ (ν_t fixed), and along the diagonal and anti-diagonal through the peak (x = signed "
                   "distance from the peak, in THz). Each cut is fitted with a line shape: its FWHM is the width of "
                   "the peak in that direction.")
        c = st.columns([1, 1, 1, 1, 1, 1.9])
        W(c[0].number_input, "Peak ν_t (THz)", step=0.01, key='pk_center_t', format="%.4f")
        W(c[1].number_input, "Peak ν_τ (THz)", step=0.01, key='pk_center_tau', format="%.4f")
        W(c[2].number_input, "Half span (THz)", 0.05, 10.0, step=0.05, key='pk_span',
          help="The cuts run from −span to +span about the peak.")
        W(c[3].selectbox, "Value", C.PARTS[:3], key='pk_part')
        W(c[4].number_input, "Search ν_t ≥ (THz)", 0.0, 10.0, step=0.05, key='pk_min_f',
          help="The strongest-peak search ignores lower probe frequencies (the low-frequency background).")
        with c[5]:
            st.write("")
            b1, b2 = st.columns(2)
            if b1.button("🎯 Strongest", help="Moves the centre to the strongest peak shown in Tab 5 (ν_t ≥ search).",
                         width="stretch"):
                pk = strongest_peak(Zn, F['freq_t'], F['freq_tau'], ss.pk_min_f, ss.f5_xmax, -ss.f5_ymax, ss.f5_ymax)
                if pk:
                    rerun_with({'pk_center_t': round(pk[0], 4), 'pk_center_tau': round(pk[1], 4)})
            if b2.button("⌖ Local max", help="Moves the centre to the largest amplitude within ± half span.",
                         width="stretch"):
                s_ = float(ss.pk_span)
                pk = strongest_peak(Zn, F['freq_t'], F['freq_tau'], ss.pk_center_t - s_, ss.pk_center_t + s_,
                                    ss.pk_center_tau - s_, ss.pk_center_tau + s_)
                if pk:
                    rerun_with({'pk_center_t': round(pk[0], 4), 'pk_center_tau': round(pk[1], 4)})
        ct, ctau, sp = float(ss.pk_center_t), float(ss.pk_center_tau), float(ss.pk_span)
        s = np.linspace(-sp, sp, 401)
        dirs = {'Along ν_t': (1.0, 0.0), 'Along ν_τ': (0.0, 1.0), 'Diagonal': (1 / np.sqrt(2), 1 / np.sqrt(2)),
                'Anti-diagonal': (1 / np.sqrt(2), -1 / np.sqrt(2))}
        pk_cuts = {}
        for nm, (ux, uy) in dirs.items():
            z = C.sample_map(Zn, F['freq_t'], F['freq_tau'], ct + s * ux, ctau + s * uy)
            x = ct + s if nm == 'Along ν_t' else (ctau + s if nm == 'Along ν_τ' else s)
            pk_cuts[nm] = (x, C.part_of(z, ss.pk_part), (ct + s * ux, ctau + s * uy))
        cols = st.columns([1, 1])
        span_map = max(2.5 * sp, 0.5)
        fig = heatmap(np.abs(Zn), F['freq_t'], F['freq_tau'], "ν_t (THz)", "ν_τ (THz)", "amplitude",
                      ss.get('f5c_cmap', 'jet'), None, None, title="Peak and cuts", height=470,
                      xr=(max(ct - span_map, F['freq_t'].min()), ct + span_map), yr=(ctau - span_map, ctau + span_map),
                      uirev=f't7_map_{ct}_{ctau}', xunit='THz', yunit='THz')
        cut_colors = dict(zip(PK_CUTS, ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']))
        for nm, (_, _, (px, py)) in pk_cuts.items():
            fig.add_trace(go.Scatter(x=px, y=py, mode='lines', name=nm, line=dict(color=cut_colors[nm], width=2)))
        fig.add_trace(go.Scatter(x=[ct], y=[ctau], mode='markers', marker=dict(symbol='x', size=11, color='white'),
                                 name='centre', showlegend=False))
        cols[0].plotly_chart(fig, width="stretch", key='t7_map')
        C.register_fig("Peak widths: cuts", fig)
        figc = make_subplots(rows=2, cols=2, vertical_spacing=0.17,
                             subplot_titles=["along ν_t: ν_t (THz)", "along ν_τ: ν_τ (THz)",
                                             "diagonal: distance (THz)", "anti-diagonal: distance (THz)"])
        for i, nm in enumerate(PK_CUTS):
            x, y, _ = pk_cuts[nm]
            figc.add_trace(go.Scatter(x=x, y=y, name=nm, line=dict(color=cut_colors[nm]), showlegend=False),
                           i // 2 + 1, i % 2 + 1)
            res = ss.pk_results.get(nm)
            if res is not None and res.get('key') == [ct, ctau, sp, ss.pk_part]:
                figc.add_trace(go.Scatter(x=x, y=res['curve'](x), line=dict(color='black', dash='dash', width=1.5),
                                          showlegend=False), i // 2 + 1, i % 2 + 1)
        cols[1].plotly_chart(base_layout(figc, height=470, title="Cuts (dashed: fits)", has_legend=False,
                                         uirev='t7_cuts'), width="stretch", key='t7_cuts')
        C.register_fig("Peak widths: cut profiles", figc)

        st.subheader("Line-shape fit")
        ensure_option('pk_cut', PK_CUTS)
        W(st.radio, "Cut", PK_CUTS, key='pk_cut', horizontal=True)
        nm = ss.pk_cut or PK_CUTS[0]
        x, y, _ = pk_cuts[nm]
        xl = {"Along ν_t": "ν_t (THz)", "Along ν_τ": "ν_τ (THz)"}.get(nm, "distance from the peak (THz)")
        res = C.peak_fit_panel(f"pk_{PK_CUTS.index(nm)}", x, y, xl, ss.pk_part.lower(), title=f"{nm} through "
                               f"({ct:.3g}, {ctau:.3g}) THz", defaults={'sign': 'Positive' if ss.pk_part == 'Amplitude' else 'Either'})
        if res is not None:
            res['key'] = [ct, ctau, sp, ss.pk_part]
            ss.pk_results[nm] = res
        rows = []
        for nm_ in PK_CUTS:
            r = ss.pk_results.get(nm_)
            if r is None or r.get('key') != [ct, ctau, sp, ss.pk_part]:
                continue
            for pk in r['table']:
                rows.append({'Cut': nm_, 'Peak': pk['peak'], 'Line shape': r['shape'], 'Centre': pk['centre'],
                             'FWHM (THz)': pk['fwhm'], '± FWHM': pk['fwhm_err'], 'R²': r['r2']})
        if rows:
            st.markdown("**Widths of this peak** (fits of the cuts fitted so far; pick another cut above to fit it)")
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.4g") for k in ('Centre', 'FWHM (THz)', '± FWHM', 'R²')})
            fw = {r['Cut']: r['FWHM (THz)'] for r in rows if r['Peak'] == 1}
            notes = []
            if 'Anti-diagonal' in fw:
                g = fw['Anti-diagonal']
                notes.append(f"Anti-diagonal FWHM {g:.3g} THz → homogeneous T₂ = 1/(πΓ) ≈ {1 / (np.pi * g):.3g} ps "
                             "(for a peak elongated along the diagonal)")
            if 'Diagonal' in fw and 'Anti-diagonal' in fw:
                notes.append(f"diagonal / anti-diagonal width ratio {fw['Diagonal'] / fw['Anti-diagonal']:.3g} "
                             "(≫ 1: inhomogeneous broadening, ≈ 1: homogeneous)")
            if 'Along ν_t' in fw:
                notes.append(f"Δν_t = {fw['Along ν_t']:.3g} THz ↔ {1 / (np.pi * fw['Along ν_t']):.3g} ps decay along t")
            if notes:
                st.caption(" · ".join(notes) + ". Widths are limited by the resolution of Tab 5 and broadened by the windows of Tab 4.")
            C.csv_download(st, "📥 Peak widths (CSV)", df, f"{ss.scan_label}_peak_widths.csv", 't7_dl')

# ------------------------------------------------------------------------------------------------- TAB 8
with tabs[7]:
    st.header("8. Gaussian Filter")
    if scan is None:
        no_data()
    elif P.get('F') is None:
        st.error("No 2D FFT (Tab 5).")
    else:
        F = P['F']
        st.caption("A 2D Gaussian (and its mirror at −ν) selects one peak of the 2D spectrum; the inverse FFT gives "
                   "the part of the NL that oscillates at those frequencies. Its FFT along t at every τ shows how the "
                   "selected signal evolves with the excitation delay.")
        c = st.columns([1, 1, 1, 1, 1.6])
        W(c[0].number_input, "Centre ν_t (THz)", step=0.01, key='gauss_center_t', format="%.4f")
        W(c[1].number_input, "Centre ν_τ (THz)", step=0.01, key='gauss_center_tau', format="%.4f")
        W(c[2].number_input, "FWHM ν_t (THz)", 0.005, 20.0, step=0.01, key='gauss_fwhm_t', format="%.4f")
        W(c[3].number_input, "FWHM ν_τ (THz)", 0.005, 20.0, step=0.01, key='gauss_fwhm_tau', format="%.4f")
        with c[4]:
            st.write("")
            b1, b2 = st.columns(2)
            if b1.button("🎯 Strongest", key='g_strongest', width="stretch", help="Centre on the strongest peak (ν_t ≥ "
                         "the search limit of Tab 7)."):
                pk = strongest_peak(P['Zn'], F['freq_t'], F['freq_tau'], ss.pk_min_f, ss.f5_xmax, -ss.f5_ymax, ss.f5_ymax)
                if pk:
                    rerun_with({'gauss_center_t': round(pk[0], 4), 'gauss_center_tau': round(pk[1], 4)})
            if b2.button("← Tab 7", width="stretch", help="Centre on the peak of Tab 7, FWHM from its fits."):
                pend = {'gauss_center_t': float(ss.pk_center_t), 'gauss_center_tau': float(ss.pk_center_tau)}
                for cut, key in (('Along ν_t', 'gauss_fwhm_t'), ('Along ν_τ', 'gauss_fwhm_tau')):
                    r = ss.pk_results.get(cut)
                    if r is not None and r['table']:
                        pend[key] = round(float(2 * r['table'][0]['fwhm']), 4)
                rerun_with(pend)
        with st.expander("Settings of the FFT along t of the filtered NL"):
            c = st.columns(5)
            ensure_option('t7_fft_win', C.WINDOWS, 'hann')
            W(c[0].selectbox, "Window", C.WINDOWS, key='t7_fft_win')
            W(c[1].number_input, "Tukey α", 0.0, 1.0, step=0.05, key='t7_tukey_alpha', disabled=ss.t7_fft_win != 'tukey')
            W(c[2].number_input, "t min (ps)", step=0.5, key='t7_fft_min_t', format="%.2f")
            W(c[3].number_input, "t max (ps)", step=0.5, key='t7_fft_max_t', format="%.2f")
            W(c[4].number_input, "Zero pad 2ⁿ", 1, 16, step=1, key='t7_fft_pad')
        if P.get('filt') is None:
            st.error(f"Filter failed: {P.get('filt_err')}")
        else:
            ct, ctau = float(ss.gauss_center_t), float(ss.gauss_center_tau)
            G = C.gaussian_mask(F['freq_t'], F['freq_tau'], ct, ctau, ss.gauss_fwhm_t, ss.gauss_fwhm_tau)
            xr = (0.0, float(ss.f5_xmax))
            yr = (-float(ss.f5_ymax), float(ss.f5_ymax))
            cols = st.columns(3)
            th = np.linspace(0, 2 * np.pi, 100)
            for col, Zm, nm in ((cols[0], np.abs(P['Zn']), "2D amplitude and filter"),
                                (cols[1], np.abs(P['Zn'] * G), "Filtered 2D amplitude")):
                fig = heatmap(Zm, F['freq_t'], F['freq_tau'], "ν_t (THz)", "ν_τ (THz)", "amplitude",
                              ss.get('f5c_cmap', 'jet'), None, None, title=nm, height=420, xr=xr, yr=yr,
                              uirev=f't8_{nm}', xunit='THz', yunit='THz')
                fig.add_trace(go.Scatter(x=ct + ss.gauss_fwhm_t / 2 * np.cos(th), y=ctau + ss.gauss_fwhm_tau / 2 * np.sin(th),
                                         mode='lines', line=dict(color='white', width=1.5, dash='dash'), showlegend=False))
                col.plotly_chart(fig, width="stretch", key=f't8_{nm}')
            C.register_fig("Gaussian filter", fig)
            x, y, Z = C.df_map(P['filt'])
            lo, hi = C.auto_limits(Z, 'div')
            fig = heatmap(Z, x, y, tlabel(), "τ (ps)", "%", 'bwr', lo, hi, title="Filtered NL (time domain)", height=420,
                          uirev='t8_td')
            cols[2].plotly_chart(fig, width="stretch", key='t8_td')
            C.register_fig("Filtered NL", fig)

            if P.get('ftf') is None:
                st.error(f"FFT of the filtered NL failed: {P.get('ftf_err')}")
            else:
                f_, Zt, spectra = P['ftf']
                c = st.columns([1.2, 1, 2, 2, 1])
                W(c[0].selectbox, "Normalization", C.NORMS, key='g_norm',
                  help="As in Tab 5, with the pulse spectra computed with the FFT settings above.")
                W(c[1].selectbox, "Value", C.PARTS, key='g_dyn_part')
                W(c[2].text_input, "Spectra at τ (ps, comma-separated)", key='g_taus')
                W(c[3].text_input, "Kinetics at ν_t (THz, comma-separated)", key='g_freqs')
                W(c[4].number_input, "Band (THz)", 0.0, 5.0, step=0.01, key='g_band', format="%.3f",
                  help="Kinetics: mean over ν_t ± band/2 (0: the nearest frequency).")
                Ztn = C.normalize(Zt, ss.g_norm, spectra, f_, float(ss.fft2d_norm_floor))
                Zp = C.part_of(Ztn, ss.g_dyn_part)
                taus_ = np.asarray(taus_of(P['filt']))
                mf = (f_ >= 0) & (f_ <= xr[1])
                kind = C.limit_kind(ss.g_dyn_part)
                cmap, lo, hi = C.color_controls('g8c', Zp[:, mf], kind, C.default_cmap(ss.g_dyn_part))
                fig = heatmap(Zp, f_, taus_, "ν_t (THz)", "τ (ps)", ss.g_dyn_part.lower(), cmap, lo, hi,
                              title="Time-frequency map of the filtered NL", height=460, xr=(0, xr[1]),
                              uirev='t8_tf', xunit='THz', yunit='ps')
                freqs = C.parse_list(ss.g_freqs)
                for fv in freqs:
                    fig.add_vline(x=fv, line=dict(color='black', dash='dash', width=1))
                tau_list = [nearest(taus_, v) for v in C.parse_list(ss.g_taus)]
                for tv in tau_list:
                    fig.add_hline(y=tv, line=dict(color='gray', dash='dot', width=1))
                cols = st.columns([1, 1])
                cols[0].plotly_chart(fig, width="stretch", key='t8_tf')
                C.register_fig("Filtered time-frequency map", fig)
                fig = go.Figure()
                for tv, col in zip(tau_list, C.sequence_colors(max(len(tau_list), 1), 'viridis')):
                    i = int(np.argmin(np.abs(taus_ - tv)))
                    fig.add_trace(go.Scatter(x=f_[mf], y=Zp[i, mf], name=f"τ = {tv:g} ps", line=dict(color=col)))
                fig.update_xaxes(title_text="ν_t (THz)")
                fig.update_yaxes(title_text=ss.g_dyn_part.lower())
                cols[1].plotly_chart(base_layout(fig, height=460, title="Spectra at the chosen delays", uirev='t8_sp'),
                                     width="stretch", key='t8_sp')
                C.register_fig("Filtered spectra", fig)

                # kinetics
                kin = {}
                for fv in freqs:
                    sel = np.abs(f_ - fv) <= ss.g_band / 2 if ss.g_band > 0 else np.zeros(len(f_), bool)
                    if not sel.any():
                        sel = np.zeros(len(f_), bool)
                        sel[np.argmin(np.abs(f_ - fv))] = True
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)   # blanked (normalized) bins
                        kin[f"ν_t = {fv:g} THz"] = C.part_of(np.nanmean(Ztn[:, sel], axis=1), ss.g_dyn_part)
                st.subheader("Dynamics", help="Exponential decays of the selected signal against the excitation delay: "
                             "the decay time τ of a coherence gives its linewidth Γ = 1/(πτ).")
                c1, c2, c3 = st.columns([1.5, 1, 1])
                src = ['Kinetics at ν_t', 'Envelope peak', 'RMS']
                W(c1.radio, "Quantity", src, key='g_dyn_source', horizontal=True,
                  help="Kinetics: the time-frequency map at ν_t (band) against τ. Envelope peak: the maximum of the "
                       "Hilbert envelope of the filtered NL at each τ (within the t range). RMS: its RMS over that range.")
                W(c2.number_input, "t from (ps)", step=0.5, key='g_env_tmin', format="%.2f",
                  disabled=ss.g_dyn_source == src[0])
                W(c3.number_input, "t to (ps)", step=0.5, key='g_env_tmax', format="%.2f",
                  disabled=ss.g_dyn_source == src[0])
                if ss.g_dyn_source == src[0]:
                    if not kin:
                        st.info("Enter at least one ν_t for the kinetics.")
                        series = {}
                    else:
                        series = kin
                    ylab = ss.g_dyn_part.lower()
                else:
                    tx, env = C.envelope_vs_tau(P['filt'], float(ss.g_env_tmin), float(ss.g_env_tmax),
                                                'RMS' if ss.g_dyn_source == 'RMS' else 'Envelope peak')
                    series = {ss.g_dyn_source: env}
                    ylab = f"{ss.g_dyn_source.lower()} (%)"
                if series:
                    fig = go.Figure()
                    for (nm, yv), col in zip(series.items(), C.sequence_colors(max(len(series), 1), 'plasma')):
                        fig.add_trace(go.Scatter(x=taus_, y=yv, name=nm, mode='lines+markers', marker=dict(size=4),
                                                 line=dict(color=col)))
                    fig.update_xaxes(title_text="τ (ps)")
                    fig.update_yaxes(title_text=ylab)
                    st.plotly_chart(base_layout(fig, height=360, title="Against the excitation delay", uirev='t8_kin'),
                                    width="stretch", key='t8_kin')
                    C.register_fig("Filter dynamics", fig)
                    exp = pd.DataFrame({'tau (ps)': taus_, **{k: v for k, v in series.items()}})
                    C.csv_download(st, "📥 Dynamics (CSV)", exp, f"{ss.scan_label}_filter_dynamics.csv", 't8_dl')
                    names = list(series)
                    ensure_option('g_fit_series', names)
                    if len(names) > 1:
                        W(st.selectbox, "Fit", names, key='g_fit_series')
                    sel_name = ss.g_fit_series if len(names) > 1 else names[0]
                    res = C.decay_fit_panel('gdecay', taus_, series[sel_name], "τ (ps)", ylab,
                                            title=f"Decay fit: {sel_name}")
                    if res is not None:
                        C.register_fig("Filter dynamics: fit", res.get('fig'))

# ------------------------------------------------------------------------------------------------- TAB 9
CHI_TERMS = {
    "χ(2)": ([(1, 1), (1, -1)], [(2, 0), (0, 2), (0, 0)]),
    "χ(3)": ([(2, 1), (2, -1), (1, 2), (1, -2), (1, 0), (0, 1)], [(3, 0), (0, 3)]),
    "χ(4)": ([(3, 1), (3, -1), (2, 2), (2, -2), (2, 0), (0, 2), (1, 2), (1, -1), (0, 0)], [(4, 0), (0, 4)]),
    "χ(5)": ([(4, 1), (4, -1), (3, 2), (3, -2), (2, 3), (2, -3), (2, 1), (2, -1), (1, 0), (0, 1)],
             [(5, 0), (0, 5), (3, 0), (0, 3)]),
    "χ(7)": ([(6, 1), (6, -1), (5, 2), (5, -2), (4, 3), (4, -3), (3, 4), (3, -4), (2, 5), (2, -5), (1, 6), (1, -6)], []),
}
CHI_COLORS = dict(zip(CHI_TERMS, ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"]))


def chi_points(order, nuA, nuB):
    """(ν_t, ν_τ, label, self-term) of the wave-mixing terms nA·ν_A + nB·ν_B (ν_τ = nA·ν_A), shown at ν_t ≥ 0."""
    mix, self_ = CHI_TERMS[order]
    pts = []
    for (a, b) in mix + self_:
        x, y = a * nuA + b * nuB, a * nuA
        if x < 0:
            x, y, a, b = -x, -y, -a, -b
        parts = []
        for n_, s_ in ((a, 'ν_A'), (b, 'ν_B')):
            if n_:
                parts.append(f"{'+' if n_ > 0 else '−'}{abs(n_) if abs(n_) > 1 else ''}{s_}")
        lbl = " ".join(parts).lstrip('+') or "0"
        pts.append((x, y, f"{order}: {lbl}", (a, b) in self_ or (-a, -b) in self_))
    return pts


with tabs[8]:
    st.header("9. χ Explorer")
    if scan is None:
        no_data()
    elif P.get('F') is None:
        st.error("No 2D FFT (Tab 5).")
    else:
        F = P['F']
        st.caption("Where the wave-mixing terms of pulses A (frequency ν_A) and B (ν_B) appear on the 2D spectrum: "
                   "probe frequency ν_t = n_A·ν_A + n_B·ν_B, excitation frequency ν_τ = n_A·ν_A. ✕: mixing terms, "
                   "○: terms of one pulse alone. ν_A and ν_B start at the spectral maxima of the pulses at τ ≈ 0.")
        c = st.columns([1, 1, 3, 1])
        W(c[0].number_input, "ν_A (THz)", 0.0, 50.0, step=0.05, key='chi_nuA', format="%.3f")
        W(c[1].number_input, "ν_B (THz)", 0.0, 50.0, step=0.05, key='chi_nuB', format="%.3f")
        put('chi_orders', [o for o in (ss.chi_orders or []) if o in CHI_TERMS])
        W(c[2].multiselect, "Orders", list(CHI_TERMS), key='chi_orders')
        if c[3].button("↺ From pulses", width="stretch"):
            pk = pulse_peaks(scan)
            rerun_with({'chi_nuA': round(pk['A'], 3), 'chi_nuB': round(pk['B'], 3)})
        W(st.radio, "Value", C.PARTS[:3], key='chi_part', horizontal=True)
        xr = (0.0, float(ss.f5_xmax))
        yr = (-float(ss.f5_ymax), float(ss.f5_ymax))
        Z = C.part_of(P['Zn'], ss.chi_part)
        kind = C.limit_kind(ss.chi_part)
        lo, hi = C.auto_limits(Z[np.ix_((F['freq_tau'] >= yr[0]) & (F['freq_tau'] <= yr[1]),
                                        (F['freq_t'] >= xr[0]) & (F['freq_t'] <= xr[1]))], kind)
        fig = heatmap(Z, F['freq_t'], F['freq_tau'], "ν_t (THz)", "ν_τ (THz)", ss.chi_part.lower(),
                      C.default_cmap(ss.chi_part) if ss.chi_part != 'Amplitude' else ss.get('f5c_cmap', 'jet'),
                      lo, hi, title="Wave-mixing terms on the 2D spectrum", height=640, xr=xr, yr=yr, uirev='t9_map',
                      xunit='THz', yunit='THz')
        rows = []
        for order in ss.chi_orders or []:
            pts = chi_points(order, float(ss.chi_nuA), float(ss.chi_nuB))
            for selfterm in (False, True):
                sub = [p for p in pts if p[3] == selfterm]
                if not sub:
                    continue
                fig.add_trace(go.Scatter(x=[p[0] for p in sub], y=[p[1] for p in sub], mode='markers+text',
                                         text=[p[2].split(': ')[1] for p in sub], textposition='top center',
                                         textfont=dict(color='white', size=10), name=order + (" (self)" if selfterm else ""),
                                         marker=dict(symbol='circle-open' if selfterm else 'x', size=11,
                                                     color=CHI_COLORS[order], line=dict(width=2))))
            for p in pts:
                amp = np.abs(C.sample_map(P['Zn'], F['freq_t'], F['freq_tau'], np.array([p[0]]), np.array([p[1]])))[0]
                rows.append({'Order': order, 'Term': p[2].split(': ')[1], 'ν_t (THz)': p[0], 'ν_τ (THz)': p[1],
                             '|Z| there': amp})
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, width="stretch", key='t9_map')
        C.register_fig("χ explorer", fig)
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.4g") for k in df.columns[2:]})

# ------------------------------------------------------------------------------------------------- TAB 10
with tabs[9]:
    st.header("10. Report & Export")
    if scan is None:
        no_data()
    else:
        figs = ss.get('_report_figs', {})
        st.subheader("Report")
        names = list(figs)
        if 'rep_sel' not in ss:
            put('rep_sel', [n for n in names if n in ("Time domain: NL", "Time domain: traces", "2D spectrum",
                                                    "2D spectrum projections", "Cross sections", "Peak widths: cut profiles",
                                                    "Filtered time-frequency map", "Filter dynamics: fit")])
        put('rep_sel', [n for n in ss.rep_sel if n in names])
        W(st.multiselect, "Figures", names, key='rep_sel')
        lines = [f"Scan: {ss.scan_label}", f"Folder: {ss.loaded_folder}",
                 f"Created: {datetime.now():%Y-%m-%d %H:%M}",
                 f"Time zeros: {scan.zero} · time convention: {scan.time_convention} · data: {scan.view_note()}"
                 + (" · still background removed" if ss.still_bg_apply else ""),
                 f"2D FFT: window {ss.win_w_type}, t {ss.win_min_time:g}…{ss.win_max_time:g} ps, τ {ss.win_min_tau:g}…"
                 f"{ss.win_max_tau:g} ps (flat {ss.win_flat_tau_start:g}…{ss.win_flat_tau_end:g}), "
                 f"{ss.fft2d_Nt}×{ss.fft2d_Ntau} points, normalization {ss.f5_norm}",
                 f"Gaussian filter: centre ({ss.gauss_center_t:g}, {ss.gauss_center_tau:g}) THz, FWHM "
                 f"({ss.gauss_fwhm_t:g}, {ss.gauss_fwhm_tau:g}) THz"]
        sel = {n: figs[n] for n in ss.rep_sel if n in figs}
        c1, c2 = st.columns(2)
        c1.download_button("📄 HTML report (interactive)", C.figures_html(sel, f"2D THz analysis: {ss.scan_label}", lines),
                           file_name=f"{ss.scan_label}_report.html", mime="text/html", width="stretch",
                           disabled=not sel)
        if c2.button("📑 Build PDF report", width="stretch", disabled=not sel,
                     help="Needs kaleido (and a Chrome it can use) to export the figures."):
            try:
                with st.spinner("Rendering figures…"):
                    ss['_pdf'] = C.figures_pdf(sel, f"2D THz analysis: {ss.scan_label}", lines)
            except Exception as e:      # noqa: BLE001
                ss['_pdf'] = None
                st.error(f"PDF export failed ({type(e).__name__}: {e}). The HTML report needs no extra software.")
        if ss.get('_pdf'):
            c2.download_button("📥 Download PDF", ss['_pdf'], file_name=f"{ss.scan_label}_report.pdf",
                               mime="application/pdf", width="stretch")

        st.subheader("Processed data")
        st.caption("All the steps in one .npz file (NumPy): NL used, windowed NL, complex 2D spectrum (normalized as "
                   "in Tab 5) with its axes, filtered NL and the settings as JSON.")
        if st.button("Prepare .npz", key='npz_go'):
            buf = io.BytesIO()
            F = P.get('F') or {}
            arrays = {'time': P['NL']['time'].values, 'tau': np.asarray(taus_of(P['NL'])),
                      'NL': P['NL'].iloc[:, 1:].values.T}
            if P.get('win') is not None:
                arrays['NL_windowed'] = P['win'].iloc[:, 1:].values.T
            if F:
                arrays.update(freq_t=F['freq_t'], freq_tau=F['freq_tau'], spectrum_2d=F['ft'], spectrum_2d_normalized=P['Zn'])
            if P.get('filt') is not None:
                arrays['NL_filtered'] = P['filt'].iloc[:, 1:].values.T
            arrays['settings'] = np.array(json.dumps({k: ss[k] for k in CONFIG_KEYS}, default=str))
            np.savez_compressed(buf, **arrays)
            ss['_npz'] = buf.getvalue()
        if ss.get('_npz'):
            c1, c2 = st.columns(2)
            c1.download_button("📥 Download .npz", ss['_npz'], file_name=f"{ss.scan_label}_2Danalysis.npz",
                               width="stretch")
            if c2.button("💾 Save in the data folder", width="stretch"):
                path = os.path.join(ss.loaded_folder, f"{ss.scan_label}_2Danalysis.npz")
                with open(path, 'wb') as f:
                    f.write(ss['_npz'])
                st.toast(f"Saved {os.path.basename(path)}")
