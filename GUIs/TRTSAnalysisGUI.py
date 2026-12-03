import streamlit as st
import pandas as pd
import numpy as np
import os
import subprocess
import sys
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- DYNAMIC PATH RESOLUTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# --- IMPORT USER PACKAGE ---
try:
    from mcgillthz.trts_analysis import (import_trts_rawdata, save_trts_averagefd_files, get_T_trts, skin_depth,
                                         read_tds_fit_params, flag_trts_scans, trts_delay_errors)
    from mcgillthz.tds_analysis import sig_tinkham, sig_tinkham_dT, MODEL_TERMS, model_param_names, eps_model
    from mcgillthz.misc import n_from_eps
    from mcgillthz.fft_utils import do_fft_all_taus
except ImportError as e:
    st.error(f"Import Error: {e}\nEnsure your folder structure matches: parent/mcgillthz/ and parent/GUIs/")
    st.stop()

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="TRTS Analysis", layout="wide")
st.title("Time-Resolved THz Spectroscopy (TRTS) Analysis")

st.markdown("""
    <style>
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div { margin-top: -0.4rem; }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap: 0.4rem !important; }
    /* Tab 2: delay slider bar stays pinned below the app header while scrolling */
    /* (the sticky element is the container's layout wrapper, which spans the whole tab) */
    [data-testid="stLayoutWrapper"]:has(> .st-key-t2_sticky) { position: sticky; top: 3.75rem; z-index: 999; }
    .st-key-q_metrics [data-testid="stMetricValue"] { font-size: 1.5rem; }
    .st-key-t2_sticky { background: #ffffff; padding: 0.4rem 0 1.1rem 0; border-bottom: 1px solid rgba(49, 51, 63, 0.15); }
    </style>
    """, unsafe_allow_html=True)

# --- CONSTANTS ---
CONFIG_NAME = "trts_config.json"
MAX_FILE_SEARCH = 100       # Time stamps (minutes) tried after an average file when looking for its scans
LOCKIN_FULL_SCALE = 10.0    # Lock-in output (V) at full sensitivity: factor to volts = sensitivity / 10 V
NAMES = ['E1', 'E2', 'ERef', 'EPump']
FD_AVG = "Fourier-domain average (import)"
FFT_TD = "FFT of averaged time traces"
WINDOWS = ['tukey', 'hann', 'hann-sin', 'hann-log', 'blackman', 'hamming', 'nuttall', 'blackmanharris', 'boxcar']
REF_SIGNS = {'-': "E_ref = E1 − E2,  E_pump = E1 + E2",
             '+': "E_ref = E1 + E2,  E_pump = E1 − E2",
             '0': "E_ref = E1,  E_pump = E2 (no combination)"}
PHASE_METHODS = {'unwrap': "Unwrap + 2π offset fit (AverageFD)", 'phasor': "Deviation from mean phasor"}
SIG_UNITS = {'S/m': 1.0, 'S/cm': 1e-2, 'Sheet Δσ·d (S)': None}
D_MANUAL = "Enter thickness d"
D_SKIN = "Skin depth from resistivity and pump wavelength"
N_CONST = "Constant n_sub"
N_MODEL = "Drude-Lorentz model ε(f)"
RHO_UNITS = {'Ω·m': 1.0, 'Ω·cm': 1e-2, 'mΩ·cm': 1e-5, 'µΩ·cm': 1e-8}
TERM_TYPES = ['Drude', 'Drude-Smith', 'Lorentz']
TABLE_COLS = ['Term', 'f0 (THz)', 'fp (THz)', 'γ (THz)', 'c']
TABLE_PARS = {'f0': 'f0 (THz)', 'fp': 'fp (THz)', 'gamma': 'γ (THz)', 'c': 'c'}
TDS_SOURCES = {'Step 2': 'Step2', 'Step 1': 'Step1', 'Initial': 'Initial'}
CMAPS = ['bwr', 'seismic', 'coolwarm', 'RdBu', 'viridis', 'plasma', 'inferno', 'magma', 'cividis', 'jet']
DELAY_AXES = ['Linear', 'Log (τ > 0)', 'Uniform spacing']
COLORS = {'ERef': '#000000', 'EPump': '#d62728', 'dE': '#1f77b4', 'E1': '#2ca02c', 'E2': '#9467bd',
          'real': '#d62728', 'imag': '#1f77b4'}

# --- PARAMETER STATES ---
IMPORT_DEFAULTS = {
    'imp_posfix': '.d25', 'imp_marker': 'Average', 'imp_auto_navg': True, 'imp_navg': 7,
    'imp_stop_next': True, 'imp_first_delay': 0.0, 'imp_max_t_bg': 0.3, 'imp_max_time': 0.0, 'imp_ch1_col': 1, 'imp_ch2_col': 2, 'imp_ref_sign': '-', 'imp_window': 'tukey', 'imp_tukey_alpha': 0.6,
    'imp_pad_p2': 1, 'imp_subt_phase': True, 'imp_phase_fmin': 1.5, 'imp_phase_fmax': 3.0, 'imp_phase_method': 'unwrap',
    'imp_excluded': [],         # scan files left out of the averages (not a widget; saved in the config)
}
QUALITY_DEFAULTS = {'q_ratio': 1.5, 'q_z': 3.5, 'q_list': 'Flagged & excluded'}
Q_LISTS = ['Flagged & excluded', 'All files']
ANALYSIS_DEFAULTS = {
    'an_geometry': 'Transmission', 'an_fft_source': FD_AVG, 'an_win': 'hann', 'an_tukey_alpha': 0.5,
    'an_tmin': 0.0, 'an_tmax': 3.0, 'an_pad': 1, 'an_fmin': 0.5, 'an_fmax': 3.0, 'an_fit_fmin': 1.5, 'an_fit_fmax': 3.0,
}
MODEL_DEFAULTS = {
    'mdl_d_mode': D_MANUAL, 'mdl_d_nm': 100.0, 'mdl_rho': 1.0, 'mdl_rho_unit': 'mΩ·cm', 'mdl_lambda_nm': 800.0,
    'mdl_intensity': False, 'mdl_n_mode': N_CONST, 'mdl_n_re': 1.0, 'mdl_n_im': 0.0, 'mdl_eps_inf': 1.0,
    'mdl_table': [], 'mdl_sig_unit': 'S/m',
}
PLOT_DEFAULTS = {
    't2_scans': False, 't2_err': True, 't2_log': True, 't2_fmax_plot': 10.0, 't2_dE_mode': 'ΔE', 't2_T_mode': 'Amplitude & phase',
    't2_spec_extra': [], 't2_lock_y': False,
    't3_layout': '2 maps side by side', 't3_delay_axis': 'Uniform spacing', 't3_smooth': False,
    't4_delay_axis': 'Linear', 't4_err': True, 't4_t_peak': True, 't4_t_pos': '1.0', 't4_t_width': 0.0,
    't4_f_pos': '1.0, 2.0, 3.0', 't4_f_width': 0.2, 't4_norm': False, 't4_flip': False,
    't4_fit': 'None', 't4_fit_auto_start': True, 't4_fit_start': 0.5, 't4_fit_end': 1000.0,
}
DEFAULTS = {**IMPORT_DEFAULTS, **QUALITY_DEFAULTS, **ANALYSIS_DEFAULTS, **MODEL_DEFAULTS, **PLOT_DEFAULTS}
CONFIG_KEYS = list(DEFAULTS.keys())

# Keys written through the Session State API in this run. Widgets with these keys take their value from Session State;
# all other keyed widgets also receive their stored value as value/index/default (see W), so widgets first drawn in a
# tab that is not open still show the stored value instead of the widget's own default.
_WRITTEN = set()


def put(k, v):
    st.session_state[k] = v
    _WRITTEN.add(k)


def W(widget_fn, label, *args, key, **kwargs):
    """Creates a keyed widget, passing the value stored in Session State as its initial value."""
    name = widget_fn.__name__
    st.session_state.setdefault('_widget_keys', set()).add(key)
    if key in _WRITTEN:     # Value comes from Session State: an explicit default would trigger Streamlit's warning
        for arg in ('value', 'index', 'default'):
            kwargs.pop(arg, None)
    elif key in st.session_state:
        v = st.session_state[key]
        options = list(args[0]) if args else list(kwargs.get('options', []))
        if name in ('selectbox', 'radio'):
            if v in options:
                kwargs['index'] = options.index(v)
        elif name == 'multiselect':
            kwargs['default'] = [o for o in v if o in options]
        elif name == 'select_slider':
            if v in options:
                kwargs['value'] = v
        else:
            kwargs['value'] = v
    return widget_fn(label, *args, key=key, **kwargs)


def rerun_with(pending=None):
    """
    st.rerun() that keeps the values of all widgets, then applies `pending`. Streamlit drops the state of keyed widgets
    that are not drawn in a run, so a rerun requested before the rest of the page is drawn (e.g. from the sidebar)
    would otherwise reset them, the data folder included.
    """
    keep = {k: st.session_state[k] for k in st.session_state.get('_widget_keys', set()) if k in st.session_state}
    keep['mdl_table'] = st.session_state.get('mdl_table', [])      # Keeps the edits of the model table
    keep.update(pending or {})
    st.session_state['_pending'] = keep
    st.rerun()


# Pending values are applied before any widget is created (Streamlit does not allow changing a widget's state after it)
if '_pending' in st.session_state:
    for k, v in st.session_state.pop('_pending').items():
        put(k, v)
        if k == 'mdl_table':       # The model table editor restarts from the new table
            st.session_state['mdl_table_base'] = v
            st.session_state['mdl_editor_ver'] = st.session_state.get('mdl_editor_ver', 0) + 1
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        put(k, v)

if 'mdl_table_base' not in st.session_state: st.session_state.mdl_table_base = list(st.session_state.mdl_table)
if 'mdl_editor_ver' not in st.session_state: st.session_state.mdl_editor_ver = 0
if 'trts' not in st.session_state: st.session_state.trts = None
if 'data_version' not in st.session_state: st.session_state.data_version = 0
if 'imp_folder' not in st.session_state: st.session_state.imp_folder = ""
if 'loaded_folder' not in st.session_state: st.session_state.loaded_folder = ""
if 'import_msgs' not in st.session_state: st.session_state.import_msgs = []

# The averages always leave out the files in imp_excluded: when the list changes (buttons of the data-quality section,
# Load Config), the data set is imported again with the settings of the last import
if (st.session_state.trts is not None and st.session_state.get('_import_kwargs') is not None
        and sorted(set(st.session_state.imp_excluded)) != st.session_state.trts['exclude_requested']):
    try:
        st.session_state.trts = import_trts_rawdata(st.session_state.loaded_folder, **st.session_state['_import_kwargs'],
                                                    exclude_files=sorted(set(st.session_state.imp_excluded)))
        st.session_state.data_version += 1
        st.session_state.pop('_an_cache', None)
    except Exception as e:
        st.session_state['_excl_error'] = f"Could not apply the exclusions: {e}"
        put('imp_excluded', list(st.session_state.trts['exclude_requested']))


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def select_folder(title="Select the folder with the TRTS raw data"):
    script = f"""
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.attributes('-topmost', True)
root.withdraw()
print(filedialog.askdirectory(title="{title}"))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    return result.stdout.strip()


def get_plotly_cmap(cmap_name):
    cmap_lower = cmap_name.lower()
    if cmap_lower == 'bwr': return 'RdBu_r'
    try:
        cmap = plt.get_cmap(cmap_name)
        colors = []
        for i in range(256):
            rgba = cmap(i / 255.0)
            colors.append([i / 255.0, f'rgba({int(rgba[0]*255)}, {int(rgba[1]*255)}, {int(rgba[2]*255)}, {rgba[3]})'])
        return colors
    except ValueError:
        return cmap_name


def sequence_colors(n, cmap_name='viridis'):
    """n hex colours sampled from a matplotlib colormap (end trimmed so the last one is still visible)."""
    cmap = plt.get_cmap(cmap_name)
    vals = np.linspace(0, 0.9, n) if n > 1 else [0.0]
    return ['#%02x%02x%02x' % tuple(int(255 * c) for c in cmap(v)[:3]) for v in vals]


def hex_to_rgba(h, alpha):
    h = h.lstrip('#')
    return f'rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})'


def window_arg(name, alpha):
    return (name, float(alpha)) if name == 'tukey' else name


def fmt_delay(c):
    return f"{float(str(c).replace(' ps', '')):g} ps"


def fmt_volts(v):
    if v is None:
        return "not in header"
    for scale, unit in [(1, 'V'), (1e-3, 'mV'), (1e-6, 'µV'), (1e-9, 'nV')]:
        if abs(v) >= scale:
            return f"{v / scale:g} {unit}"
    return f"{v:g} V"


def parse_positions(text):
    vals = []
    for part in str(text).replace(';', ',').split(','):
        try:
            vals.append(float(part))
        except ValueError:
            pass
    return vals


def add_trace_err(fig, x, y, err, name, color, row=None, col=None, show_err=True, dash='solid', width=1.8,
                  secondary_y=None, showlegend=True, opacity=1.0, legendgroup=None):
    """Adds a line, plus a shaded ±err band if err is given."""
    kw = {}
    if row is not None: kw.update(row=row, col=col)
    if secondary_y is not None: kw['secondary_y'] = secondary_y
    if show_err and err is not None and np.any(np.asarray(err) > 0):
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([y + err, (y - err)[::-1]]),
                                 fill='toself', fillcolor=hex_to_rgba(color, 0.2), line=dict(width=0),
                                 hoverinfo='skip', showlegend=False, legendgroup=legendgroup or name), **kw)
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=name, line=dict(color=color, dash=dash, width=width),
                             opacity=opacity, showlegend=showlegend, legendgroup=legendgroup or name), **kw)


def base_layout(fig, height=420, title=None, uirev=None, has_legend=True):
    # Legend above the plot area, clear of the subplot titles; figure title at the top left
    top = (95 if title else 70) if has_legend else (45 if title else 20)
    plot_h = max(height - top - 50, 100)
    fig.update_layout(template="plotly_white", height=height, margin=dict(t=top, b=10, l=10, r=10), uirevision=uirev,
                      title=dict(text=title or '', x=0, xanchor='left', y=1 - 8 / height, yanchor='top', font=dict(size=15)),
                      legend=dict(orientation='h', yanchor='bottom', y=1 + 26 / plot_h, xanchor='right', x=1))
    return fig


def y_span(arrays, pad=1 / 18, log=False):
    """y-axis range covering every value in arrays, like Plotly's autorange (for locking axes). Log ranges are in decades.
    Plotly pads by 5% of the axis length on each side, i.e. the data fills 90% of it: pad = 0.05 / 0.9 of the data span."""
    vals = np.concatenate([np.ravel(np.asarray(a, dtype=float)) for a in arrays if a is not None] or [np.array([])])
    vals = vals[np.isfinite(vals)]
    if log:
        vals = np.log10(vals[vals > 0])
    if vals.size == 0:
        return None
    lo, hi = float(vals.min()), float(vals.max())
    span = (hi - lo) or (abs(hi) or 1.0)
    return [lo - pad * span, hi + pad * span]


def with_err(y, err, show_err):
    """Curve plus its error-band edges, as drawn."""
    if show_err and err is not None:
        return [y, y + err, y - err]
    return [y]


def lock_y(fig, arrays, log=False, **kw):
    rng = y_span(arrays, log=log)
    if rng is not None:
        fig.update_yaxes(range=rng, autorange=False, **kw)


def set_dynamic_defaults(data):
    """Defaults that depend on the data set (time range, useful frequency band, delays shown)."""
    t = data['td']['ERef']['time'].values
    freq = data['fd']['ERef']['freq'].values
    amp = np.mean(np.abs(data['fd']['ERef'].iloc[:, 1:].values), axis=1)
    good = np.where((amp > 0.05 * amp.max()) & (freq > 0.1))[0]
    fmin = float(np.floor(freq[good[0]] * 10) / 10) if len(good) else 0.2
    fmax = float(np.ceil(freq[good[-1]] * 10) / 10) if len(good) else float(freq.max())
    fpeak = float(freq[np.argmax(amp)])
    cols = data['columns']
    picks = sorted(set(np.linspace(0, len(cols) - 1, min(6, len(cols))).astype(int)))
    pending = {
        'an_tmin': float(t.min()), 'an_tmax': float(t.max()),
        'an_fmin': fmin, 'an_fmax': fmax,
        'an_fit_fmin': float(round(max(fmin, fpeak - 0.25 * (fmax - fmin)), 2)),
        'an_fit_fmax': float(round(min(fmax, fpeak + 0.25 * (fmax - fmin)), 2)),
        't2_fmax_plot': float(min(freq.max(), 1.5 * fmax)),
        't4_f_pos': ", ".join(f"{v:.2f}" for v in np.linspace(fmin, fmax, 5)[1:-1]),
        't4_fit_end': float(data['delays'].max()),
        't2_delay': cols[len(cols) // 2], 't4_delays': [cols[i] for i in picks],
    }
    for k in ['t3_xrange_t', 't3_xrange_f', 't3_drange']:
        pending[k] = None       # Reset range sliders
    return pending


def load_config(folder, keys):
    path = os.path.join(folder, CONFIG_NAME)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        cfg = json.load(f)
    return {k: v for k, v in cfg.items() if k in keys}


def get_import_kwargs(ss):
    return dict(posfix=ss.imp_posfix, marker=ss.imp_marker,
                n_averages=None if ss.imp_auto_navg else int(ss.imp_navg),
                max_search=MAX_FILE_SEARCH, stop_at_next=bool(ss.imp_stop_next), max_t_bg=float(ss.imp_max_t_bg),
                first_delay=float(ss.imp_first_delay), max_time=float(ss.imp_max_time) or None,
                ref_sign=ss.imp_ref_sign, window=window_arg(ss.imp_window, ss.imp_tukey_alpha),
                pad_power2=int(ss.imp_pad_p2), subt_phase_offs=bool(ss.imp_subt_phase),
                subt_phase_freqs=(float(ss.imp_phase_fmin), float(ss.imp_phase_fmax)),
                channels=(int(ss.imp_ch1_col), int(ss.imp_ch2_col)),
                phase_err_method=ss.imp_phase_method)


# ==========================================
# ANALYSIS (cached per data set + settings)
# ==========================================
def compute_analysis(data, s):
    """Time-domain differentials, spectra, transmission/reflection (get_T_trts) and Tinkham photoconductivity (sig_tinkham)."""
    out = {'errors': []}
    cols = data['columns']
    t = data['td']['ERef']['time'].values
    out['t'] = t
    out['td'] = {k: data['td'][k].iloc[:, 1:].values for k in NAMES}
    out['td_err'] = {k: data['td_err'][k].iloc[:, 1:].values for k in NAMES}

    # ΔE(t) and its standard error, calculated scan by scan (E_ref and E_pump errors are correlated)
    dE = out['td']['EPump'] - out['td']['ERef']
    dE_err = np.zeros_like(dE)
    for j, c in enumerate(cols):
        sc = data['scans'][c]
        if len(sc) > 1:
            dE_err[:, j] = np.std(sc[:, 4] - sc[:, 3], axis=0, ddof=1) / np.sqrt(len(sc))
    out['dE'], out['dE_err'] = dE, dE_err
    ref_max = np.max(np.abs(out['td']['ERef']), axis=0)
    out['dE_norm'], out['dE_norm_err'] = dE / ref_max, dE_err / ref_max
    i_peak = int(np.argmax(np.mean(np.abs(out['td']['ERef']), axis=1)))
    out['t_peak'] = float(t[i_peak])

    # Spectra
    if s['an_fft_source'] == FD_AVG:
        freq = data['fd']['ERef']['freq'].values
        spec = {k: data['fd'][k].iloc[:, 1:].values for k in NAMES}
        amp_err = {k: data['fd_amp_err'][k].iloc[:, 1:].values for k in NAMES}
        phase_err = {k: data['fd_phase_err'][k].iloc[:, 1:].values for k in NAMES}
    else:
        spec, amp_err, phase_err = {}, None, None
        for k in NAMES:
            amp_df, phase_df = do_fft_all_taus(data['td'][k], window=window_arg(s['an_win'], s['an_tukey_alpha']),
                                               min_time=s['an_tmin'], max_time=s['an_tmax'], pad_power2=int(s['an_pad']))
            freq = amp_df['freq'].values
            spec[k] = amp_df.iloc[:, 1:].values * np.exp(-1j * phase_df.iloc[:, 1:].values)   # package phase is -angle
    out['freq'], out['spec'], out['amp_err'], out['phase_err'] = freq, spec, amp_err, phase_err
    out['has_fd_err'] = amp_err is not None

    # Transmission / reflection in the analysis band
    mask = (freq >= s['an_fmin']) & (freq <= s['an_fmax'])
    f = freq[mask]
    out['f'] = f
    fit_mask = (f > s['an_fit_fmin']) & (f < s['an_fit_fmax'])
    if len(f) < 3:
        out['errors'].append("Analysis frequency range contains fewer than 3 points.")
        return out
    if fit_mask.sum() < 2:
        out['errors'].append("2π-offset fit range must contain at least 2 frequency points inside the analysis range.")
        return out

    def df_of(arr):
        return pd.DataFrame({'freq': f, **{c: arr[:, j] for j, c in enumerate(cols)}})

    zeros = np.zeros((len(f), len(cols)))
    ref_amp, ref_phase = df_of(np.abs(spec['ERef'][mask])), df_of(-np.angle(spec['ERef'][mask]))
    pump_amp, pump_phase = df_of(np.abs(spec['EPump'][mask])), df_of(-np.angle(spec['EPump'][mask]))
    if out['has_fd_err']:
        errs = [df_of(amp_err['ERef'][mask]), df_of(phase_err['ERef'][mask]), df_of(amp_err['EPump'][mask]), df_of(phase_err['EPump'][mask])]
    else:
        errs = [df_of(zeros)] * 4
    with np.errstate(divide='ignore', invalid='ignore'):
        T_amp, T_phase, T_amp_err, T_phase_err = get_T_trts(None, ref_amp, ref_phase, None, pump_amp, pump_phase,
                                                           freqs_for_fit=[s['an_fit_fmin'], s['an_fit_fmax']],
                                                           ref_amp_std=errs[0], ref_phase_std=errs[1],
                                                           pump_amp_std=errs[2], pump_phase_std=errs[3])
    A, P = T_amp[cols].values, T_phase[cols].values
    Aerr, Perr = T_amp_err[cols].values, T_phase_err[cols].values
    out['T_amp'], out['T_phase'], out['T_amp_err'], out['T_phase_err'] = A, P, Aerr, Perr
    Tc = A * np.exp(1j * P)
    out['dT'] = Tc - 1
    out['dT_re_err'] = np.sqrt((np.cos(P) * Aerr)**2 + (A * np.sin(P) * Perr)**2)
    out['dT_im_err'] = np.sqrt((np.sin(P) * Aerr)**2 + (A * np.cos(P) * Perr)**2)

    # Tinkham photoconductivity, with linear error propagation (sig_tinkham_err) when the spectra have errors
    reflection = s['an_geometry'] == 'Reflection'
    d = layer_thickness(s)
    n_sub = substrate_index(f, s)
    out['d'], out['n_sub'] = d, n_sub
    sig = np.zeros_like(Tc)
    sig_err = np.zeros_like(Tc) if out['has_fd_err'] else None
    with np.errstate(divide='ignore', invalid='ignore'):
        for j in range(len(cols)):
            T_arr = np.array([f, A[:, j], P[:, j]])
            if sig_err is not None:
                sig[:, j], sig_err[:, j] = sig_tinkham(T_arr, d, n_sub, reflection=reflection, amp_err=Aerr[:, j], phase_err=Perr[:, j])
            else:
                sig[:, j] = sig_tinkham(T_arr, d, n_sub, reflection=reflection)
    scale = SIG_UNITS[s['mdl_sig_unit']] if SIG_UNITS[s['mdl_sig_unit']] is not None else d
    out['sig'] = sig * scale
    out['sig_err'] = sig_err * scale if sig_err is not None else None
    out['sig_unit'] = 'S' if SIG_UNITS[s['mdl_sig_unit']] is None else s['mdl_sig_unit']

    # Im Δσ / Re Δσ (independent of d and of the units). Its error comes straight from the amplitude and phase errors
    # of T, because the errors of Re Δσ and Im Δσ are correlated: d(Im/Re) = Im(conj(σ) dσ) / Re(σ)^2
    with np.errstate(divide='ignore', invalid='ignore'):
        out['sig_ratio'] = np.imag(sig) / np.real(sig)
        if sig_err is not None:
            Tc_all = A * np.exp(1j * P)
            dsig = sig_tinkham_dT(Tc_all, d, n_sub[:, None] if np.ndim(n_sub) else n_sub, reflection)
            dr = lambda dk: np.imag(np.conj(sig) * dk) / np.real(sig)**2
            out['sig_ratio_err'] = np.sqrt((dr(dsig * np.exp(1j * P)) * Aerr)**2 + (dr(dsig * 1j * Tc_all) * Perr)**2)
        else:
            out['sig_ratio_err'] = None
    return out


def table_to_model(eps_inf, table):
    """Model terms and parameters (order of model_param_names) from the rows of the model table."""
    terms, params = [], [float(eps_inf)]
    for r in table:
        t = r.get('Term')
        if t not in TERM_TYPES:
            continue
        terms.append(t)
        for par in MODEL_TERMS[t]:
            v = r.get(TABLE_PARS[par])
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = np.nan
            params.append(v if np.isfinite(v) else 0.0)
    return terms, np.array(params)


def model_to_table(terms, params):
    """Rows of the model table from model terms and parameters."""
    vals = dict(zip(model_param_names(terms), params))
    rows, counts = [], {}
    for t in terms:
        counts[t] = counts.get(t, 0) + 1
        row = {'Term': t, **{col: None for col in TABLE_COLS[1:]}}
        for par in MODEL_TERMS[t]:
            row[TABLE_PARS[par]] = float(vals[f"{t}{counts[t]}_{par}"])
        rows.append(row)
    return rows


def layer_thickness(s):
    """Thickness (m) of the photoexcited layer: entered, or the skin depth (or half of it, the intensity penetration depth)."""
    if s['mdl_d_mode'] == D_MANUAL:
        return s['mdl_d_nm'] * 1e-9
    delta = skin_depth(s['mdl_rho'] * RHO_UNITS[s['mdl_rho_unit']], s['mdl_lambda_nm'] * 1e-9)
    return delta / 2 if s['mdl_intensity'] else delta


def substrate_index(f, s):
    """Complex refractive index of the unpumped material at the frequencies f (THz)."""
    if s['mdl_n_mode'] == N_CONST:
        return np.full(len(f), complex(s['mdl_n_re'], s['mdl_n_im']))
    terms, params = table_to_model(s['mdl_eps_inf'], s['mdl_table'])
    return n_from_eps(eps_model(f, terms, params))


def get_analysis():
    data = st.session_state.trts
    s = {k: st.session_state[k] for k in list(ANALYSIS_DEFAULTS) + list(MODEL_DEFAULTS)}
    key = (st.session_state.data_version, json.dumps(s, sort_keys=True, default=str))
    cache = st.session_state.get('_an_cache')
    if cache is None or cache[0] != key:
        cache = (key, compute_analysis(data, s))
        st.session_state['_an_cache'] = cache
    return cache[1]


def quantity_catalog(A):
    """All quantities that can be shown as 2D maps or cross sections. Each has x axis, z (n_x × n_delays) and error."""
    X = 'R' if st.session_state.an_geometry == 'Reflection' else 'T'
    td, tde = A['td'], A['td_err']
    cat = {
        'E_ref(t)': dict(dom='t', z=td['ERef'], err=tde['ERef'], label='E_ref (V)', div=True),
        'E_pump(t)': dict(dom='t', z=td['EPump'], err=tde['EPump'], label='E_pump (V)', div=True),
        'ΔE(t) = E_pump − E_ref': dict(dom='t', z=A['dE'], err=A['dE_err'], label='ΔE (V)', div=True),
        'ΔE(t) / max|E_ref|': dict(dom='t', z=A['dE_norm'], err=A['dE_norm_err'], label='ΔE / max|E_ref|', div=True),
        'Channel 1 E1(t)': dict(dom='t', z=td['E1'], err=tde['E1'], label='E1 (V)', div=True),
        'Channel 2 E2(t)': dict(dom='t', z=td['E2'], err=tde['E2'], label='E2 (V)', div=True),
    }
    if 'T_amp' in A:
        mask = (A['freq'] >= st.session_state.an_fmin) & (A['freq'] <= st.session_state.an_fmax)
        ae = (lambda k: A['amp_err'][k][mask]) if A['has_fd_err'] else (lambda k: None)
        sig_e = A['sig_err']
        cat.update({
            '|E_ref(ω)|': dict(dom='f', z=np.abs(A['spec']['ERef'][mask]), err=ae('ERef'), label='|E_ref(ω)|', div=False),
            '|E_pump(ω)|': dict(dom='f', z=np.abs(A['spec']['EPump'][mask]), err=ae('EPump'), label='|E_pump(ω)|', div=False),
            '|ΔE(ω)|': dict(dom='f', z=np.abs(A['spec']['EPump'][mask] - A['spec']['ERef'][mask]), err=None, label='|ΔE(ω)|', div=False),
            '|E1(ω)|': dict(dom='f', z=np.abs(A['spec']['E1'][mask]), err=ae('E1'), label='|E1(ω)|', div=False),
            '|E2(ω)|': dict(dom='f', z=np.abs(A['spec']['E2'][mask]), err=ae('E2'), label='|E2(ω)|', div=False),
            f'|{X}(ω)| = |E_pump/E_ref|': dict(dom='f', z=A['T_amp'], err=A['T_amp_err'], label=f'|{X}|', div=False, center=1.0),
            f'Δ|{X}|/|{X}| = |{X}| − 1': dict(dom='f', z=A['T_amp'] - 1, err=A['T_amp_err'], label=f'Δ|{X}|/|{X}|', div=True),
            f'Phase φ_{X}(ω)': dict(dom='f', z=A['T_phase'], err=A['T_phase_err'], label=f'φ_{X} (rad)', div=True),
            f'Re(Δ{X}/{X}) = Re({X} − 1)': dict(dom='f', z=np.real(A['dT']), err=A['dT_re_err'], label=f'Re(Δ{X}/{X})', div=True),
            f'Im(Δ{X}/{X}) = Im({X} − 1)': dict(dom='f', z=np.imag(A['dT']), err=A['dT_im_err'], label=f'Im(Δ{X}/{X})', div=True),
            'Re Δσ (Tinkham)': dict(dom='f', z=np.real(A['sig']), err=np.real(sig_e) if sig_e is not None else None,
                                    label=f"Re Δσ ({A['sig_unit']})", div=True),
            'Im Δσ (Tinkham)': dict(dom='f', z=np.imag(A['sig']), err=np.imag(sig_e) if sig_e is not None else None,
                                    label=f"Im Δσ ({A['sig_unit']})", div=True),
            'Im Δσ / Re Δσ (Tinkham)': dict(dom='f', z=A['sig_ratio'], err=A['sig_ratio_err'], label='Im Δσ / Re Δσ', div=True),
        })
    for v in cat.values():
        v['x'] = A['t'] if v['dom'] == 't' else A['f']
        v['xlabel'] = 'THz time t (ps)' if v['dom'] == 't' else 'Frequency (THz)'
    return cat


def delay_axis_values(delays, mode):
    """Returns the y values to plot, a mask of the delays kept, and tick settings for the chosen delay axis."""
    keep = delays > 0 if mode.startswith('Log') else np.ones(len(delays), dtype=bool)
    d = delays[keep]
    if mode == 'Uniform spacing':
        y = np.arange(len(d), dtype=float)
        step = max(1, len(d) // 12)
        ticks = dict(tickmode='array', tickvals=y[::step], ticktext=[f"{v:g}" for v in d[::step]])
    else:
        y = d
        ticks = dict(type='log') if mode.startswith('Log') else {}
    return y, keep, ticks


def plot_map(q, delays, title, cmap, zmin, zmax, delay_mode, xr, dr, smooth, height=520, hlines=None, vlines=None, vbands=None, uirev=None):
    x = q['x']
    xsel = (x >= xr[0]) & (x <= xr[1])
    y, keep, ticks = delay_axis_values(delays, delay_mode)
    dsel = keep & (delays >= dr[0]) & (delays <= dr[1])
    y = y[(delays[keep] >= dr[0]) & (delays[keep] <= dr[1])]
    Z = q['z'][np.ix_(xsel, dsel)].T
    dvals = np.tile(delays[dsel][:, None], (1, xsel.sum()))
    fig = go.Figure(go.Heatmap(
        z=Z, x=x[xsel], y=y, customdata=dvals, colorscale=get_plotly_cmap(cmap), zmin=zmin, zmax=zmax,
        zsmooth='best' if smooth else False, colorbar=dict(title=dict(text=q['label'], side='right')),
        hovertemplate=f"{q['xlabel'].split(' (')[0]}: %{{x:.3f}}<br>τ: %{{customdata:.3g}} ps<br>z: %{{z:.4g}}<extra></extra>"))
    for hl in (hlines or []):
        if delay_mode.startswith('Log') and hl <= 0:
            continue
        yv = float(np.interp(hl, delays[dsel], y)) if delay_mode == 'Uniform spacing' else hl
        fig.add_hline(y=yv, line=dict(color='white', width=1.2, dash='dash'))
        fig.add_hline(y=yv, line=dict(color='black', width=0.6))
    for i, vl in enumerate(vlines or []):
        if vbands and vbands[i] > 0:
            fig.add_vrect(x0=vl - vbands[i] / 2, x1=vl + vbands[i] / 2, fillcolor='white', opacity=0.25, line_width=0)
        fig.add_vline(x=vl, line=dict(color='black', width=1, dash='dash'))
    fig.update_xaxes(title_text=q['xlabel'])
    fig.update_yaxes(title_text='Pump-probe delay τ (ps)', **ticks)
    return base_layout(fig, height=height, title=title, uirev=uirev, has_legend=False)


def color_limits(Z, div, center=None):
    Z = Z[np.isfinite(Z)]
    if Z.size == 0:
        return 0.0, 1.0
    if div:
        m = float(np.nanpercentile(np.abs(Z), 99.5))
        return -m, m
    if center is not None:
        m = float(np.nanpercentile(np.abs(Z - center), 99.5))
        return center - m, center + m
    return float(np.nanpercentile(Z, 0.5)), float(np.nanpercentile(Z, 99.5))


def band_average(q, positions, width):
    """Cuts at fixed x positions (average over ±width/2, or nearest point) for all delays."""
    x = q['x']
    traces = []
    for p in positions:
        sel = np.abs(x - p) <= width / 2 if width > 0 else np.zeros(len(x), dtype=bool)
        if sel.sum() == 0:
            sel = np.zeros(len(x), dtype=bool)
            sel[np.argmin(np.abs(x - p))] = True
        y = np.nanmean(q['z'][sel], axis=0)
        err = None
        if q['err'] is not None:
            err = np.sqrt(np.nansum(q['err'][sel]**2, axis=0)) / sel.sum()
        traces.append({'pos': p, 'x_used': (x[sel].min(), x[sel].max()), 'y': y, 'err': err})
    return traces


def exp_fit(tau, y, n_exp, start, end):
    """Fits y(τ) = Σ A_i exp(-(τ - τ_s)/τ_i) + C for τ_s ≤ τ ≤ τ_end. Returns (params, errors, names, curve x, curve y, R²)."""
    m = (tau >= start) & (tau <= end) & np.isfinite(y)
    if m.sum() < 2 * n_exp + 2:
        raise ValueError("Not enough points in the fit range.")
    tt, yy = tau[m] - start, y[m]
    span = max(tt.max(), 1e-3)
    C0 = float(np.mean(yy[-min(3, len(yy)):]))
    A0 = float(yy[0] - C0)
    if n_exp == 1:
        model = lambda t, A1, t1, C: A1 * np.exp(-t / t1) + C
        p0 = [A0, span / 5, C0]
        lb, ub = [-np.inf, 1e-6, -np.inf], [np.inf, np.inf, np.inf]
        names = ['A1', 'τ1 (ps)', 'C']
    else:
        model = lambda t, A1, t1, A2, t2, C: A1 * np.exp(-t / t1) + A2 * np.exp(-t / t2) + C
        p0 = [A0 / 2, span / 30, A0 / 2, span / 3, C0]
        lb, ub = [-np.inf, 1e-6, -np.inf, 1e-6, -np.inf], [np.inf] * 5
        names = ['A1', 'τ1 (ps)', 'A2', 'τ2 (ps)', 'C']
    pars, cov = curve_fit(model, tt, yy, p0=p0, bounds=(lb, ub), maxfev=20000)
    perr = np.sqrt(np.diag(cov)) if np.all(np.isfinite(cov)) else np.full(len(pars), np.nan)
    resid = yy - model(tt, *pars)
    r2 = 1 - np.sum(resid**2) / np.sum((yy - yy.mean())**2) if np.sum((yy - yy.mean())**2) > 0 else np.nan
    if n_exp == 2 and pars[1] > pars[3]:      # τ1 is always the fast component
        pars = pars[[2, 3, 0, 1, 4]]; perr = perr[[2, 3, 0, 1, 4]]
    xc = np.unique(np.concatenate([np.linspace(0, span, 300), np.geomspace(min(1e-3, span), span, 300)]))
    return pars, perr, names, xc + start, model(xc, *pars), r2


def scan_set_error_pct(S, keep):
    """Standard errors of E1 and E2 (RMS over time, % of the E_ref peak) of the scans S[keep] of one delay."""
    S = S[np.asarray(keep, dtype=bool)]
    if len(S) < 2:
        return np.nan, np.nan
    pk = np.max(np.abs(np.mean(S[:, 3], axis=0))) or 1.0
    err = np.std(S[:, 1:3], axis=0, ddof=1) / np.sqrt(len(S))
    return tuple(100 * np.sqrt(np.mean(err**2, axis=1)) / pk)


def no_data_info():
    st.info("👈 Import data in Tab 1 first.")


# ==========================================
# SIDEBAR: GLOBAL ANALYSIS SETTINGS
# ==========================================
ss = st.session_state
st.sidebar.header("Dataset")
if ss.trts is not None:
    st.sidebar.success(f"📂 {os.path.basename(ss.loaded_folder.rstrip(os.sep))}\n\n{len(ss.trts['delays'])} delays, "
                       f"{ss.trts['delays'].min():g} – {ss.trts['delays'].max():g} ps")
else:
    st.sidebar.caption("No data loaded.")

st.sidebar.divider()
st.sidebar.header("1. Geometry")
W(st.sidebar.radio, "Experiment geometry", ['Transmission', 'Reflection'], key='an_geometry', horizontal=True,
                 help="Changes labels (T or R) and the Tinkham formula used for the photoconductivity.")

st.sidebar.header("2. Spectra used for analysis")
W(st.sidebar.radio, "Source", [FD_AVG, FFT_TD], key='an_fft_source',
                 help="Fourier-domain average: spectra averaged scan by scan at import (window and padding from Tab 1), "
                      "with standard errors. FFT of averaged traces: do_fft_all_taus on the averaged E_ref/E_pump with the "
                      "window and time range below (no error bars).")
is_fd = ss.an_fft_source == FD_AVG
c1, c2 = st.sidebar.columns(2)
W(c1.selectbox, "Window", WINDOWS, key='an_win', disabled=is_fd)
W(c2.number_input, "Tukey α", min_value=0.0, max_value=1.0, step=0.05, key='an_tukey_alpha', disabled=is_fd or ss.an_win != 'tukey')
c1, c2, c3 = st.sidebar.columns(3)
W(c1.number_input, "t min (ps)", step=0.1, key='an_tmin', disabled=is_fd, format="%.2f")
W(c2.number_input, "t max (ps)", step=0.1, key='an_tmax', disabled=is_fd, format="%.2f")
W(c3.number_input, "Pad 2^n", min_value=0, max_value=20, step=1, key='an_pad', disabled=is_fd,
                help="Zero-pads to 2^n points. 1 pads to the next power of 2, 0 does not pad.")

st.sidebar.header("3. Frequency range")
c1, c2 = st.sidebar.columns(2)
W(c1.number_input, "f min (THz)", min_value=0.0, step=0.1, key='an_fmin', format="%.2f")
W(c2.number_input, "f max (THz)", min_value=0.0, step=0.1, key='an_fmax', format="%.2f")
c1, c2 = st.sidebar.columns(2)
W(c1.number_input, "2π fit f min", min_value=0.0, step=0.1, key='an_fit_fmin', format="%.2f",
                help="Frequency range of the linear fit used by get_T_trts to remove 2π offsets of the phase.")
W(c2.number_input, "2π fit f max", min_value=0.0, step=0.1, key='an_fit_fmax', format="%.2f")

st.sidebar.divider()
st.sidebar.header("4. Configuration")
c1, c2 = st.sidebar.columns(2)
cfg_folder = ss.loaded_folder or ss.imp_folder
if c1.button("💾 Save Config", width="stretch", disabled=not cfg_folder):
    try:
        with open(os.path.join(cfg_folder, CONFIG_NAME), 'w') as f:
            json.dump({k: ss[k] for k in CONFIG_KEYS}, f, indent=4)
        st.sidebar.success(f"Saved `{CONFIG_NAME}`.")
    except Exception as e:
        st.sidebar.error(f"Failed to save config: {e}")
if c2.button("📂 Load Config", width="stretch", disabled=not cfg_folder):
    try:
        cfg = load_config(cfg_folder, CONFIG_KEYS)
        if cfg is None:
            st.sidebar.warning(f"No `{CONFIG_NAME}` in the data folder.")
        else:
            rerun_with(cfg)
    except Exception as e:
        st.sidebar.error(f"Failed to load config: {e}")


# ==========================================
# MAIN TABS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs(["1. Import Raw Data", "2. Signals & Spectra", "3. 2D Maps", "4. Cross Sections"])

# ==========================================
# TAB 1: IMPORT
# ==========================================
with tab1:
    st.header("1. Import & Average Raw Data")
    st.caption("Finds every `* Average.*` file (one per pump-probe delay), reads its delay and number of averages from the "
               "header, and averages the individual scans as in `scripts/AverageFD.py`.")
    col_btn, col_path = st.columns([1, 4])
    with col_btn:
        if st.button("📁 Browse Folder", width="stretch"):
            chosen = select_folder()
            if chosen:
                rerun_with({'imp_folder': chosen})
    W(col_path.text_input, "Data folder", key='imp_folder', label_visibility="collapsed", placeholder="Path to the folder with the raw data")

    st.subheader("Files")
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.text_input, "File extension (posfix)", key='imp_posfix')
    W(c2.text_input, "Average-file marker", key='imp_marker', help="Files named 'PREFIX HHMM <marker><posfix>' are the average files.")
    W(c3.checkbox, "N averages from header", key='imp_auto_navg', help="Reads 'Averages: N' from each average file.")
    W(c4.number_input, "N averages", min_value=1, step=1, key='imp_navg', disabled=ss.imp_auto_navg)
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.checkbox, "Stop at next delay's files", key='imp_stop_next',
                help="Scans of a delay are only searched until the time stamp of the next average file.")
    W(c2.number_input, "Channel 1 column", min_value=1, step=1, key='imp_ch1_col', help="Column of the raw files with lock-in channel 1 (column 0 is time).")
    W(c3.number_input, "Channel 2 column", min_value=1, step=1, key='imp_ch2_col')
    W(c4.number_input, "Delay of first data file (ps)", step=0.1, key='imp_first_delay', format="%.3f",
      help="Pump-probe delay of the first data file (first average file in acquisition order). All delays are shifted "
           "by the same amount: e.g. -1 when the header says 0 ps moves every delay 1 ps earlier.")

    st.subheader("Processing")
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.number_input, "Background max time (ps)", step=0.05, key='imp_max_t_bg', format="%.3f",
                    help="Mean of channel 1 before this time is subtracted (max_t_bg).")
    W(c2.number_input, "Maximum time (ps)", min_value=0.0, step=0.5, key='imp_max_time', format="%.2f",
      help="Clips the time window to 0 ≤ t ≤ this value (after the background subtraction), before the FFT and the "
           "time- and Fourier-domain averages. 0 keeps the full time window.")
    W(c3.selectbox, "Reference sign (ref_sign)", list(REF_SIGNS.keys()), key='imp_ref_sign', format_func=lambda k: f"'{k}':  {REF_SIGNS[k]}")
    c4.markdown(f"<p style='font-size:0.85rem; color:#666; margin-top:0.4rem'>Channels are converted to volts with the lock-in "
                f"sensitivities in each average file's header (factor = sensitivity / {LOCKIN_FULL_SCALE:g} V).</p>",
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.selectbox, "FFT window", WINDOWS, key='imp_window')
    W(c2.number_input, "Tukey α", min_value=0.0, max_value=1.0, step=0.05, key='imp_tukey_alpha', disabled=ss.imp_window != 'tukey')
    W(c3.number_input, "Pad to 2^n (power_of_2)", min_value=0, max_value=20, step=1, key='imp_pad_p2',
                    help="1 pads to the next power of 2, 0 does not pad.")
    W(c4.selectbox, "Phase error method", list(PHASE_METHODS.keys()), key='imp_phase_method', format_func=lambda k: PHASE_METHODS[k])
    W(c5.checkbox, "Subtract 2π phase offsets ⚠️", key='imp_subt_phase', disabled=ss.imp_phase_method != 'unwrap',
      help="Not recommended for reflection measurements: the phase of a reflected pulse can have a real offset "
           "(e.g. ±π), which the fit would remove.")
    c5.caption("⚠️ Not recommended for reflection measurements.")
    if ss.imp_subt_phase and ss.imp_phase_method == 'unwrap' and ss.an_geometry == 'Reflection':
        st.warning("Geometry is set to reflection: subtracting 2π phase offsets is not recommended.")
    c1, c2, _, _, _ = st.columns(5)
    W(c1.number_input, "Phase fit f min (THz)", step=0.1, key='imp_phase_fmin', disabled=ss.imp_phase_method != 'unwrap' or not ss.imp_subt_phase)
    W(c2.number_input, "Phase fit f max (THz)", step=0.1, key='imp_phase_fmax', disabled=ss.imp_phase_method != 'unwrap' or not ss.imp_subt_phase)

    if st.button("📥 Import & Average", type="primary", width="stretch"):
        folder = ss.imp_folder.strip()
        if not folder or not os.path.isdir(folder):
            st.error("Please select a valid data folder first.")
        else:
            progress = st.progress(0.0, text="Importing...")
            try:
                # Exclusions: kept when importing the same folder again, else taken from the folder's config (if any)
                if folder == ss.loaded_folder:
                    excl = sorted(set(ss.imp_excluded))
                else:
                    excl = (load_config(folder, ['imp_excluded']) or {}).get('imp_excluded', [])
                kw = dict(get_import_kwargs(ss), lockin_full_scale=LOCKIN_FULL_SCALE)
                data = import_trts_rawdata(folder, **kw, exclude_files=excl,
                                           progress_callback=lambda i, n, f: progress.progress(i / max(n, 1), text=f"Importing {f}"))
                ss['_import_kwargs'] = kw
                ss.trts = data
                ss.data_version += 1
                ss.loaded_folder = folder
                ss.pop('_an_cache', None)
                pending = set_dynamic_defaults(data)
                pending['imp_excluded'] = excl
                msgs = [f"{len(data['excluded_files'])} file(s) excluded from the averages (see 2. Data Quality)."] if excl else []
                cfg = load_config(folder, list(ANALYSIS_DEFAULTS) + list(MODEL_DEFAULTS))
                if cfg:
                    pending.update(cfg)
                    msgs.append(f"Loaded analysis parameters from `{CONFIG_NAME}`.")
                else:
                    msgs.append("No config found. Dynamic defaults applied from the dataset.")
                ss.import_msgs = msgs
                rerun_with(pending)
            except Exception as e:
                progress.empty()
                st.error(f"Import failed: {e}")

    data = ss.trts
    if data is not None:
        for m in ss.import_msgs:
            st.info(m)
        st.divider()
        st.subheader(f"Imported: `{ss.loaded_folder}`")
        t = data['td']['ERef']['time'].values
        freq = data['fd']['ERef']['freq'].values
        n_scans = [f['n_scans'] for f in data['files']]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Pump-probe delays", len(data['delays']))
        m2.metric("Delay range (ps)", f"{data['delays'].min():g} – {data['delays'].max():g}")
        m3.metric("Scans per delay", f"{min(n_scans)}" if min(n_scans) == max(n_scans) else f"{min(n_scans)} – {max(n_scans)}")
        m4.metric("Time points", f"{len(t)} × {1e3 * abs(t[1] - t[0]):.3g} fs")
        m5.metric("Freq. resolution", f"{1e3 * freq[1]:.3g} GHz")
        if data['warnings']:
            with st.expander(f"⚠️ Warnings ({len(data['warnings'])})", expanded=True):
                for w in data['warnings']:
                    st.markdown(f"- {w}")

        st.caption(f"First data file: `{data['first_file']}` (header delay {data['first_file_header_delay']:g} ps). "
                   + (f"All delays shifted by {data['delay_offset']:+g} ps." if data['delay_offset'] != 0 else "Delays not shifted."))
        sens_pairs = sorted({(fmt_volts(sv.get(1)), fmt_volts(sv.get(2))) for f in data['files'] for sv in f['sensitivity']})
        if len(sens_pairs) == 1:
            st.caption(f"Lock-in sensitivities: channel 1 = {sens_pairs[0][0]}, channel 2 = {sens_pairs[0][1]} in all files. "
                       f"Fields are in volts.")
        else:
            st.warning(f"Lock-in sensitivities change between files ({len(sens_pairs)} combinations). Each file is scaled "
                       f"with its own sensitivities; see the table below.")
        files_df = pd.DataFrame([{'Delay (ps)': f['delay'], 'Average file(s)': ", ".join(f['average_files']),
                                  'Header delay (ps)': ", ".join(f"{hd:g}" for hd in f['header_delays']),
                                  'N scans': f['n_scans'], 'Excluded': ", ".join(f['excluded_files']),
                                  'Lock-in 1': ", ".join(fmt_volts(sv.get(1)) for sv in f['sensitivity']),
                                  'Lock-in 2': ", ".join(fmt_volts(sv.get(2)) for sv in f['sensitivity']),
                                  'Factor ch. 1': ", ".join(f"{fc[0]:g}" for fc in f['factors']),
                                  'Factor ch. 2': ", ".join(f"{fc[1]:g}" for fc in f['factors']),
                                  'Scan files used': ", ".join(f['scan_files'])} for f in data['files']])
        with st.expander("📋 Files used per delay", expanded=False):
            st.dataframe(files_df, width="stretch", hide_index=True)
        with st.expander("📄 Header of the first average file (metadata)"):
            st.code(data['files'][0]['header'], language=None)
            st.json(data['files'][0]['fields'])

        st.subheader("Export (AverageFD format)")
        st.caption("Writes Pumpindex.dat, PumpTimes.dat, E1/E2/ERef/EPump.dat, ERef/EPump_fd.dat and ERef/EPump_std_fd.dat, "
                   "with the delays sorted.")
        if 'exp_folder' not in ss or not ss.exp_folder:
            put('exp_folder', ss.loaded_folder)
        c1, c2 = st.columns([4, 1])
        W(c1.text_input, "Output folder", key='exp_folder', label_visibility="collapsed")
        if c2.button("💾 Export .dat files", width="stretch"):
            try:
                written = save_trts_averagefd_files(data, ss.exp_folder)
                st.success(f"Wrote {len(written)} files to `{ss.exp_folder}`.")
            except Exception as e:
                st.error(f"Export failed: {e}")
    else:
        st.info("Select a folder and press **Import & Average**.")

    # ------------------------------------------------------------------
    # Data quality: delays with large errors and noisy individual files
    # ------------------------------------------------------------------
    st.divider()
    st.header("2. Data Quality & File Selection")
    st.caption("Each scan file is compared with the other scans of the same pump-probe delay. Its channel 1 is fitted to "
               "their median as a·E1(t − δt), which separates an **amplitude** change, a **time shift** (jitter or drift of "
               "the THz delay line) and the remaining **noise**. Noise values are relative to the typical scan at that delay "
               "(×1 = typical), so a delay that is noisy as a whole does not flag all of its files: such delays show up in "
               "the error plot below instead.")
    if ss.get('_excl_error'):
        st.error(ss.pop('_excl_error'))
    if data is None:
        st.info("Import data first.")
    else:
        c1, c2, c3 = st.columns(3)
        W(c1.number_input, "Noise threshold (× typical at that delay)", min_value=1.0, step=0.1, format="%.2f", key='q_ratio',
          help="A file is flagged when its noise, E2 noise or background noise is this many times the median of the "
               "files at the same delay.")
        W(c2.number_input, "Outlier threshold (robust z-score)", min_value=1.0, step=0.5, format="%.1f", key='q_z',
          help="Amplitude changes and time shifts are flagged when their robust z-score (deviation from the median in units "
               "of 1.4826·MAD, over all files) is above this value. Delays are flagged when the z-score of their error is.")
        q = flag_trts_scans(data['scan_quality'], ss.q_ratio, ss.q_z)
        de = trts_delay_errors(data, ss.q_z)
        excluded = set(data['excluded_files'])
        q['excluded'] = q['file'].isin(excluded)
        all_cols = list(dict.fromkeys(q['column']))         # every delay, also those dropped by the exclusions
        n_flag_active = int((q['flagged'] & ~q['excluded']).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Flagged files", f"{int(q['flagged'].sum())} / {len(q)}")
        m2.metric("Flagged, in use", n_flag_active, help="Flagged files that are still included in the averages.")
        m3.metric("Excluded", len(excluded), help="Files left out of the averages.")
        m4.metric("Noisy delays", int(de['flagged'].sum()), help="Delays whose averaged errors are unusually large.")

        # --- Delays ---
        st.subheader("Error level per pump-probe delay")
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.38, 0.38, 0.24])
        for r, (k, lbl, color) in enumerate([('E1', 'E1 (ch. 1)', COLORS['E1']), ('E2', 'E2 (ch. 2)', COLORS['E2'])], start=1):
            fig.add_trace(go.Scatter(x=de['column'], y=de[f'err_{k}_pct'], mode='lines+markers', name=f'{k} error',
                                     line=dict(color=color), marker=dict(size=6)), row=r, col=1)
            bad = de[de[f'z_{k}'] > ss.q_z]
            fig.add_trace(go.Scatter(x=bad['column'], y=bad[f'err_{k}_pct'], mode='markers', name='large error',
                                     marker=dict(size=14, color='rgba(0,0,0,0)', line=dict(color='#d62728', width=2)),
                                     showlegend=(r == 1), legendgroup='bad'), row=r, col=1)
            fig.update_yaxes(title_text=f'{k} error (%)', row=r, col=1)
        counts = q.groupby('column', sort=False).agg(flagged=('flagged', 'sum'), excluded=('excluded', 'sum')).reindex(all_cols)
        fig.add_trace(go.Bar(x=all_cols, y=counts['flagged'], name='flagged', marker_color='#ff7f0e'), row=3, col=1)
        fig.add_trace(go.Bar(x=all_cols, y=counts['excluded'], name='excluded', marker_color='#7f7f7f'), row=3, col=1)
        fig.update_yaxes(title_text='Files', row=3, col=1)
        fig.update_xaxes(type='category', categoryorder='array', categoryarray=all_cols)
        fig.update_xaxes(title_text='Pump-probe delay τ (ps), uniform spacing', row=3, col=1)
        fig.update_layout(barmode='group')
        st.plotly_chart(base_layout(fig, height=520, uirev='q_delays'), width="stretch")
        st.caption("Standard error of the averaged E1 and E2 (RMS over the time window, % of the E_ref peak) with the files "
                   "currently used. Circled: robust z-score above the outlier threshold.")
        bad = de[de['flagged']]
        if len(bad):
            items = []
            for _, r in bad.iterrows():
                nf = int(q[(q['column'] == r['column']) & q['flagged'] & ~q['excluded']].shape[0])
                items.append(f"**{r['column']} ps** (E1 {r['err_E1_pct']:.2f}%, E2 {r['err_E2_pct']:.2f}%; "
                             f"{nf} flagged file{'s' if nf != 1 else ''} still averaged)")
            st.warning("Unusually large errors at " + "; ".join(items) + ".")

        # --- Files ---
        st.subheader("Individual files")
        status = lambda r: '⛔ excluded' if r['excluded'] else ('🚩 flagged' if r['flagged'] else '✓ ok')
        q['Status'] = q.apply(status, axis=1)
        W(st.radio, "List", Q_LISTS, key='q_list', horizontal=True, label_visibility='collapsed')
        shown = q if ss.q_list == 'All files' else q[q['flagged'] | q['excluded']]
        table = pd.DataFrame({'Status': shown['Status'], 'Delay (ps)': shown['delay'], 'File': shown['file'],
                              'Reason': shown['reason'], 'Noise ×': shown['noise_ratio'], 'E2 noise ×': shown['noise_E2_ratio'],
                              'Background ×': shown['bg_ratio'], 'Amplitude (%)': shown['amp_pct'], 'Time shift (fs)': shown['shift_fs']})
        st.dataframe(table, width="stretch", hide_index=True, height=min(38 + 35 * len(table), 330),
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ['Noise ×', 'E2 noise ×', 'Background ×']}
                     | {'Amplitude (%)': st.column_config.NumberColumn(format="%+.1f"),
                        'Time shift (fs)': st.column_config.NumberColumn(format="%+.1f"),
                        'Delay (ps)': st.column_config.NumberColumn(format="%g")})

        # --- Inspect one file ---
        st.subheader("Inspect a file")
        if shown.empty:
            st.info("No flagged or excluded files. Choose **All files** to inspect any file.")
        else:
            labels = {r['file']: f"{r['Status'].split()[0]}  τ = {r['column']} ps  ·  {r['file']}" + (f"  —  {r['reason']}" if r['reason'] else '')
                      for _, r in shown.iterrows()}
            if ss.get('q_file') not in labels:
                put('q_file', next(iter(labels)))
            W(st.selectbox, "File", list(labels), key='q_file', format_func=lambda f: labels.get(f, f))
            r = q[q['file'] == ss.q_file].iloc[0]
            S = data['scans_all'][r['column']]
            i = int(r['index'])
            col_scans = q[q['column'] == r['column']].sort_values('index')
            others = [j for j in range(len(S)) if j != i]

            if r['excluded']:
                st.markdown(f"⛔ **Excluded from the averages**" + (f" (flagged: {r['reason']})" if r['flagged'] else ""))
            elif r['flagged']:
                st.markdown(f"🚩 **Flagged:** {r['reason']}")
            else:
                st.markdown("✓ **Not flagged**")
            with st.container(key='q_metrics'):
                m = st.columns(5)
                m[0].metric("Amplitude", f"{r['amp_pct']:+.1f}%", help="E1 amplitude relative to the other files of this delay.")
                m[1].metric("Time shift", f"{r['shift_fs']:+.1f} fs", help="Time shift of E1 relative to the other files of this delay.")
                m[2].metric("Noise", f"×{r['noise_ratio']:.2f}", help="E1 residual after removing amplitude and shift, relative to the typical file at this delay.")
                m[3].metric("E2 noise", f"×{r['noise_E2_ratio']:.2f}", help="Deviation of E2 from the other files, relative to the typical file at this delay.")
                m[4].metric("Background", f"×{r['bg_ratio']:.2f}", help="Noise before the THz pulse, relative to the typical file at this delay.")

            # Effect of excluding / including this file on the errors of its delay
            keep_now = ~col_scans['excluded'].values
            keep_new = keep_now.copy()
            keep_new[i] = not keep_now[i]
            e_now, e_new = scan_set_error_pct(S, keep_now), scan_set_error_pct(S, keep_new)
            verb = "Including it again" if r['excluded'] else "Excluding it"
            fmt = lambda v: "–" if not np.isfinite(v) else f"{v:.2f}%"
            st.caption(f"{verb} changes the standard error at τ = {r['column']} ps from E1 {fmt(e_now[0])} → {fmt(e_new[0])}, "
                       f"E2 {fmt(e_now[1])} → {fmt(e_new[1])} (% of the E_ref peak), with {int(keep_new.sum())} of {len(S)} files.")

            t = S[i, 0]
            med = np.median(S[others], axis=0) if others else S[i]
            fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.1, horizontal_spacing=0.08,
                                subplot_titles=["E1 (ch. 1)", "E2 (ch. 2, pump-induced)",
                                                "E1 − median of the other files", "E2 − median of the other files"])
            for cc, ch in [(1, 1), (2, 2)]:
                for n_o, j in enumerate(others):
                    exc = bool(col_scans['excluded'].values[j])
                    for rr, y in [(1, S[j, ch]), (2, S[j, ch] - med[ch])]:
                        fig.add_trace(go.Scatter(x=t, y=y, mode='lines', line=dict(color='#9e9e9e', width=0.8, dash='dot' if exc else 'solid'),
                                                 opacity=0.6, name='other files at this delay', legendgroup='oth', hoverinfo='skip',
                                                 showlegend=(n_o == 0 and cc == 1 and rr == 1)), row=rr, col=cc)
                fig.add_trace(go.Scatter(x=t, y=med[ch], mode='lines', line=dict(color='black', width=1.2, dash='dash'),
                                         name='median of the other files', legendgroup='med', showlegend=(cc == 1)), row=1, col=cc)
                fig.add_trace(go.Scatter(x=t, y=S[i, ch], mode='lines', line=dict(color='#d62728', width=1.6),
                                         name=r['file'], legendgroup='sel', showlegend=(cc == 1)), row=1, col=cc)
                fig.add_trace(go.Scatter(x=t, y=S[i, ch] - med[ch], mode='lines', line=dict(color='#d62728', width=1.4),
                                         name=r['file'], legendgroup='sel', showlegend=False), row=2, col=cc)
                fig.update_xaxes(title_text="THz time t (ps)", row=2, col=cc)
            fig.update_yaxes(title_text="Field (V)", row=1, col=1)
            fig.update_yaxes(title_text="Difference (V)", row=2, col=1)
            st.plotly_chart(base_layout(fig, height=600, uirev='q_inspect'), width="stretch")
            st.caption("Grey: the other files of this delay (dotted if excluded). The difference plots show how far each file is "
                       "from the median of the others: a file whose red trace is much larger than the grey ones is an outlier.")

            c1, c2, c3 = st.columns(3)
            if r['excluded']:
                if c1.button("↩️ Include this file again", width="stretch", type="primary"):
                    rerun_with({'imp_excluded': sorted(excluded - {r['file']})})
            else:
                if c1.button("⛔ Exclude this file from the averages", width="stretch", type="primary",
                             disabled=int(keep_now.sum()) <= 1, help="At least one file per delay must remain."):
                    rerun_with({'imp_excluded': sorted(excluded | {r['file']})})
            to_excl = set(q.loc[q['flagged'] & ~q['excluded'], 'file'])
            if c2.button(f"⛔ Exclude all flagged files ({len(to_excl)})", width="stretch", disabled=not to_excl):
                rerun_with({'imp_excluded': sorted(excluded | to_excl)})
            if c3.button(f"↩️ Include all files ({len(excluded)} excluded)", width="stretch", disabled=not excluded):
                rerun_with({'imp_excluded': []})
        if excluded:
            st.caption("Excluded: " + ", ".join(f"`{f}`" for f in sorted(excluded))
                       + ". Saved with **Save Config** and applied again when this folder is imported.")

    # ------------------------------------------------------------------
    # Material model used to back out the response functions
    # ------------------------------------------------------------------
    st.divider()
    st.header("3. Material Response Model")
    st.caption("Used to calculate the photoconductivity Δσ from the measured transmission/reflection with the Tinkham "
               "formula (thin photoexcited layer of thickness d on top of the unpumped material, index n_sub).")
    if ss.get('_model_msg'):
        st.success(ss.pop('_model_msg'))

    # --- Thickness of the photoexcited layer ---
    st.subheader("Photoexcited layer thickness")
    W(st.radio, "Thickness", [D_MANUAL, D_SKIN], key='mdl_d_mode', horizontal=True, label_visibility="collapsed")
    is_skin = ss.mdl_d_mode == D_SKIN
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.number_input, "d (nm)", min_value=1e-3, step=10.0, key='mdl_d_nm', format="%.2f", disabled=is_skin)
    W(c2.number_input, "Resistivity ρ", min_value=1e-12, step=0.1, key='mdl_rho', format="%.4g", disabled=not is_skin,
      help="DC resistivity of the material.")
    W(c3.selectbox, "ρ units", list(RHO_UNITS.keys()), key='mdl_rho_unit', disabled=not is_skin)
    W(c4.number_input, "Pump wavelength (nm)", min_value=1.0, step=10.0, key='mdl_lambda_nm', format="%.1f", disabled=not is_skin)
    W(c5.checkbox, "Use intensity depth δ/2", key='mdl_intensity', disabled=not is_skin,
      help="The field decays over the skin depth δ, the pump intensity (and so the excitation) over δ/2.")
    if is_skin:
        delta = skin_depth(ss.mdl_rho * RHO_UNITS[ss.mdl_rho_unit], ss.mdl_lambda_nm * 1e-9)
        st.info(f"Skin depth δ = √(2ρ/(ωμ₀)) = **{delta * 1e9:.4g} nm** at λ = {ss.mdl_lambda_nm:g} nm  →  "
                f"d = **{layer_thickness(ss) * 1e9:.4g} nm**" + (" (δ/2)" if ss.mdl_intensity else " (δ)"))

    # --- Index of the unpumped material ---
    st.subheader("Refractive index of the unpumped material (n_sub)")
    W(st.radio, "n_sub", [N_CONST, N_MODEL], key='mdl_n_mode', horizontal=True, label_visibility="collapsed")
    is_model = ss.mdl_n_mode == N_MODEL
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.number_input, "n_sub (Re)", step=0.1, key='mdl_n_re', format="%.3f", disabled=is_model)
    W(c2.number_input, "n_sub (Im)", step=0.01, key='mdl_n_im', format="%.3f", disabled=is_model)
    W(c3.number_input, "ε∞", step=0.5, key='mdl_eps_inf', format="%.4g", disabled=not is_model)
    W(c5.selectbox, "Δσ units", list(SIG_UNITS.keys()), key='mdl_sig_unit')

    if is_model:
        st.markdown("**Model:** ε(f) = ε∞ − f_p²/(f² + ifγ) [Drude] − f_p²/(f² + ifγ)·(1 + cγ/(γ − if)) [Drude-Smith] "
                    "+ Σ f_p²/(f_0² − f² − ifγ) [Lorentz], all frequencies in THz; n_sub = √ε. "
                    "Add or remove terms with the table (f0 is used by Lorentz terms only, c by Drude-Smith only).")
        base = pd.DataFrame(ss.mdl_table_base, columns=TABLE_COLS)
        edited = st.data_editor(
            base, key=f"mdl_editor_{ss.mdl_editor_ver}", num_rows="dynamic", hide_index=True, width="stretch",
            column_config={
                'Term': st.column_config.SelectboxColumn("Term", options=TERM_TYPES, required=True, default='Lorentz'),
                'f0 (THz)': st.column_config.NumberColumn("f0 (THz)", format="%.4g"),
                'fp (THz)': st.column_config.NumberColumn("fp (THz)", format="%.4g"),
                'γ (THz)': st.column_config.NumberColumn("γ (THz)", format="%.4g"),
                'c': st.column_config.NumberColumn("c", format="%.4g"),
            })
        rows = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                for r in edited.to_dict('records')]
        if rows != ss.mdl_table:
            ss.mdl_table = rows

        with st.expander("📥 Import parameters from a TDS GUI fit-parameter file (.csv)"):
            up = st.file_uploader("Fit-parameter file exported by the TDS GUI", type=['csv'], key='mdl_upload')
            c1, c2 = st.columns([3, 1])
            src = W(c1.radio, "Values to use", list(TDS_SOURCES.keys()), horizontal=True, key='mdl_tds_source')
            if c2.button("Load parameters", width="stretch", disabled=up is None):
                try:
                    text = up.getvalue().decode('utf-8', errors='ignore')
                    terms, params, missing = read_tds_fit_params(text, source=TDS_SOURCES[src])
                    pend = {'mdl_n_mode': N_MODEL, 'mdl_eps_inf': float(params[0]), 'mdl_table': model_to_table(terms, params)}
                    msg = f"Loaded {len(terms)} terms ({', '.join(terms) or 'ε∞ only'}) from `{up.name}` ({src.lower()} values)."
                    if '"Amplitude"' in text:
                        msg += " The amplitude-correction term is not part of the material and was ignored."
                    if missing:
                        msg += " Not in the file (set to defaults): " + ", ".join(missing) + "."
                    ss['_model_msg'] = msg
                    rerun_with(pend)
                except Exception as e:
                    st.error(f"Could not read the file: {e}")

        # Preview of n_sub(f)
        if ss.trts is not None and ss.an_fmax > ss.an_fmin:
            fprev = np.linspace(max(0.01, ss.an_fmin), ss.an_fmax, 400)
        else:
            fprev = np.linspace(0.05, 5.0, 400)
        nprev = substrate_index(fprev, ss)
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=["Refractive index", "Dielectric function"])
        add_trace_err(fig, fprev, np.real(nprev), None, 'n', COLORS['real'], 1, 1, False)
        add_trace_err(fig, fprev, np.imag(nprev), None, 'κ', COLORS['imag'], 1, 1, False)
        add_trace_err(fig, fprev, np.real(nprev**2), None, 'ε₁', COLORS['real'], 1, 2, False, dash='dash')
        add_trace_err(fig, fprev, np.imag(nprev**2), None, 'ε₂', COLORS['imag'], 1, 2, False, dash='dash')
        fig.update_xaxes(title_text='Frequency (THz)')
        st.plotly_chart(base_layout(fig, height=360, uirev='mdl_prev'), width="stretch")


# ==========================================
# TAB 2: SIGNALS & SPECTRA (one delay at a time)
# ==========================================
with tab2:
    st.header("2. Signals & Spectra")
    if ss.trts is None:
        no_data_info()
    else:
        data = ss.trts
        A = get_analysis()
        for e in A['errors']:
            st.error(e)
        cols = data['columns']
        if ss.get('t2_delay') not in cols:
            put('t2_delay', cols[len(cols) // 2])
        with st.container(key='t2_sticky'):     # pinned to the top of the page (CSS above)
            c_sl, c_lk = st.columns([4, 1], vertical_alignment='center')
            with c_sl:
                W(st.select_slider, "Pump-probe delay τ", options=cols, key='t2_delay', format_func=fmt_delay)
            with c_lk:
                W(st.toggle, "🔒 Lock y-axes", key='t2_lock_y',
                  help="Freezes every y-axis below at the range it has at the current delay, so the scale stays put "
                       "while you move the delay slider. Zoom/pan still works; double-click a plot to return to the locked range.")
                # The reference delay is the one shown when the lock was switched on
                if ss.t2_lock_y:
                    if ss.get('_t2_lock_tau') not in cols:
                        ss['_t2_lock_tau'] = ss.t2_delay
                    st.caption(f"Locked at τ = {fmt_delay(ss['_t2_lock_tau'])}")
                else:
                    ss.pop('_t2_lock_tau', None)
        j = cols.index(ss.t2_delay)
        tau_lbl = fmt_delay(ss.t2_delay)
        X = 'R' if ss.an_geometry == 'Reflection' else 'T'

        c1, c2, c3 = st.columns(3)
        W(c1.checkbox, "Show individual scans", key='t2_scans')
        W(c2.checkbox, "Show error bands (± standard error)", key='t2_err')
        t = A['t']
        show_err = ss.t2_err
        lock = ss.t2_lock_y
        jl = cols.index(ss['_t2_lock_tau']) if lock else j     # column whose ranges the axes are frozen at
        scans_l = data['scans'][cols[jl]] if ss.t2_scans else []

        # --- Time domain ---
        st.subheader("Time domain")
        col_a, col_b = st.columns(2)
        with col_a:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                                specs=[[{"secondary_y": True}], [{}]],
                                subplot_titles=["Lock-in channels (processed)", "Raw columns (mean of scans, no processing)"])
            if ss.t2_scans:
                for i, sc in enumerate(data['scans'][ss.t2_delay]):
                    fig.add_trace(go.Scatter(x=sc[0], y=sc[1], mode='lines', line=dict(color=COLORS['E1'], width=0.7), opacity=0.35,
                                             showlegend=(i == 0), name='E1 scans', legendgroup='E1s'), row=1, col=1, secondary_y=False)
                    fig.add_trace(go.Scatter(x=sc[0], y=sc[2], mode='lines', line=dict(color=COLORS['E2'], width=0.7), opacity=0.35,
                                             showlegend=(i == 0), name='E2 scans', legendgroup='E2s'), row=1, col=1, secondary_y=True)
            add_trace_err(fig, t, A['td']['E1'][:, j], A['td_err']['E1'][:, j], 'E1 (ch. 1)', COLORS['E1'], 1, 1, show_err, secondary_y=False)
            add_trace_err(fig, t, A['td']['E2'][:, j], A['td_err']['E2'][:, j], 'E2 (ch. 2, right axis)', COLORS['E2'], 1, 1, show_err, secondary_y=True)
            raw = data['raw_mean'][ss.t2_delay]
            raw_cols = sequence_colors(raw.shape[0] - 1, 'tab10')
            for k in range(1, raw.shape[0]):
                fig.add_trace(go.Scatter(x=raw[0], y=raw[k], mode='lines', name=f'raw col {k}', line=dict(color=raw_cols[k - 1], width=1.2)),
                              row=2, col=1)
            fig.update_yaxes(title_text="E1 (V)", row=1, col=1, secondary_y=False)
            fig.update_yaxes(title_text="E2 (V)", row=1, col=1, secondary_y=True)
            fig.update_yaxes(title_text="Raw (as saved)", row=2, col=1)
            fig.update_xaxes(title_text="THz time t (ps)", row=2, col=1)
            if lock:
                for k, ci, sec in [('E1', 1, False), ('E2', 2, True)]:
                    lock_y(fig, with_err(A['td'][k][:, jl], A['td_err'][k][:, jl], show_err) + [sc[ci] for sc in scans_l],
                           row=1, col=1, secondary_y=sec)
                lock_y(fig, [data['raw_mean'][cols[jl]][1:]], row=2, col=1)
            st.plotly_chart(base_layout(fig, height=620, uirev='t2_ch'), width="stretch")
        with col_b:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                                subplot_titles=[f"Reference and pumped fields at τ = {tau_lbl}", "Pump-induced change"])
            if ss.t2_scans:
                for i, sc in enumerate(data['scans'][ss.t2_delay]):
                    for k, nm in [(3, 'ERef'), (4, 'EPump')]:
                        fig.add_trace(go.Scatter(x=sc[0], y=sc[k], mode='lines', line=dict(color=COLORS[nm], width=0.7), opacity=0.3,
                                                 showlegend=False, hoverinfo='skip'), row=1, col=1)
            add_trace_err(fig, t, A['td']['ERef'][:, j], A['td_err']['ERef'][:, j], 'E_ref', COLORS['ERef'], 1, 1, show_err)
            add_trace_err(fig, t, A['td']['EPump'][:, j], A['td_err']['EPump'][:, j], 'E_pump', COLORS['EPump'], 1, 1, show_err, dash='dash')
            if ss.t2_dE_mode == 'ΔE':
                add_trace_err(fig, t, A['dE'][:, j], A['dE_err'][:, j], 'ΔE = E_pump − E_ref', COLORS['dE'], 2, 1, show_err)
                fig.update_yaxes(title_text="ΔE (V)", row=2, col=1)
            else:
                add_trace_err(fig, t, 100 * A['dE_norm'][:, j], 100 * A['dE_norm_err'][:, j], 'ΔE / max|E_ref|', COLORS['dE'], 2, 1, show_err)
                fig.update_yaxes(title_text="ΔE / max|E_ref| (%)", row=2, col=1)
            fig.add_vline(x=A['t_peak'], line=dict(color='gray', dash='dot', width=1))
            fig.update_yaxes(title_text="E (V)", row=1, col=1)
            fig.update_xaxes(title_text="THz time t (ps)", row=2, col=1)
            if lock:
                lock_y(fig, sum([with_err(A['td'][k][:, jl], A['td_err'][k][:, jl], show_err) for k in ['ERef', 'EPump']], [])
                       + [sc[3:5] for sc in scans_l], row=1, col=1)
                if ss.t2_dE_mode == 'ΔE':
                    lock_y(fig, with_err(A['dE'][:, jl], A['dE_err'][:, jl], show_err), row=2, col=1)
                else:
                    lock_y(fig, with_err(100 * A['dE_norm'][:, jl], 100 * A['dE_norm_err'][:, jl], show_err), row=2, col=1)
            st.plotly_chart(base_layout(fig, height=620, uirev='t2_ref'), width="stretch")
            W(st.radio, "Differential display", ['ΔE', 'ΔE / max|E_ref|'], key='t2_dE_mode', horizontal=True)

        # --- Fourier domain ---
        st.subheader("Fourier transforms")
        c1, c2, c3 = st.columns([1, 1, 2])
        W(c1.number_input, "Max frequency shown (THz)", min_value=0.1, step=0.5, key='t2_fmax_plot')
        W(c2.checkbox, "Log scale (amplitude)", key='t2_log')
        W(c3.multiselect, "Also show", ['|E1(ω)|', '|E2(ω)|', '|ΔE(ω)|'], key='t2_spec_extra')
        freq = A['freq']
        fsel = (freq > 0) & (freq <= ss.t2_fmax_plot)
        fx = freq[fsel]
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=["Spectral amplitude", "Spectral phase (unwrapped in analysis range)"])
        ae = A['amp_err'] if A['has_fd_err'] else None
        spec_items = [('ERef', 'E_ref', 'solid'), ('EPump', 'E_pump', 'dash')]
        spec_items += [(k, lbl, 'solid') for k, lbl in [('E1', '|E1(ω)|'), ('E2', '|E2(ω)|')] if lbl in ss.t2_spec_extra]
        for k, lbl, dash in spec_items:
            add_trace_err(fig, fx, np.abs(A['spec'][k][fsel, j]), ae[k][fsel, j] if ae else None, lbl, COLORS[k], 1, 1, show_err, dash=dash)
        if '|ΔE(ω)|' in ss.t2_spec_extra:
            add_trace_err(fig, fx, np.abs(A['spec']['EPump'][fsel, j] - A['spec']['ERef'][fsel, j]), None, '|ΔE(ω)|', COLORS['dE'], 1, 1, False)
        band = (freq >= ss.an_fmin) & (freq <= ss.an_fmax)
        pe = A['phase_err'] if A['has_fd_err'] else None
        for k, lbl, dash in [('ERef', 'φ_ref', 'solid'), ('EPump', 'φ_pump', 'dash')]:
            if band.sum() > 1:
                ph = np.unwrap(-np.angle(A['spec'][k][band, j]))
                add_trace_err(fig, freq[band], ph, pe[k][band, j] if pe else None, lbl, COLORS[k], 1, 2, show_err, dash=dash)
        for cc in [1, 2]:
            fig.add_vrect(x0=ss.an_fmin, x1=ss.an_fmax, fillcolor='gray', opacity=0.07, line_width=0, row=1, col=cc)
        fig.update_yaxes(type='log' if ss.t2_log else 'linear', title_text='|E(ω)| (a.u.)', row=1, col=1)
        fig.update_yaxes(title_text='Phase (rad)', row=1, col=2)
        fig.update_xaxes(title_text='Frequency (THz)')
        if lock:
            amp_arrs = sum([with_err(np.abs(A['spec'][k][fsel, jl]), ae[k][fsel, jl] if ae else None, show_err)
                            for k, _, _ in spec_items], [])
            if '|ΔE(ω)|' in ss.t2_spec_extra:
                amp_arrs.append(np.abs(A['spec']['EPump'][fsel, jl] - A['spec']['ERef'][fsel, jl]))
            lock_y(fig, amp_arrs, log=ss.t2_log, row=1, col=1)
            if band.sum() > 1:
                lock_y(fig, sum([with_err(np.unwrap(-np.angle(A['spec'][k][band, jl])), pe[k][band, jl] if pe else None, show_err)
                                 for k in ['ERef', 'EPump']], []), row=1, col=2)
        st.plotly_chart(base_layout(fig, height=420, uirev='t2_fft'), width="stretch")
        st.caption("Shaded: analysis frequency range (sidebar). "
                   + ("Spectra are the Fourier-domain averages from the import." if A['has_fd_err'] else "Spectra are FFTs of the averaged traces (no error bars)."))

        # --- Transmission / reflection and conductivity ---
        if 'T_amp' in A:
            st.subheader(f"Differential {'reflection' if X == 'R' else 'transmission'} and photoconductivity at τ = {tau_lbl}")
            W(st.radio, "Display", ['Amplitude & phase', f'Re & Im of Δ{X}/{X} = {X} − 1'], key='t2_T_mode', horizontal=True)
            f = A['f']
            col_a, col_b = st.columns(2)
            with col_a:
                if ss.t2_T_mode == 'Amplitude & phase':
                    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
                    add_trace_err(fig, f, A['T_amp'][:, j], A['T_amp_err'][:, j], f'|{X}|', COLORS['real'], 1, 1, show_err)
                    add_trace_err(fig, f, A['T_phase'][:, j], A['T_phase_err'][:, j], f'φ_{X}', COLORS['imag'], 2, 1, show_err)
                    fig.add_hline(y=1, line=dict(color='gray', dash='dot', width=1), row=1, col=1)
                    fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1), row=2, col=1)
                    fig.update_yaxes(title_text=f'|{X}| = |E_pump/E_ref|', row=1, col=1)
                    fig.update_yaxes(title_text=f'φ_{X} (rad)', row=2, col=1)
                    fig.update_xaxes(title_text='Frequency (THz)', row=2, col=1)
                    if lock:
                        lock_y(fig, with_err(A['T_amp'][:, jl], A['T_amp_err'][:, jl], show_err) + [np.ones(1)], row=1, col=1)
                        lock_y(fig, with_err(A['T_phase'][:, jl], A['T_phase_err'][:, jl], show_err) + [np.zeros(1)], row=2, col=1)
                else:
                    fig = go.Figure()
                    add_trace_err(fig, f, np.real(A['dT'][:, j]), A['dT_re_err'][:, j], f'Re(Δ{X}/{X})', COLORS['real'], show_err=show_err)
                    add_trace_err(fig, f, np.imag(A['dT'][:, j]), A['dT_im_err'][:, j], f'Im(Δ{X}/{X})', COLORS['imag'], show_err=show_err)
                    fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1))
                    fig.update_yaxes(title_text=f'Δ{X}/{X}')
                    fig.update_xaxes(title_text='Frequency (THz)')
                    if lock:
                        lock_y(fig, with_err(np.real(A['dT'][:, jl]), A['dT_re_err'][:, jl], show_err)
                               + with_err(np.imag(A['dT'][:, jl]), A['dT_im_err'][:, jl], show_err) + [np.zeros(1)])
                st.plotly_chart(base_layout(fig, height=450, title=f'{X}(ω) = E_pump(ω) / E_ref(ω)', uirev='t2_T'), width="stretch")
            with col_b:
                fig = go.Figure()
                se = A['sig_err']
                add_trace_err(fig, f, np.real(A['sig'][:, j]), np.real(se[:, j]) if se is not None else None, 'Re Δσ', COLORS['real'], show_err=show_err)
                add_trace_err(fig, f, np.imag(A['sig'][:, j]), np.imag(se[:, j]) if se is not None else None, 'Im Δσ', COLORS['imag'], show_err=show_err)
                fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1))
                fig.update_yaxes(title_text=f"Δσ ({A['sig_unit']})")
                fig.update_xaxes(title_text='Frequency (THz)')
                if lock:
                    lock_y(fig, with_err(np.real(A['sig'][:, jl]), np.real(se[:, jl]) if se is not None else None, show_err)
                           + with_err(np.imag(A['sig'][:, jl]), np.imag(se[:, jl]) if se is not None else None, show_err) + [np.zeros(1)])
                st.plotly_chart(base_layout(fig, height=450, title=f"Tinkham photoconductivity ({ss.an_geometry.lower()}, d = {A['d'] * 1e9:.4g} nm)",
                                            uirev='t2_sig'), width="stretch")
                if se is None and show_err:
                    st.caption("Δσ error bars need the Fourier-domain average source (sidebar), which has the spectral errors.")

        # --- Pump-probe scan at the THz peak ---
        st.subheader("Pump-probe scan at the THz peak")
        ip = int(np.argmin(np.abs(t - A['t_peak'])))
        ratio = A['dE'][ip] / A['td']['ERef'][ip]
        ratio_err = np.abs(A['dE_err'][ip] / A['td']['ERef'][ip])
        delays = data['delays']
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=delays, y=100 * ratio, error_y=dict(type='data', array=100 * ratio_err, visible=show_err),
                                 mode='lines+markers', marker=dict(size=6, color=COLORS['dE']), line=dict(color=COLORS['dE']), name='ΔE/E_ref'))
        fig.add_trace(go.Scatter(x=[delays[j]], y=[100 * ratio[j]], mode='markers', marker=dict(size=13, color='rgba(0,0,0,0)',
                                 line=dict(color='black', width=2)), name='selected τ'))
        fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1))
        log_scan = W(st.checkbox, "Log delay axis (τ > 0)", key='t2_log_scan')
        fig.update_xaxes(title_text='Pump-probe delay τ (ps)', type='log' if log_scan else 'linear')
        fig.update_yaxes(title_text=f'ΔE/E_ref at t = {A["t_peak"]:.2f} ps (%)')
        st.plotly_chart(base_layout(fig, height=380, uirev='t2_scan'), width="stretch")


# ==========================================
# TAB 3: 2D MAPS
# ==========================================
with tab3:
    st.header("3. 2D Maps")
    if ss.trts is None:
        no_data_info()
    else:
        data = ss.trts
        A = get_analysis()
        for e in A['errors']:
            st.error(e)
        cat = quantity_catalog(A)
        delays = data['delays']
        qnames = list(cat.keys())

        c1, c2, c3, c4 = st.columns([1.3, 1.3, 2.5, 0.9])
        W(c1.radio, "Layout", ['1 map', '2 maps side by side'], key='t3_layout', horizontal=True)
        W(c2.selectbox, "Delay axis", DELAY_AXES, key='t3_delay_axis')
        dmin, dmax = float(delays.min()), float(delays.max())
        if ss.get('t3_drange') is None or not isinstance(ss.t3_drange, (list, tuple)):
            put('t3_drange', (dmin, dmax))
        W(c3.slider, "Delay range (ps)", min_value=dmin, max_value=dmax, key='t3_drange')
        W(c4.checkbox, "Smooth", key='t3_smooth', help="Interpolated rendering (zsmooth='best').")

        tmin_d, tmax_d = float(A['t'].min()), float(A['t'].max())
        if ss.get('t3_xrange_t') is None:
            put('t3_xrange_t', (tmin_d, tmax_d))
        if 'f' in A and len(A['f']):
            fmin_d, fmax_d = float(A['f'].min()), float(A['f'].max())
            if fmax_d <= fmin_d:
                fmax_d = fmin_d + 1e-3
            xf = ss.get('t3_xrange_f')
            if xf is None or xf[0] < fmin_d or xf[1] > fmax_d or xf[0] >= xf[1]:
                put('t3_xrange_f', (fmin_d, fmax_d))
        c1, c2 = st.columns(2)
        W(c1.slider, "THz time range (ps)", min_value=tmin_d, max_value=tmax_d, key='t3_xrange_t')
        if 'f' in A and len(A['f']):
            W(c2.slider, "Frequency range (THz)", min_value=fmin_d, max_value=fmax_d, key='t3_xrange_f')

        n_maps = 1 if ss.t3_layout == '1 map' else 2
        defaults_q = ['ΔE(t) = E_pump − E_ref', next((q for q in qnames if q.startswith('Re(Δ')), qnames[0])]
        panels = st.columns(n_maps)
        for p in range(n_maps):
            with panels[p]:
                kq = f't3_q{p}'
                if ss.get(kq) not in qnames:
                    put(kq, defaults_q[p])
                cc1, cc2 = st.columns([2, 1])
                W(cc1.selectbox, "Quantity", qnames, key=kq)
                q = cat[ss[kq]]
                kc = f't3_cmap{p}'
                if ss.get(kc) not in CMAPS or ss.get(f'{kc}_q') != ss[kq]:
                    put(kc, 'bwr' if q['div'] or 'center' in q else 'magma')
                    ss[f'{kc}_q'] = ss[kq]
                W(cc2.selectbox, "Colormap", CMAPS, key=kc)

                xr = ss.t3_xrange_t if q['dom'] == 't' else ss.t3_xrange_f
                xsel = (q['x'] >= xr[0]) & (q['x'] <= xr[1])
                dsel = (delays >= ss.t3_drange[0]) & (delays <= ss.t3_drange[1])
                vmin_a, vmax_a = color_limits(q['z'][np.ix_(xsel, dsel)], q['div'], q.get('center'))
                cc1, cc2, cc3 = st.columns(3)
                auto = W(cc1.checkbox, "Auto color range", value=True, key=f't3_auto{p}')
                vkey = f't3_v{p}_{ss[kq]}'
                if vkey not in ss:
                    ss[vkey] = (vmin_a, vmax_a)
                vmin = W(cc2.number_input, "vmin", value=float(ss[vkey][0]), key=f't3_vmin{p}_{ss[kq]}', disabled=auto, format="%.4g")
                vmax = W(cc3.number_input, "vmax", value=float(ss[vkey][1]), key=f't3_vmax{p}_{ss[kq]}', disabled=auto, format="%.4g")
                if auto:
                    vmin, vmax = vmin_a, vmax_a
                fig = plot_map(q, delays, ss[kq], ss[kc], vmin, vmax, ss.t3_delay_axis, xr, ss.t3_drange, ss.t3_smooth,
                               height=600 if n_maps == 2 else 650, uirev=f't3_map{p}')
                st.plotly_chart(fig, width="stretch")

                csv = pd.DataFrame(q['z'], columns=data['columns'])
                csv.insert(0, 'time' if q['dom'] == 't' else 'freq', q['x'])
                st.download_button("📥 Download map (CSV)", data=csv.to_csv(index=False), width="stretch", key=f't3_dl{p}',
                                   file_name=f"map_{ss[kq].split(' ')[0].replace('/', '-').replace('|', '')}.csv", mime="text/csv")


# ==========================================
# TAB 4: CROSS SECTIONS
# ==========================================
with tab4:
    st.header("4. Cross Sections")
    if ss.trts is None:
        no_data_info()
    else:
        data = ss.trts
        A = get_analysis()
        for e in A['errors']:
            st.error(e)
        cat = quantity_catalog(A)
        delays = data['delays']
        cols = data['columns']
        qnames = list(cat.keys())
        if ss.get('t4_q') not in qnames:
            put('t4_q', 'ΔE(t) = E_pump − E_ref')
        c1, c2, c3 = st.columns([2, 1, 1])
        W(c1.selectbox, "Quantity", qnames, key='t4_q')
        W(c2.selectbox, "Delay axis", ['Linear', 'Log (τ > 0)'], key='t4_delay_axis')
        W(c3.checkbox, "Show error bands", key='t4_err')
        q = cat[ss.t4_q]
        show_err = ss.t4_err

        sub_fixed, sub_dyn = st.tabs(["Cuts at fixed pump-probe delay", "Pump-probe dynamics"])

        # --- Cuts at fixed delays ---
        with sub_fixed:
            valid = [c for c in ss.get('t4_delays', []) if c in cols] or [cols[0]]
            if valid != ss.get('t4_delays'):
                put('t4_delays', valid)
            W(st.multiselect, "Pump-probe delays", cols, key='t4_delays', format_func=fmt_delay)
            sel = sorted(ss.t4_delays, key=float)
            colors = sequence_colors(len(sel), 'viridis')
            col_plot, col_map = st.columns([3, 2])
            with col_plot:
                fig = go.Figure()
                out_df = pd.DataFrame({'time' if q['dom'] == 't' else 'freq': q['x']})
                for c, colr in zip(sel, colors):
                    jj = cols.index(c)
                    err = q['err'][:, jj] if q['err'] is not None else None
                    add_trace_err(fig, q['x'], q['z'][:, jj], err, fmt_delay(c), colr, show_err=show_err)
                    out_df[c] = q['z'][:, jj]
                    if err is not None:
                        out_df[f'{c}_err'] = err
                if q['div']:
                    fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1))
                fig.update_xaxes(title_text=q['xlabel'])
                fig.update_yaxes(title_text=q['label'])
                st.plotly_chart(base_layout(fig, height=520, title=ss.t4_q, uirev='t4_fixed'), width="stretch")
                st.download_button("📥 Download cuts (CSV)", data=out_df.to_csv(index=False), file_name="cuts_fixed_delay.csv",
                                   mime="text/csv", key='t4_dl_fixed')
            with col_map:
                vmin, vmax = color_limits(q['z'], q['div'], q.get('center'))
                fig = plot_map(q, delays, "Cut positions", 'bwr' if q['div'] else 'magma', vmin, vmax, 'Uniform spacing',
                               (q['x'].min(), q['x'].max()), (delays.min(), delays.max()), False, height=520,
                               hlines=[float(c) for c in sel], uirev='t4_map1')
                st.plotly_chart(fig, width="stretch")

        # --- Dynamics vs pump-probe delay ---
        with sub_dyn:
            c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
            if q['dom'] == 't':
                W(c1.text_input, "THz times t (ps), comma separated", key='t4_t_pos', disabled=ss.t4_t_peak)
                W(c2.checkbox, f"At E_ref peak (t = {A['t_peak']:.2f} ps)", key='t4_t_peak')
                W(c3.number_input, "Average width Δt (ps)", min_value=0.0, step=0.01, key='t4_t_width', format="%.3f",
                                help="Averages over t ± Δt/2. 0 takes the nearest point.")
                positions = [A['t_peak']] if ss.t4_t_peak else parse_positions(ss.t4_t_pos)
                width = ss.t4_t_width
            else:
                W(c1.text_input, "Frequencies (THz), comma separated", key='t4_f_pos')
                W(c3.number_input, "Average width Δf (THz)", min_value=0.0, step=0.05, key='t4_f_width', format="%.3f",
                                help="Averages over f ± Δf/2. 0 takes the nearest point. Use a large width for a band average.")
                positions = parse_positions(ss.t4_f_pos)
                width = ss.t4_f_width
            W(c4.checkbox, "Multiply by −1", key='t4_flip')
            W(c4.checkbox, "Normalize to max", key='t4_norm')

            if not positions:
                st.warning("Enter at least one position.")
            else:
                traces = band_average(q, positions, width)
                with st.expander("📉 Exponential fit", expanded=ss.t4_fit != 'None'):
                    f1, f2, f3, f4 = st.columns(4)
                    W(f1.selectbox, "Model", ['None', 'Mono-exponential', 'Bi-exponential'], key='t4_fit',
                                 help="y(τ) = Σ A_i exp(−(τ − τ_s)/τ_i) + C, fitted for τ_s ≤ τ ≤ τ_end.")
                    W(f2.checkbox, "Start at signal extremum", key='t4_fit_auto_start')
                    W(f3.number_input, "τ_s (ps)", step=0.1, key='t4_fit_start', disabled=ss.t4_fit_auto_start)
                    W(f4.number_input, "τ_end (ps)", step=10.0, key='t4_fit_end')

                colors = sequence_colors(len(traces), 'plasma')
                fig = go.Figure()
                dyn_df = pd.DataFrame({'delay': delays})
                fit_rows = []
                plot_mask = delays > 0 if ss.t4_delay_axis.startswith('Log') else np.ones(len(delays), dtype=bool)
                for tr, colr in zip(traces, colors):
                    y = tr['y'] * (-1 if ss.t4_flip else 1)
                    err = tr['err']
                    if ss.t4_norm and np.nanmax(np.abs(y)) > 0:
                        nrm = np.nanmax(np.abs(y))
                        y = y / nrm
                        err = err / nrm if err is not None else None
                    unit = 'ps' if q['dom'] == 't' else 'THz'
                    name = f"{tr['pos']:g} {unit}" + (f" (±{width / 2:g})" if width > 0 else "")
                    fig.add_trace(go.Scatter(x=delays[plot_mask], y=y[plot_mask], mode='lines+markers', name=name,
                                             marker=dict(size=6, color=colr), line=dict(color=colr, width=1.5),
                                             error_y=dict(type='data', array=err[plot_mask] if err is not None else None,
                                                          visible=bool(show_err and err is not None), thickness=1)))
                    dyn_df[name] = y
                    if err is not None:
                        dyn_df[f'{name} err'] = err
                    if ss.t4_fit != 'None':
                        start = float(delays[np.nanargmax(np.abs(y))]) if ss.t4_fit_auto_start else ss.t4_fit_start
                        try:
                            pars, perr, pnames, xc, yc, r2 = exp_fit(delays, y, 1 if ss.t4_fit == 'Mono-exponential' else 2, start, ss.t4_fit_end)
                            keepc = xc > 0 if ss.t4_delay_axis.startswith('Log') else np.ones(len(xc), dtype=bool)
                            fig.add_trace(go.Scatter(x=xc[keepc], y=yc[keepc], mode='lines', line=dict(color=colr, dash='dash', width=2),
                                                     name=f'fit {name}'))
                            row = {'Position': name, 'τ_s (ps)': start}
                            for pn, pv, pe in zip(pnames, pars, perr):
                                row[pn] = pv
                                row[f'± {pn}'] = pe
                            row['R²'] = r2
                            fit_rows.append(row)
                        except Exception as e:
                            st.warning(f"Fit failed for {name}: {e}")
                fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1))
                fig.update_xaxes(title_text='Pump-probe delay τ (ps)', type='log' if ss.t4_delay_axis.startswith('Log') else 'linear')
                fig.update_yaxes(title_text=('−' if ss.t4_flip else '') + q['label'] + (' (normalized)' if ss.t4_norm else ''))

                col_plot, col_map = st.columns([3, 2])
                with col_plot:
                    st.plotly_chart(base_layout(fig, height=520, title=f"{ss.t4_q} vs pump-probe delay", uirev='t4_dyn'), width="stretch")
                    st.download_button("📥 Download dynamics (CSV)", data=dyn_df.to_csv(index=False), file_name="dynamics.csv",
                                       mime="text/csv", key='t4_dl_dyn')
                with col_map:
                    vmin, vmax = color_limits(q['z'], q['div'], q.get('center'))
                    fig = plot_map(q, delays, "Cut positions", 'bwr' if q['div'] else 'magma', vmin, vmax, 'Uniform spacing',
                                   (q['x'].min(), q['x'].max()), (delays.min(), delays.max()), False, height=520,
                                   vlines=positions, vbands=[width] * len(positions), uirev='t4_map2')
                    st.plotly_chart(fig, width="stretch")
                if fit_rows:
                    st.markdown("**Fit results**")
                    st.dataframe(pd.DataFrame(fit_rows), width="stretch", hide_index=True)
