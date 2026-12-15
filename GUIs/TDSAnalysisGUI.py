import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import subprocess
import sys
import json
import io
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- DYNAMIC PATH RESOLUTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# --- IMPORT USER PACKAGE ---
try:
    from mcgillthz.twodim_analysis import THzExp
    from mcgillthz.thz2d_import import THzExpNew, is_thz2d_file, PERCENT
    from mcgillthz.import_utils import back_sub
    from mcgillthz.fft_utils import get_asym_window
    from mcgillthz.trts_analysis import (get_trts_average_list, find_trts_scan_files, parse_trts_header,
                                         lockin_scale_factors, average_trts_scans, _combine_channels)
    from mcgillthz.tds_analysis import (get_R_tds, get_T_tds, fft_with_errors, remove_2pi_offset, reference_factor,
                                        kk_fit_time_shift, kk_scan_time_shift, kk_lnr_from_phase, kk_phase_from_amp,
                                        _shift_basis, MODEL_TERMS, model_param_names, eps_model, R_model, amp_factor, n_from_R,
                                        fit_reflection_amplitude, fit_reflection_complex,
                                        fit_time_shift_spectrum, T_MODELS, invert_transmission_with_errors,
                                        log_T_model, n_thick_analytic)
    from mcgillthz.misc import n_from_eps, sig_from_eps, abs_coef_from_n, c as C_LIGHT
except ImportError as e:
    st.error(f"Import Error: {e}\nEnsure your folder structure matches: parent/mcgillthz/ and parent/GUIs/")
    st.stop()

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="THz-TDS Analysis", layout="wide")
st.title("THz Time-Domain Spectroscopy (TDS) Analysis")

st.markdown("""
    <style>
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div { margin-top: -0.4rem; }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap: 0.4rem !important; }
    </style>
    """, unsafe_allow_html=True)

# --- CONSTANTS ---
CONFIG_NAME = "tds_config.json"
FMT_CSV = "2D-THz camera (CSV, npz)"
NEW_PROGRAM = "new acquisition program"
OLD_PROGRAM = "old LabVIEW program"
FMT_D2 = "d2* (TRTS raw data)"
FMT_TXT = "Two-column text (t, E)"
TXT_EXTS = ('.dat', '.txt', '.tsv', '.csv')
SRC_SCANS = "Average the individual scans"
SRC_AVG = "Average file only"
MAX_FILE_SEARCH = 100
LOCKIN_FULL_SCALE = 10.0
D2_SIGNALS = {'E1': 1, 'E2': 2, 'ERef': 3, 'EPump': 4}
REF_SIGNS = {'-': "E_ref = E1 − E2,  E_pump = E1 + E2", '+': "E_ref = E1 + E2,  E_pump = E1 − E2", '0': "E_ref = E1,  E_pump = E2"}
WINDOWS = ['tukey', 'hann', 'hann-sin', 'hann-log', 'blackman', 'hamming', 'nuttall', 'blackmanharris', 'boxcar']
MIRROR = "Metal mirror (r = −1)"
SUBSTRATE = "Other substrate (enter its index)"
M_KK = "Kramers-Kronig (Jatkar et al.)"
M_FIT = "Model fit + time delay"
# Treatment of the time delay Δt in the joint fit of the complex R (step 2 of the model fit)
DT_FIXED = "Keep Δt fixed"
DT_STEP1 = "Fit Δt from the step 1 fit only"
DT_FREE = "Fit Δt"
DT_MODES = [DT_FIXED, DT_STEP1, DT_FREE]
M_MANUAL = "Manual time shift"
KK_ANALYTIC = "Analytical fit of Δ_m(f)"
KK_SCAN = "Amplitude-mismatch minimization (Δt scan)"
X_UNITS = {'THz': 1.0, 'meV': 4.135667, 'cm⁻¹': 33.35641}
SIG_UNITS = {'S/cm': 1e-2, 'S/m': 1.0, 'Ω⁻¹cm⁻¹': 1e-2}
COLORS = {'ref': '#000000', 'samp': '#d62728', 'win': '#7f7f7f', 'data': '#1f77b4', 'corr': '#d62728', 'model': '#2ca02c',
          'kk': '#9467bd', 'init': '#ff7f0e', 'real': '#d62728', 'imag': '#1f77b4'}
PAR_LABELS = {'eps_inf': 'ε∞', 'A': 'A (amplitude factor)', 'fp': 'f_p (THz)', 'gamma': 'γ (THz)', 'c': 'c (Drude-Smith)', 'f0': 'f_0 (THz)'}

# --- PARAMETER STATES ---
IMPORT_DEFAULTS = {
    'imp_format': FMT_CSV, 'imp_geometry': 'Reflection', 'imp_csv_channel': 'AB', 'imp_calib': '',
    'imp_d2_source': SRC_SCANS, 'imp_d2_signal': 'E1', 'imp_ref_sign': '-', 'imp_max_t_bg': 0.3,
}
FFT_DEFAULTS = {
    'fft_window': 'tukey', 'fft_tukey': 0.5, 'fft_tmin': 0.0, 'fft_tmax': 10.0, 'fft_pad': 12,
    'fft_ph_fmin': 0.3, 'fft_ph_fmax': 1.5, 'fft_rm2pi': True,
}
REFL_DEFAULTS = {
    'r_ref_type': MIRROR, 'r_nref_re': 3.418, 'r_nref_im': 0.0, 'r_theta': 0.0, 'r_pol': 's',
    'r_fmin': 0.3, 'r_fmax': 2.5, 'r_method': M_KK,
    'kk_flow': 0.3, 'kk_fend': 2.5, 'kk_fit_fmin': 0.4, 'kk_fit_fmax': 2.2, 'kk_fref': 1.0, 'kk_weight': False,
    'kk_use': KK_ANALYTIC, 'kk_scan_range': 0.3, 'kk_scan_n': 121, 'kk_low_extrap': 'constant',
    'fit_amp': False, 'fit_drude': True, 'fit_ds': False, 'fit_n_lor': 0, 'fit_fmin': 0.3, 'fit_fmax': 2.5, 'fit_weight': False,
    'fit_dt_range': 1.0, 'fit_dt_mode': DT_FREE, 'fit_dt_fixed': 0.0, 'fit_init_from': 'Step 2', 'man_dt': 0.0,
}
TRANS_DEFAULTS = {'t_fmin': 0.3, 't_fmax': 2.5, 't_d_um': 500.0, 't_n2pi': 0, 't_model': 'thick', 't_sub': False,
                  't_n1_re': 3.418, 't_n1_k': 0.0, 't_d1_um': 500.0, 't_M1': 1, 't_M2': 1, 't_epsinf_film': 1.0,
                  't_compare': []}
RES_DEFAULTS = {'res_xunit': 'THz', 'res_sig_unit': 'S/cm', 'res_epsinf': 1.0, 'res_err': True, 'res_model': True,
                'res_amax': True, 'res_noise_fmin': 5.0}
PLOT_DEFAULTS = {'p_fmax': 5.0, 'p_log': True, 'p_err': True, 'p_ph_base': False}
DEFAULTS = {**IMPORT_DEFAULTS, **FFT_DEFAULTS, **REFL_DEFAULTS, **TRANS_DEFAULTS, **RES_DEFAULTS, **PLOT_DEFAULTS}
CONFIG_KEYS = list(DEFAULTS.keys()) + ['fit_table']

_WRITTEN = set()


def put(k, v):
    st.session_state[k] = v
    _WRITTEN.add(k)


def W(widget_fn, label, *args, key, **kwargs):
    """Creates a keyed widget, passing the value stored in Session State as its initial value."""
    name = widget_fn.__name__
    if key in st.session_state and key not in _WRITTEN:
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


if '_pending' in st.session_state:
    for k, v in st.session_state.pop('_pending').items():
        put(k, v)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        put(k, v)
for k, v in [('tds', None), ('data_version', 0), ('imp_folder', ""), ('loaded_folder', ""), ('import_msgs', []),
             ('fit_steps', {}), ('fit_table', None)]:
    if k not in st.session_state:
        st.session_state[k] = v

ss = st.session_state


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def select_folder(title="Select the folder with the THz-TDS data"):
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


def hex_to_rgba(h, alpha):
    h = h.lstrip('#')
    return f'rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})'


def window_arg(name, alpha):
    return (name, float(alpha)) if name == 'tukey' else name


def true_resolution():
    """Physical frequency resolution 1/(N dt) of the selected (unpadded) FFT time window, in THz."""
    t = ss.tds['t']
    n_win = int(np.sum((t > float(ss.fft_tmin)) & (t < float(ss.fft_tmax))))
    return 1.0 / (n_win * np.mean(np.diff(t))) if n_win > 1 else np.nan


def independent_points(x):
    """
    Marker sizes that show only the independent frequency points: with zero padding the FFT grid is finer than the true
    resolution, so only every k-th point (k = resolution / grid step) is an independent measurement.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 6
    step = np.median(np.diff(x))
    df = true_resolution()
    k = max(int(round(df / step)), 1) if np.isfinite(df) and step > 0 else 1
    idx = np.round(x / step).astype(int)
    return np.where(idx % k == 0, 6, 0)


def add_trace_err(fig, x, y, err, name, color, row=None, col=None, show_err=True, dash='solid', width=1.8,
                  secondary_y=None, showlegend=True, mode='lines', legendgroup=None, marker_size=5):
    """Adds a line, plus a shaded ±err band if err is given. marker_size can be an array (0 hides a marker)."""
    kw = {}
    if row is not None:
        kw.update(row=row, col=col)
    if secondary_y is not None:
        kw['secondary_y'] = secondary_y
    x, y = np.asarray(x), np.asarray(y)
    if show_err and err is not None and np.any(np.asarray(err) > 0):
        err = np.asarray(err)
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([y + err, (y - err)[::-1]]),
                                 fill='toself', fillcolor=hex_to_rgba(color, 0.2), line=dict(width=0),
                                 hoverinfo='skip', showlegend=False, legendgroup=legendgroup or name), **kw)
    line = dict(color=color, dash=dash, width=width)
    fig.add_trace(go.Scatter(x=x, y=y, mode=mode, name=name, line=line, marker=dict(color=color, size=marker_size),
                             showlegend=showlegend, legendgroup=legendgroup or name), **kw)


def base_layout(fig, height=420, title=None, uirev=None, has_legend=True):
    top = (95 if title else 70) if has_legend else (45 if title else 20)
    plot_h = max(height - top - 50, 100)
    fig.update_layout(template="plotly_white", height=height, margin=dict(t=top, b=10, l=10, r=10), uirevision=uirev,
                      title=dict(text=title or '', x=0, xanchor='left', y=1 - 8 / height, yanchor='top', font=dict(size=15)),
                      legend=dict(orientation='h', yanchor='bottom', y=1 + 26 / plot_h, xanchor='right', x=1))
    return fig


def save_to_folder(container, label, default_name, text, key):
    """'Save to data folder' popover: the user edits the file name, then confirms."""
    with container.popover(label, width="stretch"):
        # the key includes the default name, so the box resets when the default changes (e.g. another sample)
        name = st.text_input("File name", value=default_name, key=f"{key}_name_{default_name}").strip()
        if name and not name.lower().endswith('.csv'):
            name += '.csv'
        bad = (not name) or os.path.basename(name) != name
        path = os.path.join(ss.loaded_folder, name) if not bad else ''
        if bad:
            st.caption("Enter a file name (without folders).")
        elif os.path.exists(path):
            st.caption(f"⚠️ `{name}` already exists in the data folder and will be overwritten.")
        if st.button("💾 Save", type="primary", width="stretch", disabled=bad, key=f"{key}_go"):
            try:
                with open(path, 'w') as fh:
                    fh.write(text)
                st.success(f"Saved `{path}`.")
            except Exception as e:
                st.error(f"Save failed: {e}")


def no_data_info():
    st.info("👈 Select a folder and load the reference and sample files in the sidebar first.")


def memo(name, key_obj, fn):
    """Caches fn() in Session State while (data version, key_obj) does not change."""
    key = (ss.data_version, json.dumps(key_obj, sort_keys=True, default=str))
    cache = ss.get(f'_memo_{name}')
    if cache is None or cache[0] != key:
        try:
            cache = (key, fn(), None)
        except Exception as e:
            cache = (key, None, str(e))
        ss[f'_memo_{name}'] = cache
    return cache[1], cache[2]


def fmt_pm(v, e, digits=4):
    if e is None or not np.isfinite(e):
        return f"{v:.{digits}g}"
    return f"{v:.{digits}g} ± {e:.2g}"


# ==========================================
# FILE DISCOVERY AND IMPORT
# ==========================================
def list_csv_sets(folder):
    """Data sets of the 2D-THz camera in the folder, and the csv files that can be calibration files.

    Data sets: base names with _A, _B and _AB csv files (old LabVIEW program, or 2D scans of the new acquisition
    program), and the .npz blocks saved by the new program (Save current / autosave), listed with their extension.
    Calibration candidates: the other csv files, except the new program's own files (its _bg / _leak files and
    anything with its header), since only the old program's data need a calibration file."""
    try:
        files = os.listdir(folder)
    except OSError:
        return [], []
    bases = sorted({f[:-6] for f in files if f.endswith('_A.csv')
                    if f"{f[:-6]}_B.csv" in files and f"{f[:-6]}_AB.csv" in files})
    npz = sorted(f for f in files if f.lower().endswith('.npz') and not f.lower().endswith('_scan.npz'))
    channel_files = {f"{b}_{ch}.csv" for b in bases for ch in ('A', 'B', 'AB')}
    others = sorted(f for f in files if f.lower().endswith('.csv') and f not in channel_files
                    and not f.endswith(('_bg.csv', '_leak.csv')) and not is_thz2d_file(os.path.join(folder, f)))
    return bases + npz, others


def camera_data_program(folder, name):
    """Which program wrote a data set of list_csv_sets: NEW_PROGRAM for a .npz block or for csv files whose header has
    the new program's 'Time zero pixel' field, OLD_PROGRAM otherwise."""
    if name.lower().endswith('.npz') or is_thz2d_file(os.path.join(folder, f"{name}_AB.csv")):
        return NEW_PROGRAM
    return OLD_PROGRAM


def read_two_column(path):
    """Time and field from the first two numeric columns of a text file (tab, space, comma or semicolon separated).
    Lines whose first two entries are not numbers (headers, comments) are skipped."""
    rows = []
    with open(path, encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            parts = [p for p in re.split(r'[\s,;]+', line.strip()) if p]
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if len(rows) < 8:
        raise ValueError(f"{os.path.basename(path)}: fewer than 8 lines with two numeric columns.")
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1]


def is_two_column_file(path, n_lines=40):
    """True if the start of the file has at least 5 lines whose first two entries are numbers. Files starting with '#'
    (the 2D-THz camera csv files, and the files saved by this GUI) are not data of this kind."""
    n_num = 0
    try:
        with open(path, encoding='utf-8', errors='ignore') as fh:
            for i, line in enumerate(fh):
                if i == 0 and line.lstrip().startswith('#'):
                    return False
                if i >= n_lines:
                    break
                parts = [p for p in re.split(r'[\s,;]+', line.strip()) if p]
                try:
                    float(parts[0]), float(parts[1])
                    n_num += 1
                except (ValueError, IndexError):
                    pass
    except OSError:
        return False
    return n_num >= 5


def list_txt_files(folder):
    """Two-column text files (time in ps, field) in the folder."""
    try:
        files = sorted(os.listdir(folder))
    except OSError:
        return []
    return [f for f in files if os.path.splitext(f)[1].lower() in TXT_EXTS and is_two_column_file(os.path.join(folder, f))]


def guess_ref_samp(names):
    """Reference: the first name containing 'ref'. Sample: the same name without 'ref' if it exists, else the first other one."""
    i_ref = next((i for i, n in enumerate(names) if 'ref' in n.lower()), 0)
    stem = re.sub(r'[-_ ]?ref(erence)?', '', names[i_ref], flags=re.IGNORECASE)
    i_samp = next((i for i, n in enumerate(names) if i != i_ref and n.lower() == stem.lower()),
                  next((i for i in range(len(names)) if i != i_ref), i_ref))
    return names[i_ref], names[i_samp]


def load_txt_signal(folder, name, max_t_bg):
    """A two-column text file: time (ps) and field (any unit). Time in seconds is converted to ps."""
    t, E = read_two_column(os.path.join(folder, name))
    warn = []
    order = np.argsort(t)
    t, E = t[order], E[order]
    if np.ptp(t) < 1e-6:
        t = t * 1e12
        warn.append(f"`{name}`: the time column looks like seconds; converted to ps.")
    if max_t_bg > t.min():
        E = back_sub(np.array([t, E]), max_t_bg)[1]
    info = {'File': name, 'Format': 'two-column text: time (ps), field', 'Points': len(t),
            'Time range (ps)': f"{t[0]:g} – {t[-1]:g}", 'Time step (fs)': f"{np.median(np.diff(t)) * 1e3:.4g}"}
    return {'t': t, 'scans': E[None, :], 'info': info, 'warnings': warn, 'label': name}


def list_d2_files(folder):
    """Average files ('PREFIX HHMM Average.d2*') in the folder, for every d2* extension found."""
    try:
        exts = sorted({os.path.splitext(f)[1] for f in os.listdir(folder) if re.match(r'^\.d2\d*$', os.path.splitext(f)[1])})
    except OSError:
        return []
    entries = []
    for ext in exts:
        entries += get_trts_average_list(folder, posfix=ext, marker='Average')
    return entries


def load_npz_signal(folder, name, channel, max_t_bg):
    """A block saved by the new acquisition program (.npz): time axis, signal and its standard error per channel, already
    intensity-calibrated by the program. Values are converted from fractions to %."""
    path = os.path.join(folder, name)
    with np.load(path, allow_pickle=False) as z:
        if f"S_{channel}" not in z:
            raise KeyError(f"{name} has no channel {channel} (it has: {', '.join(k[2:] for k in z.files if k.startswith('S_') and not k.endswith('_sem'))})")
        t = np.asarray(z[f"t_{channel}_ps"], float)
        # The program saves fractions of (I+ - I-)/(I+ + I-); the old data and this GUI use %
        E = np.asarray(z[f"S_{channel}"], float) * PERCENT
        sem = np.asarray(z[f"S_{channel}_sem"], float) * PERCENT if f"S_{channel}_sem" in z else None
        cal = str(z["intensity_calibration"]) if "intensity_calibration" in z else ""
        n_cycles = int(z["n_cycles"]) if "n_cycles" in z else None
        stage = [float(v) for v in z["stage_mm"]] if "stage_mm" in z else None
        stamp = str(z["timestamp"]) if "timestamp" in z else ""
    if max_t_bg > t.min():
        E = back_sub(np.array([t, E]), max_t_bg)[1]
    warn = [] if cal else [f"`{name}` was saved without the intensity calibration (none was in use in the acquisition program)."]
    info = {'File': name, 'Program': NEW_PROGRAM, 'Channel': channel,
            'Intensity calibration': cal or 'none (not in use when it was measured)',
            'Cycles': n_cycles, 'Stage positions (mm)': stage, 'Timestamp': stamp}
    return {'t': t, 'scans': E[None, :], 'sem': sem, 'info': info, 'warnings': warn, 'label': name}


def load_csv_signal(folder, base, channel, calib, max_t_bg):
    """A data set of the 2D-THz camera (see list_csv_sets). The program that wrote it decides how it is read:
    the new acquisition program's files are already intensity-calibrated and carry their own time axis, so no
    calibration file is used; the old program's files are divided by the chosen calibration file (THzExp)."""
    if base.lower().endswith('.npz'):
        return load_npz_signal(folder, base, channel, max_t_bg)
    warn = []
    if camera_data_program(folder, base) == NEW_PROGRAM:
        exp = THzExpNew(os.path.join(folder, base), zero='header', tau_sign='file', verbose=False)
        df = getattr(exp, channel)
        # τ = 0: the stage's Δτ = 0 (zero='header'), or the nearest measured delay
        col = df.columns[1 + int(exp.tau0_index)]
        n_cols = len(df.columns) - 1
        if n_cols > 1:
            tau = float(col)
            warn.append(f"`{base}` is a 2D scan with {n_cols} delays; the τ = 0 trace is used"
                        + ("." if abs(tau) < 1e-9 else f" (τ = 0 was not measured: nearest delay, τ = {tau:g} ps)."))
        if calib not in (None, '', '(none)'):
            warn.append(f"`{base}` comes from the new acquisition program, which already applied the intensity calibration: "
                        f"the calibration file `{calib}` was not used for it.")
        info = {'File': f"{base}_{channel}.csv", 'Program': NEW_PROGRAM,
                'Intensity calibration': exp.header.get('Intensity calibration', 'none (not in use when it was measured)'),
                'Leaked background': exp.background_note, **{k: v for k, v in exp.metadata.items()}}
    else:
        calib_path = None if calib in (None, '', '(none)') else os.path.join(folder, calib)
        exp = THzExp(os.path.join(folder, base), calibration_file=calib_path, shift_times=False, verbose=False)
        df = getattr(exp, channel)
        # τ = 0 of the old data: the delay column with the largest |AB| (THzExp's tau0_index)
        i0 = int(exp.tau0_index)
        col = df.columns[1 + i0]
        if len(df.columns) > 2:
            warn.append(f"`{base}` has {len(df.columns) - 1} delay columns; the τ = 0 one is used (column {i0 + 1}, "
                        "where |AB| is largest).")
        if calib_path is None:
            warn.append(f"`{base}` comes from the old LabVIEW program and no calibration file was chosen: "
                        "its time axis is pixel × time_cal and the pixel response is not corrected.")
        info = {'File': f"{base}_{channel}.csv", 'Program': OLD_PROGRAM,
                'Calibration': calib_path and os.path.basename(calib_path) or 'none (pixel × time_cal)',
                **{k: v for k, v in exp.metadata.items()}}
    t = df['time'].values.astype(float)
    E = df[col].values.astype(float)
    if max_t_bg > t.min():
        E = back_sub(np.array([t, E]), max_t_bg)[1]
    return {'t': t, 'scans': E[None, :], 'info': info, 'warnings': warn, 'label': base}


def load_d2_signal(folder, entry, all_entries, source, signal, ref_sign, max_t_bg):
    meta = parse_trts_header(entry['path'])
    f1, f2 = lockin_scale_factors(meta, LOCKIN_FULL_SCALE)
    warn = []
    if f1 is None or f2 is None:
        warn.append(f"{entry['file']}: lock-in sensitivity missing in the header; channels not scaled.")
    f1, f2 = f1 or 1.0, f2 or 1.0
    posfix = os.path.splitext(entry['file'])[1]
    files_used = [entry['file']]
    if source == SRC_SCANS:
        later = [int(o['time']) for o in all_entries if o['prefix'] == entry['prefix'] and int(o['time']) > int(entry['time'])]
        n_avg = meta['n_averages'] or 1
        scan_files = find_trts_scan_files(folder, entry['prefix'], entry['time'], posfix, n_avg, MAX_FILE_SEARCH,
                                          min(later) if later else None)
        if not scan_files:
            raise FileNotFoundError(f"No individual scans found for {entry['file']}.")
        if len(scan_files) < n_avg:
            warn.append(f"{entry['file']}: found {len(scan_files)} of {n_avg} scans.")
        raw_list = [np.genfromtxt(os.path.join(folder, f)).transpose() for f in scan_files]
        lengths = {r.shape[1] for r in raw_list}
        if len(lengths) > 1:
            n = min(lengths)
            raw_list = [r[:, :n] for r in raw_list]
            warn.append(f"{entry['file']}: scans have different lengths; cut to {n} points.")
        res = average_trts_scans(raw_list, max_t_bg=max_t_bg, multiply_ch1=f1, multiply_ch2=f2, ref_sign=ref_sign,
                                 window='boxcar', pad_power2=0)
        t = res['time']
        scans = res['scans'][:, D2_SIGNALS[signal]]
        files_used = scan_files
    else:
        raw = np.genfromtxt(entry['path'], skip_header=1).transpose()
        t = np.abs(raw[0])
        d = back_sub(np.array([t, raw[1], raw[2]]), max_t_bg, channel2=True)
        E1, E2 = d[1] * f1, d[2] * f2
        ERef, EPump = _combine_channels(E1, E2, ref_sign)
        scans = np.array([{'E1': E1, 'E2': E2, 'ERef': ERef, 'EPump': EPump}[signal]])
    info = {'Average file': entry['file'], 'Scans used': ", ".join(files_used), 'Header': meta['header'],
            'Factors (ch1, ch2)': f"{f1:g}, {f2:g}"}
    return {'t': t, 'scans': scans, 'info': info, 'warnings': warn, 'label': entry['file'].replace(' Average', '')}


def align_signals(ref, samp):
    """Puts reference and sample on a common time grid (the reference grid, extended to cover both; zeros outside)."""
    tr, ts = ref['t'], samp['t']
    dt = float(np.median(np.diff(tr)))
    t0 = tr[0] - dt * np.ceil(max(tr[0] - ts[0], 0) / dt - 1e-9)
    t1 = tr[-1] + dt * np.ceil(max(ts[-1] - tr[-1], 0) / dt - 1e-9)
    t = t0 + dt * np.arange(int(round((t1 - t0) / dt)) + 1)
    msgs = []
    same = len(tr) == len(ts) and np.allclose(tr, ts)
    if not same:
        msgs.append(f"Reference ({len(tr)} pts, {tr[0]:.3g}–{tr[-1]:.3g} ps) and sample ({len(ts)} pts, {ts[0]:.3g}–{ts[-1]:.3g} ps) "
                    f"have different time axes: both put on a common grid of {len(t)} points (zero-padded outside their ranges).")
    for d in (ref, samp):
        d['t_orig'] = d['t']
        d['scans'] = np.array([np.interp(t, d['t'], s, left=0.0, right=0.0) for s in d['scans']])
        d['t'] = t
        d['E'] = d['scans'].mean(axis=0)
        n = len(d['scans'])
        if n > 1:
            d['E_err'] = d['scans'].std(axis=0, ddof=1) / np.sqrt(n)
        elif d.get('sem') is not None:      # .npz block of the new program: its own standard error
            d['E_err'] = np.interp(t, d['t_orig'], d['sem'], left=0.0, right=0.0)
        else:
            d['E_err'] = np.zeros(len(t))
    return t, msgs


def set_dynamic_defaults(data):
    """Defaults that depend on the data set: time window, useful frequency band, KK and fit ranges."""
    t = data['t']
    from mcgillthz.fft_utils import do_fft
    F = do_fft(np.array([t, data['ref']['E']]), window=('tukey', 0.5), pad_power2=12)
    f, amp = F[0], F[1]
    good_lo = np.where((amp > 0.10 * amp.max()) & (f > 0.05))[0]
    good_hi = np.where((amp > 0.03 * amp.max()) & (f > 0.05))[0]
    fmin = float(np.ceil(f[good_lo[0]] * 10) / 10) if len(good_lo) else 0.3
    fmax = float(np.floor(f[good_hi[-1]] * 10) / 10) if len(good_hi) else float(f.max() / 2)
    fmin = max(fmin, 0.1)
    fpeak = float(np.round(f[np.argmax(amp * (f > 0.05))], 2))
    span = fmax - fmin
    return {
        'fft_tmin': float(t.min()), 'fft_tmax': float(t.max()),
        'fft_ph_fmin': float(round(fmin + 0.1 * span, 2)), 'fft_ph_fmax': float(round(fmin + 0.5 * span, 2)),
        'p_fmax': float(round(min(f.max(), 1.6 * fmax), 1)),
        'r_fmin': fmin, 'r_fmax': fmax, 't_fmin': fmin, 't_fmax': fmax,
        'kk_flow': fmin, 'kk_fend': fmax, 'kk_fit_fmin': float(round(fmin + 0.05 * span, 2)),
        'kk_fit_fmax': float(round(fmax - 0.15 * span, 2)), 'kk_fref': float(min(max(fpeak, fmin + 0.1 * span), fmax - 0.2 * span)),
        'fit_fmin': fmin, 'fit_fmax': fmax,
    }


def load_config(folder, keys):
    path = os.path.join(folder, CONFIG_NAME)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        cfg = json.load(f)
    return {k: v for k, v in cfg.items() if k in keys}


# ==========================================
# ANALYSIS
# ==========================================
def fft_settings():
    return {k: ss[k] for k in FFT_DEFAULTS} | {'geometry': ss.imp_geometry}


def compute_fft(data, s):
    """FFT of reference and sample (do_fft via fft_with_errors) and raw R(ω) (get_R_tds) or T(ω) (get_T_tds)."""
    win = window_arg(s['fft_window'], s['fft_tukey'])
    kw = dict(window=win, min_time=float(s['fft_tmin']), max_time=float(s['fft_tmax']), pad_power2=int(s['fft_pad']))
    t = data['t']
    nsel = np.sum((t > kw['min_time']) & (t < kw['max_time']))
    if nsel < 8:
        raise ValueError("The FFT time window contains fewer than 8 points.")
    out = {}
    for role in ('ref', 'samp'):
        out[f'{role}_fft'] = fft_with_errors([np.array([t, E]) for E in data[role]['scans']], **kw)
    ref_td, samp_td = np.array([t, data['ref']['E']]), np.array([t, data['samp']['E']])
    band = [float(s['fft_ph_fmin']), float(s['fft_ph_fmax'])]
    fq = out['ref_fft'][0]
    if np.sum((fq > band[0]) & (fq < band[1])) < 2:
        raise ValueError("The phase-offset fit range contains fewer than 2 frequency points.")
    with np.errstate(divide='ignore', invalid='ignore'):
        if s['geometry'] == 'Reflection':
            X = get_R_tds(ref_td, out['ref_fft'], samp_td, out['samp_fft'], freqs_for_fit=band, offset_sub=False)
            out['n2pi'], out['intercept'] = 0, np.nan
            if s['fft_rm2pi']:
                X[2], out['n2pi'], out['intercept'] = remove_2pi_offset(X[0], X[2], *band)
            else:
                _, _, out['intercept'] = remove_2pi_offset(X[0], X[2], *band)
        else:
            X = get_T_tds(ref_td, out['ref_fft'], samp_td, out['samp_fft'], freqs_for_fit=band)
    out['X'] = X
    w_mask = (t > kw['min_time']) & (t < kw['max_time'])
    out['win_t'] = t[w_mask]
    out['win'] = get_asym_window(win, int(np.sum(w_mask)))
    i_r, i_s = np.argmax(np.abs(data['ref']['E'] * w_mask)), np.argmax(np.abs(data['samp']['E'] * w_mask))
    out['t_peak_ref'], out['t_peak_samp'] = float(t[i_r]), float(t[i_s])
    out['peak_ref'], out['peak_samp'] = float(data['ref']['E'][i_r]), float(data['samp']['E'][i_s])
    return out


def get_fft():
    return memo('fft', fft_settings(), lambda: compute_fft(ss.tds, fft_settings()))


def refl_settings():
    return {k: ss[k] for k in ('r_ref_type', 'r_nref_re', 'r_nref_im', 'r_theta', 'r_pol')}


def reflection_vs_mirror(F, s):
    """Measured R relative to an ideal metal mirror: R = R_meas * (-r_ref). Returns f, |R|, phase, |R| error, phase error."""
    f, amp, ph, aerr, perr = F['X'][:5]
    n_ref = None if s['r_ref_type'] == MIRROR else complex(s['r_nref_re'], s['r_nref_im'])
    fac = reference_factor(f, n_ref, s['r_theta'], s['r_pol'])
    return {'f': f, 'amp': amp * np.abs(fac), 'ph': ph + np.angle(fac), 'aerr': aerr * np.abs(fac), 'perr': perr,
            'n_ref': n_ref}


def kk_settings():
    keys = [k for k in REFL_DEFAULTS if k.startswith('kk_')]
    return {k: ss[k] for k in keys} | fft_settings() | refl_settings()


def compute_kk(Rm, s):
    f, amp, ph = Rm['f'], Rm['amp'], Rm['ph']
    f_low, f_end, f_ref = float(s['kk_flow']), float(s['kk_fend']), float(s['kk_fref'])
    if not (0 < f_low < f_ref < f_end):
        raise ValueError("Need 0 < f_low < f' < f_end.")
    if f_end > f.max():
        raise ValueError("f_end is above the highest frequency of the data.")
    out = {}
    out['fit'] = kk_fit_time_shift(f, amp, ph, f_low, f_end, float(s['kk_fit_fmin']), float(s['kk_fit_fmax']),
                                   amp_err=Rm['aerr'] if s['kk_weight'] else None)
    dts = np.linspace(-float(s['kk_scan_range']), float(s['kk_scan_range']), int(s['kk_scan_n']))
    out['scan'] = kk_scan_time_shift(f, amp, ph, f_low, f_end, f_ref, dts)
    fe = f[(f >= f_low) & (f < f_end) & (f > 0)]
    out['f_eval'] = fe
    lnr_ref = np.log(np.interp(f_ref, f, amp))
    out['amp_calc_raw'] = np.exp(lnr_ref + kk_lnr_from_phase(f, ph, fe, f_low, f_end, f_ref))
    out['lin'] = kk_lnr_from_phase(f, 2 * np.pi * f, fe, f_low, f_end, f_ref)
    out['lnr_ref'] = lnr_ref
    out['phi_direct'] = kk_phase_from_amp(f, amp, fe, f_low, f_end, low=s['kk_low_extrap'])
    return out


def param_rows(terms):
    """Default rows of the parameter table for the given model terms."""
    names = model_param_names(terms)
    fmin, fmax = float(ss.r_fmin), float(ss.r_fmax)
    n_lor = sum(1 for t in terms if t == 'Lorentz')
    lor_pos = np.linspace(fmin, fmax, n_lor + 2)[1:-1] if n_lor else []
    rows, i_lor = [], 0
    for nm in names:
        if nm == 'eps_inf':
            rows.append(dict(key=nm, Parameter='ε∞', Initial=10.0, Min=1.0, Max=1000.0, Fixed=False))
            continue
        if nm == 'A':
            rows.append(dict(key=nm, Parameter=PAR_LABELS['A'], Initial=1.0, Min=0.1, Max=10.0, Fixed=False))
            continue
        term, p = nm.split('_', 1)
        typ = re.sub(r'\d+$', '', term)
        label = f"{term.replace(typ, typ + ' ')}: {PAR_LABELS[p]}"
        if p == 'fp':
            v, lo, hi = (1.0 if typ == 'Lorentz' else 2.0), 0.0, 1000.0
        elif p == 'gamma':
            v, lo, hi = (0.2 if typ == 'Lorentz' else 0.5), 1e-4, 1000.0
        elif p == 'f0':
            v, lo, hi = float(np.round(lor_pos[i_lor], 2)), 0.0, 1000.0
            i_lor += 1
        else:   # Drude-Smith c
            v, lo, hi = -0.5, -1.0, 0.0
        rows.append(dict(key=nm, Parameter=label, Initial=v, Min=lo, Max=hi, Fixed=False))
    return rows


def current_terms():
    return ((['Amplitude'] if ss.fit_amp else []) + (['Drude'] if ss.fit_drude else []) +
            (['Drude-Smith'] if ss.fit_ds else []) + ['Lorentz'] * int(ss.fit_n_lor))


def sync_param_table(terms):
    """Keeps the parameter table consistent with the model terms (existing values are kept when the key matches)."""
    names = model_param_names(terms)
    table = ss.fit_table
    if table is not None and [r['key'] for r in table] == names:
        return
    old = {r['key']: r for r in (ss.get('_fit_table_live') or table or [])}
    new = []
    for r in param_rows(terms):
        if r['key'] in old:
            r.update({k: old[r['key']][k] for k in ('Initial', 'Min', 'Max', 'Fixed')})
        new.append(r)
    ss.fit_table = new
    ss['_fit_table_live'] = new
    ss.pop('fit_editor', None)


def lorentz_sort_perm(names, values):
    """Permutation of the parameter vector that orders the Lorentz terms by increasing f0 (new[i] = old[perm[i]]);
    the other parameters keep their place."""
    idx = {n: i for i, n in enumerate(names)}
    blocks = sorted({n.split('_')[0] for n in names if n.startswith('Lorentz')}, key=lambda b: int(b[len('Lorentz'):]))
    order = sorted(blocks, key=lambda b: float(values[idx[b + '_f0']]))
    perm = list(range(len(names)))
    for dst, src in zip(blocks, order):
        for p in MODEL_TERMS['Lorentz']:
            perm[idx[f'{dst}_{p}']] = idx[f'{src}_{p}']
    return perm


def lorentz_neighbour_bounds(names, values):
    """
    Non-overlapping bounds of the Lorentz f0, so that the oscillators cannot change order during the fit: the boundary
    between two oscillators adjacent in frequency is the midpoint of their f0, and it is the Max of the lower one and the
    Min of the higher one. Returns {key: (Min or None, Max or None)} (None: lowest/highest oscillator, bound unchanged),
    or None if two oscillators have the same f0.
    """
    idx = {n: i for i, n in enumerate(names)}
    keys = sorted((n for n in names if n.startswith('Lorentz') and n.endswith('_f0')), key=lambda k: float(values[idx[k]]))
    f0 = [float(values[idx[k]]) for k in keys]
    if len(set(f0)) < len(f0):
        return None
    mid = [(a + b) / 2 for a, b in zip(f0[:-1], f0[1:])]
    return {k: (mid[j - 1] if j > 0 else None, mid[j] if j < len(keys) - 1 else None) for j, k in enumerate(keys)}


TERM_START_BG = 'background-color: rgba(128, 128, 128, 0.18)'


def term_start_rows(keys):
    """True for the first parameter of each multi-parameter model term (e.g. Drude1_fp, Lorentz2_f0), used to shade
    those rows so that each term is easy to find in the tables."""
    out = []
    for k in keys:
        term, _, p = str(k).partition('_')
        pars = MODEL_TERMS.get(re.sub(r'\d+$', '', term), [])
        out.append(len(pars) > 1 and p == pars[0])
    return out


def shade_term_starts(df, keys, columns=None):
    """Styler shading the first row of each model term (in `columns` only, or the whole row)."""
    start = term_start_rows(keys)
    cols = list(df.columns) if columns is None else columns

    def row_style(row):
        on = start[row.name]
        return [TERM_START_BG if (on and c in cols) else '' for c in row.index]
    return df.style.apply(row_style, axis=1)


def response_from(f, R=None, n=None, aerr=None, perr=None, theta=0.0, pol='s', eps_inf=1.0, dn=None):
    """n, ε, σ (S/m), α (cm⁻¹) and loss function, with errors propagated from the amplitude and phase errors: through R
    (reflection), or through dn = (∂ñ/∂|T|, ∂ñ/∂φ) when ñ was obtained by inverting the transmission."""
    def calc(A, P):
        nn = n_from_R(A * np.exp(1j * P), theta, pol)
        return nn
    if n is None:
        A, P = np.abs(R), np.unwrap(np.angle(R))
        n = calc(A, P)
    with np.errstate(divide='ignore', invalid='ignore'):
        eps = n**2
        sig = sig_from_eps(eps, f, eps_inf=eps_inf)
        out = {'n': n, 'eps': eps, 'sig': sig, 'alpha': abs_coef_from_n(n, f), 'loss': -np.imag(1 / eps)}
    errs = {k: None for k in out}
    if (R is not None or dn is not None) and aerr is not None and perr is not None and (np.any(aerr > 0) or np.any(perr > 0)):
        if R is not None:
            A, P = np.abs(R), np.unwrap(np.angle(R))
            hA, hP = 1e-6 * np.maximum(A, 1e-6), 1e-6
            n0, nA, nP = calc(A, P), calc(A + hA, P), calc(A, P + hP)
        else:
            hA = hP = 1e-6
            n0, nA, nP = n, n + dn[0] * hA, n + dn[1] * hP

        def all_q(nn):
            e = nn**2
            return {'n': nn, 'eps': e, 'sig': sig_from_eps(e, f, eps_inf=eps_inf), 'alpha': abs_coef_from_n(nn, f) + 0j,
                    'loss': -np.imag(1 / e) + 0j}
        with np.errstate(divide='ignore', invalid='ignore'):
            q0, qA, qP = all_q(n0), all_q(nA), all_q(nP)
        for k in out:
            dA, dP = (qA[k] - q0[k]) / hA, (qP[k] - q0[k]) / hP
            errs[k] = np.sqrt((dA.real * aerr)**2 + (dP.real * perr)**2) + 1j * np.sqrt((dA.imag * aerr)**2 + (dP.imag * perr)**2)
    return out, errs


# ==========================================
# SIDEBAR: DATA IMPORT
# ==========================================
st.sidebar.header("1. Data")
c1, c2 = st.sidebar.columns([1, 3])
if c1.button("📁", help="Browse for the data folder", width="stretch"):
    chosen = select_folder()
    if chosen:
        ss['_pending'] = {'imp_folder': chosen}
        st.rerun()
W(c2.text_input, "Data folder", key='imp_folder', label_visibility="collapsed", placeholder="Path to the data folder")
folder = ss.imp_folder.strip()
W(st.sidebar.radio, "File format", [FMT_CSV, FMT_D2, FMT_TXT], key='imp_format', horizontal=True,
  help="Two-column text: any .dat / .txt / .tsv / .csv file whose first two columns are the time (ps) and the field.")
W(st.sidebar.radio, "Geometry", ['Reflection', 'Transmission'], key='imp_geometry', horizontal=True,
  help="All tabs except the FFT tab depend on the geometry.")

ref_choice = samp_choice = None
d2_entries = []
if folder and os.path.isdir(folder):
    if ss.imp_format == FMT_CSV:
        bases, others = list_csv_sets(folder)
        if not bases:
            st.sidebar.warning("No `NAME_A.csv` / `NAME_B.csv` / `NAME_AB.csv` sets or `.npz` blocks in this folder.")
        else:
            guess_ref = next((i for i, b in enumerate(bases) if 'ref' in b.lower()), 0)
            guess_samp = next((i for i, b in enumerate(bases) if i != guess_ref), 0)
            if ss.get('imp_ref_csv') not in bases:
                put('imp_ref_csv', bases[guess_ref])
            if ss.get('imp_samp_csv') not in bases:
                put('imp_samp_csv', bases[guess_samp])
            ref_choice = W(st.sidebar.selectbox, "Reference", bases, key='imp_ref_csv')
            samp_choice = W(st.sidebar.selectbox, "Sample", bases, key='imp_samp_csv')
            progs = {r: camera_data_program(folder, r) for r in dict.fromkeys([ref_choice, samp_choice])}
            st.sidebar.caption("Taken with the " + ("; ".join(f"{r}: {p}" for r, p in progs.items()) if len(set(progs.values())) > 1
                                                    else f"{next(iter(progs.values()))}")
                               + ". " + ("The new program's data are already intensity-calibrated: no calibration file is used for them."
                                         if NEW_PROGRAM in progs.values() else ""))
            needs_calib = OLD_PROGRAM in progs.values()
            c1, c2 = st.sidebar.columns(2)
            if needs_calib:
                cal_opts = ['(none)'] + others
                if ss.imp_calib not in cal_opts:
                    put('imp_calib', next((o for o in others if 'calib' in o.lower()), '(none)'))
                W(c1.selectbox, "Calibration file", cal_opts, key='imp_calib',
                  help="Calibrated time axis and pixel response of the old LabVIEW program's data (THzExp). "
                       "Only used for the data sets taken with the old program.")
            else:
                c1.text_input("Calibration file", value="not needed", disabled=True,
                              help="Data of the new acquisition program are calibrated when they are measured.")
            W(c2.selectbox, "Channel", ['AB', 'A', 'B', 'NL'], key='imp_csv_channel',
              help="AB: both pulses (largest signal). A or B: a single pulse. NL = AB − A − B.")
    elif ss.imp_format == FMT_TXT:
        names = list_txt_files(folder)
        if not names:
            st.sidebar.warning("No two-column text files (.dat, .txt, .tsv, .csv: time in ps, field) in this folder.")
        else:
            g_ref, g_samp = guess_ref_samp(names)
            if ss.get('imp_ref_txt') not in names:
                put('imp_ref_txt', g_ref)
            if ss.get('imp_samp_txt') not in names:
                put('imp_samp_txt', g_samp)
            ref_choice = W(st.sidebar.selectbox, "Reference", names, key='imp_ref_txt')
            samp_choice = W(st.sidebar.selectbox, "Sample", names, key='imp_samp_txt')
            st.sidebar.caption("First column: time (ps); second column: field. Other columns and header lines are ignored.")
    else:
        d2_entries = list_d2_files(folder)
        names = [e['file'] for e in d2_entries]
        if not names:
            st.sidebar.warning("No `PREFIX HHMM Average.d2*` files in this folder.")
        else:
            if ss.get('imp_ref_d2') not in names:
                put('imp_ref_d2', names[0])
            if ss.get('imp_samp_d2') not in names:
                put('imp_samp_d2', names[1] if len(names) > 1 else names[0])
            ref_choice = W(st.sidebar.selectbox, "Reference", names, key='imp_ref_d2')
            samp_choice = W(st.sidebar.selectbox, "Sample", names, key='imp_samp_d2')
            W(st.sidebar.radio, "Source", [SRC_SCANS, SRC_AVG], key='imp_d2_source',
              help="Individual scans give error bars. Their number is read from the 'Averages' entry of the header.")
            c1, c2 = st.sidebar.columns(2)
            W(c1.selectbox, "Signal", list(D2_SIGNALS.keys()), key='imp_d2_signal',
              help="E1/E2: lock-in channels (in volts, from the header sensitivities). ERef/EPump: combinations below.")
            W(c2.selectbox, "ref_sign", list(REF_SIGNS.keys()), key='imp_ref_sign', format_func=lambda k: f"'{k}'",
              help="\n".join(f"'{k}': {v}" for k, v in REF_SIGNS.items()))
    W(st.sidebar.number_input, "Background max time (ps)", step=0.1, key='imp_max_t_bg', format="%.2f",
      help="The mean of the signal before this time is subtracted (back_sub).")
elif folder:
    st.sidebar.error("Folder not found.")

if st.sidebar.button("📥 Load data", type="primary", width="stretch", disabled=ref_choice is None):
    try:
        if ss.imp_format == FMT_CSV:
            calib = ss.imp_calib if needs_calib else None
            ref = load_csv_signal(folder, ref_choice, ss.imp_csv_channel, calib, float(ss.imp_max_t_bg))
            samp = load_csv_signal(folder, samp_choice, ss.imp_csv_channel, calib, float(ss.imp_max_t_bg))
        elif ss.imp_format == FMT_TXT:
            ref = load_txt_signal(folder, ref_choice, float(ss.imp_max_t_bg))
            samp = load_txt_signal(folder, samp_choice, float(ss.imp_max_t_bg))
        else:
            by_name = {e['file']: e for e in d2_entries}
            args = (d2_entries, ss.imp_d2_source, ss.imp_d2_signal, ss.imp_ref_sign, float(ss.imp_max_t_bg))
            ref = load_d2_signal(folder, by_name[ref_choice], *args)
            samp = load_d2_signal(folder, by_name[samp_choice], *args)
        t, msgs = align_signals(ref, samp)
        data = {'t': t, 'ref': ref, 'samp': samp, 'format': ss.imp_format, 'folder': folder}
        ss.tds = data
        ss.data_version += 1
        ss.loaded_folder = folder
        ss.fit_steps = {}
        pending = set_dynamic_defaults(data)
        cfg = load_config(folder, CONFIG_KEYS)
        msgs = msgs + ref['warnings'] + samp['warnings']
        if cfg:
            tbl = cfg.pop('fit_table', None)
            pending.update({k: v for k, v in cfg.items() if k not in IMPORT_DEFAULTS})
            if tbl:
                ss.fit_table = ss['_fit_table_live'] = tbl
                ss.pop('fit_editor', None)
            msgs.append(f"Loaded analysis parameters from `{CONFIG_NAME}`.")
        ss['_pending'] = pending
        ss.import_msgs = msgs
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Import failed: {e}")

if ss.tds is not None:
    d = ss.tds
    st.sidebar.success(f"**Ref:** {d['ref']['label']}  \n**Sample:** {d['samp']['label']}  \n"
                       f"{len(d['t'])} points, dt = {1e3 * (d['t'][1] - d['t'][0]):.3g} fs")

st.sidebar.divider()
st.sidebar.header("2. Configuration")
c1, c2 = st.sidebar.columns(2)
cfg_folder = ss.loaded_folder or folder
if c1.button("💾 Save Config", width="stretch", disabled=not cfg_folder):
    try:
        cfg = {k: ss[k] for k in DEFAULTS}
        cfg['fit_table'] = ss.get('_fit_table_live') or ss.fit_table
        with open(os.path.join(cfg_folder, CONFIG_NAME), 'w') as f:
            json.dump(cfg, f, indent=4)
        st.sidebar.success(f"Saved `{CONFIG_NAME}`.")
    except Exception as e:
        st.sidebar.error(f"Failed to save config: {e}")
if c2.button("📂 Load Config", width="stretch", disabled=not cfg_folder):
    try:
        cfg = load_config(cfg_folder, CONFIG_KEYS)
        if cfg is None:
            st.sidebar.warning(f"No `{CONFIG_NAME}` in the data folder.")
        else:
            tbl = cfg.pop('fit_table', None)
            if tbl:
                ss.fit_table = ss['_fit_table_live'] = tbl
                ss.pop('fit_editor', None)
            ss['_pending'] = cfg
            st.rerun()
    except Exception as e:
        st.sidebar.error(f"Failed to load config: {e}")


# ==========================================
# MAIN TABS
# ==========================================
geom = ss.imp_geometry
X = 'R' if geom == 'Reflection' else 'T'
if geom == 'Reflection':
    tab1, tab2, tab3 = st.tabs(["1. Fourier Transform", "2. Phase Correction (Reflection)", "3. Response Functions"])
else:
    tab1, tab2, tab3 = st.tabs(["1. Fourier Transform", "2. Transmission Analysis", "3. Response Functions"])

# ==========================================
# TAB 1: FFT
# ==========================================
with tab1:
    st.header("1. Fourier Transform")
    if ss.tds is None:
        no_data_info()
    else:
        data = ss.tds
        for m in ss.import_msgs:
            st.info(m)
        with st.expander("📄 File information"):
            c1, c2 = st.columns(2)
            c1.markdown("**Reference**")
            c1.json(data['ref']['info'], expanded=False)
            c2.markdown("**Sample**")
            c2.json(data['samp']['info'], expanded=False)

        st.subheader("FFT settings")
        c1, c2, c3, c4, c5 = st.columns(5)
        W(c1.selectbox, "Window", WINDOWS, key='fft_window',
          help="scipy.signal.get_window names, or the asymmetric 'hann-sin' and 'hann-log' windows (get_asym_window).")
        W(c2.number_input, "Tukey α", min_value=0.0, max_value=1.0, step=0.05, key='fft_tukey', disabled=ss.fft_window != 'tukey')
        W(c3.number_input, "t min (ps)", step=0.1, key='fft_tmin', format="%.3f")
        W(c4.number_input, "t max (ps)", step=0.1, key='fft_tmax', format="%.3f")
        W(c5.number_input, "Pad to 2^n", min_value=0, max_value=20, step=1, key='fft_pad',
          help="Zero-pads the windowed data to 2^n points (do_fft's pad_power2). 1 pads to the next power of 2, 0 does not pad.")
        c1, c2, c3, c4, c5 = st.columns(5)
        lbl = "2π-offset fit" if geom == 'Reflection' else "Phase fit (Jepsen)"
        W(c1.number_input, f"{lbl} f min (THz)", step=0.1, key='fft_ph_fmin', format="%.2f",
          help="Linear fit of the unwrapped phase in this range, extrapolated to zero frequency to remove 2π offsets. "
               "Pick a range with good signal.")
        W(c2.number_input, f"{lbl} f max (THz)", step=0.1, key='fft_ph_fmax', format="%.2f")
        if geom == 'Reflection':
            W(c3.checkbox, "Remove 2π multiples", key='fft_rm2pi',
              help="Only 2π multiples are removed: a real phase offset of the reflection is kept.")
        W(c4.number_input, "Plot f max (THz)", min_value=0.1, step=0.5, key='p_fmax', format="%.1f")
        c5.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        W(c5.checkbox, "Log amplitude", key='p_log')
        W(c5.checkbox, "Error bands", key='p_err')

        F, err = get_fft()
        if err:
            st.error(f"FFT failed: {err}")
        else:
            t = data['t']
            show_err = ss.p_err
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Ref. peak time", f"{F['t_peak_ref']:.3f} ps")
            m2.metric("Sample peak time", f"{F['t_peak_samp']:.3f} ps", f"{F['t_peak_samp'] - F['t_peak_ref']:+.3f} ps", delta_color='off')
            m3.metric("Peak ratio sample/ref", f"{F['peak_samp'] / F['peak_ref']:.3f}")
            # Physical resolution of the (unpadded) time window: 1/(N dt). Zero padding only interpolates the spectrum.
            df_true = true_resolution()
            m4.metric("Freq. resolution", f"{1e3 * df_true:.3g} GHz",
                      help="1/(N·dt) of the selected time window. Zero padding does not improve it: it only interpolates the spectrum "
                           f"(padded grid spacing: {1e3 * F['ref_fft'][0][1]:.3g} GHz).")
            m5.metric("Scans (ref / sample)", f"{len(data['ref']['scans'])} / {len(data['samp']['scans'])}")

            col_a, col_b = st.columns(2)
            with col_a:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                add_trace_err(fig, t, data['ref']['E'], data['ref']['E_err'], f"Reference ({data['ref']['label']})", COLORS['ref'], show_err=show_err, secondary_y=False)
                add_trace_err(fig, t, data['samp']['E'], data['samp']['E_err'], f"Sample ({data['samp']['label']})", COLORS['samp'], show_err=show_err, secondary_y=False)
                fig.add_trace(go.Scatter(x=F['win_t'], y=F['win'], mode='lines', name='FFT window', line=dict(color=COLORS['win'], dash='dot')),
                              secondary_y=True)
                for tv in (ss.fft_tmin, ss.fft_tmax):
                    fig.add_vline(x=tv, line=dict(color=COLORS['win'], width=1, dash='dash'))
                fig.update_xaxes(title_text="Time (ps)")
                fig.update_yaxes(title_text="Field", secondary_y=False)
                fig.update_yaxes(title_text="Window", range=[0, 1.05], secondary_y=True, showgrid=False)
                st.plotly_chart(base_layout(fig, height=420, title="Time domain", uirev='t1_td'), width="stretch")
            with col_b:
                fig = go.Figure()
                sel = F['ref_fft'][0] <= ss.p_fmax
                for role, col, nm in [('ref', COLORS['ref'], 'Reference'), ('samp', COLORS['samp'], 'Sample')]:
                    S = F[f'{role}_fft']
                    add_trace_err(fig, S[0][sel], S[1][sel], S[3][sel], nm, col, show_err=show_err)
                fig.update_xaxes(title_text="Frequency (THz)")
                fig.update_yaxes(title_text="|E(ω)|", type='log' if ss.p_log else 'linear')
                st.plotly_chart(base_layout(fig, height=420, title="Spectra", uirev='t1_fd'), width="stretch")

            Xr = F['X']
            f_lo_plot = 0.3   # THz: below this the raw ratio is dominated by noise
            sel = (Xr[0] >= f_lo_plot) & (Xr[0] <= ss.p_fmax)
            fig = make_subplots(rows=1, cols=2, subplot_titles=[f"|{X}(ω)| = |E_sample / E_ref|", f"Phase φ_{X}(ω)"])
            add_trace_err(fig, Xr[0][sel], Xr[1][sel], Xr[3][sel], f"|{X}|", COLORS['data'], 1, 1, show_err)
            add_trace_err(fig, Xr[0][sel], Xr[2][sel], Xr[4][sel], f"φ_{X} (unwrapped)", COLORS['corr'], 1, 2, show_err)
            lo, hi = float(ss.fft_ph_fmin), float(ss.fft_ph_fmax)
            m = (Xr[0] > lo) & (Xr[0] < hi)
            if m.sum() >= 2:
                a, b = np.polyfit(Xr[0][m], Xr[2][m], 1)
                xx = np.array([f_lo_plot, min(ss.p_fmax, 1.5 * hi)])
                fig.add_trace(go.Scatter(x=xx, y=a * xx + b, mode='lines', name=f'Linear fit ({lo:g}–{hi:g} THz): '
                                         f'slope ≙ {a / (2 * np.pi):+.4f} ps', line=dict(color=COLORS['win'], dash='dash', width=1)), row=1, col=2)
            fig.add_vrect(x0=lo, x1=hi, fillcolor='gray', opacity=0.08, line_width=0, row=1, col=2)
            fig.update_xaxes(title_text="Frequency (THz)", range=[f_lo_plot, float(ss.p_fmax)])
            fig.update_yaxes(title_text=f"|{X}|", row=1, col=1)
            fig.update_yaxes(title_text="Phase (rad)", row=1, col=2)
            st.plotly_chart(base_layout(fig, height=420, title=f"Raw {'reflection' if X == 'R' else 'transmission'} "
                                        f"(no reference correction)", uirev='t1_X'), width="stretch")
            if geom == 'Reflection':
                st.caption(f"Phase convention of the package: {X} = |{X}| exp(+iφ), φ = −angle(FFT). A sample delayed by Δt adds "
                           f"+2πfΔt to φ. 2π multiples removed: {F['n2pi']} (intercept of the linear fit before removal: "
                           f"{F['intercept']:.3f} rad).")


# ==========================================
# TAB 2 (REFLECTION): PHASE CORRECTION
# ==========================================
def phase_plot_base(title):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["|R(ω)|", "Phase φ(ω)"])
    fig.update_xaxes(title_text="Frequency (THz)")
    fig.update_yaxes(title_text="|R|", row=1, col=1)
    fig.update_yaxes(title_text=phase_label(), row=1, col=2)
    return fig


def peak_delay():
    """Time offset (ps) between the peaks (maxima) of the sample and reference pulses, as in basic_plots.plot_transmission:
    Δt_peak = t[argmax(E_sample)] − t[argmax(E_ref)]."""
    d = ss.tds
    return float(d['t'][np.argmax(d['samp']['E'])] - d['t'][np.argmax(d['ref']['E'])])


def phase_baseline(f):
    """Baseline 2πfΔt_peak subtracted from the plotted phases in Tab 2 when the option is on (zero otherwise)."""
    f = np.asarray(f, float)
    return 2 * np.pi * f * peak_delay() if ss.p_ph_base else np.zeros_like(f)


def phase_label():
    return "φ − 2πfΔt_peak (rad)" if ss.p_ph_base else "Phase (rad)"


def phase_baseline_control():
    """Tab 2 option: plot the phases without the linear baseline from the delay between the pulse peaks."""
    c1, c2 = st.columns([3, 2])
    W(c1.checkbox, "Plot the phase without the baseline (φ − 2πfΔt_peak)", key='p_ph_base',
      help="Subtracts 2πfΔt_peak from every phase plotted in this tab, where Δt_peak is the time offset between the "
           "peaks of the sample and reference pulses. Display only: the analysis always uses the full phase.")
    c2.caption(f"Δt_peak = t_peak(sample) − t_peak(reference) = {peak_delay() * 1e3:+.1f} fs")


def fit_signature():
    return json.dumps({'v': ss.data_version, 'fft': fft_settings(), 'refl': refl_settings(), 'terms': current_terms(),
                       'band': [ss.fit_fmin, ss.fit_fmax]}, sort_keys=True, default=str)


def table_arrays(table):
    p0 = np.array([float(r['Initial']) for r in table])
    lb = np.array([float(r['Min']) for r in table])
    ub = np.array([float(r['Max']) for r in table])
    fx = np.array([bool(r['Fixed']) for r in table])
    return p0, lb, ub, fx


# Fit settings stored in (and restored from) a fit-parameter file. The geometry/reference are written for information only.
FIT_FILE_KEYS = ['fit_fmin', 'fit_fmax', 'fit_weight', 'fit_dt_range', 'fit_dt_mode', 'fit_dt_fixed']
FIT_FILE_INFO = ['r_ref_type', 'r_nref_re', 'r_nref_im', 'r_theta', 'r_pol']
FIT_INIT_SOURCES = ['Step 2 results', 'Step 1 results', 'Initial values in the file']


def fit_params_csv(terms, table, steps, outdated):
    """
    Fit-parameter file: '#' header lines (model terms, fit settings, fit quality) followed by a table with one row per
    parameter (initial value, bounds, fixed flag and the results of steps 1-2) and a last row for the time shift (ps).
    """
    rows = [{'key': r['key'], 'Parameter': r['Parameter'], 'Initial': r['Initial'], 'Min': r['Min'], 'Max': r['Max'],
             'Fixed': bool(r['Fixed'])} for r in table]
    same = steps.get('terms') == terms
    r1, r2 = (steps.get(k) if same else None for k in ('step1', 'joint'))
    for i, row in enumerate(rows):
        if r1 is not None:
            row['Step1'], row['Step1_err'] = r1['params'][i], r1['errors'][i]
        if r2 is not None:
            row['Step2'], row['Step2_err'] = r2['params'][i], r2['errors'][i]
    dt_row = {'key': 'dt_ps', 'Parameter': 'Δt (ps)'}
    if r2 is not None:
        dt_row['Step2'], dt_row['Step2_err'] = r2['dt'], (r2['dt_err'] if r2['dt_mode'] == DT_FREE else np.nan)
    rows.append(dt_row)
    df = pd.DataFrame(rows, columns=['key', 'Parameter', 'Initial', 'Min', 'Max', 'Fixed', 'Step1', 'Step1_err', 'Step2',
                                     'Step2_err'])
    head = [f"{FIT_FILE_TITLE} (TDSAnalysisGUI)",
            f"# Ref: {ss.tds['ref']['label']}; Sample: {ss.tds['samp']['label']}",
            f"# terms = {json.dumps(terms)}"]
    head += [f"# {k} = {json.dumps(ss[k])}" for k in FIT_FILE_KEYS]
    head += [f"# info: {k} = {json.dumps(ss[k])}" for k in FIT_FILE_INFO]
    for lab, r in (('Step 1', r1), ('Step 2', r2)):
        if r is not None:
            head.append(f"# {lab}: R2 = {r['r2']:.6g}; chi2_red = {r['chi2_red']:.6g}; success = {r['success']}")
    if r2 is not None:
        head.append(f"# Step 2: dt mode = {r2['dt_mode']}" +
                    (f"; dt from the step 1 fit = {r2['dt_s1']:.6g} ps" if r2.get('dt_s1') is not None else ''))
    if outdated:
        head.append("# WARNING: data or settings changed after the last fit; the results may not match these settings.")
    return "\n".join(head) + "\n" + df.to_csv(index=False, float_format="%.8g")


FIT_FILE_TITLE = "# THz-TDS reflection fit parameters"


def is_fit_params_file(path):
    """True if the file starts with the header written by fit_params_csv (whatever its name)."""
    try:
        with open(path, encoding='utf-8', errors='ignore') as fh:
            return fh.readline().startswith(FIT_FILE_TITLE)
    except OSError:
        return False


def parse_fit_params_csv(text):
    """Reads a file written by fit_params_csv. Returns (terms, settings dict, parameter DataFrame without the Δt row)."""
    terms, settings = None, {}
    for line in text.splitlines():
        if not line.startswith('#'):
            break
        m = re.match(r"#\s*(\w+)\s*=\s*(.+)$", line)
        if m and (m.group(1) == 'terms' or m.group(1) in FIT_FILE_KEYS or m.group(1) == 'fit_s3_dt_free'):
            val = json.loads(m.group(2))
            if m.group(1) == 'terms':
                terms = list(val)
            elif m.group(1) == 'fit_s3_dt_free':   # files from the older three-step version
                settings.setdefault('fit_dt_mode', DT_FREE if val else DT_STEP1)
            else:
                settings[m.group(1)] = val
    df = pd.read_csv(io.StringIO(text), comment='#')
    if 'key' not in df or 'Initial' not in df:
        raise ValueError("Not a fit-parameter file (missing 'key'/'Initial' columns).")
    if terms is None:   # rebuild the model terms from the parameter names
        keys = list(df['key'])
        terms = ((['Amplitude'] if 'A' in keys else []) +
                 [t for t in ('Drude', 'Drude-Smith') if f"{t}1_fp" in keys] +
                 ['Lorentz'] * len({k.split('_')[0] for k in keys if k.startswith('Lorentz')}))
    unknown = [t for t in terms if t not in MODEL_TERMS]
    if unknown:
        raise ValueError(f"Unknown model terms: {unknown}")
    return terms, settings, df[df['key'] != 'dt_ps'].reset_index(drop=True)


def apply_fit_params(terms, settings, df, source):
    """Sets the model terms, fit settings and parameter table from a loaded fit-parameter file, then reruns."""
    col = {'Step 2 results': 'Step2', 'Step 1 results': 'Step1'}.get(source, 'Initial')
    if col == 'Step2' and 'Step3' in df and ('Step2' not in df or df['Step2'].isna().all()):
        col = 'Step3'   # files from the older three-step version (joint fit = step 3)
    pend = {'fit_amp': 'Amplitude' in terms, 'fit_drude': 'Drude' in terms, 'fit_ds': 'Drude-Smith' in terms,
            'fit_n_lor': int(sum(t == 'Lorentz' for t in terms))}
    pend.update({k: v for k, v in settings.items() if k in FIT_FILE_KEYS})
    new_terms = ((['Amplitude'] if pend['fit_amp'] else []) + (['Drude'] if pend['fit_drude'] else []) +
                 (['Drude-Smith'] if pend['fit_ds'] else []) + ['Lorentz'] * pend['fit_n_lor'])
    by_key = {str(r['key']): r for r in df.to_dict('records')}
    table, missing = [], []
    for r in param_rows(new_terms):
        src = by_key.get(r['key'])
        if src is None:
            missing.append(r['Parameter'])
        else:
            for k in ('Min', 'Max'):
                if pd.notna(src.get(k)):
                    r[k] = float(src[k])
            v = src.get(col)
            if v is None or pd.isna(v):
                v = src.get('Initial')
            if v is not None and pd.notna(v):
                r['Initial'] = float(v)
            r['Fixed'] = str(src.get('Fixed')).strip().lower() in ('true', '1', '1.0')
            r['Min'], r['Max'] = min(r['Min'], r['Initial']), max(r['Max'], r['Initial'])
        table.append(r)
    ss.fit_table = ss['_fit_table_live'] = table
    ss.pop('fit_editor', None)
    ss['_pending'] = pend
    msg = f"Fit parameters loaded ({source.lower()} as initial values)."
    if missing:
        msg += " Not in the file (defaults kept): " + ", ".join(missing) + "."
    ss['_toast'] = msg
    st.rerun()


def run_tab2_reflection():
    st.header("2. Phase Correction")
    if ss.tds is None:
        no_data_info()
        return None
    F, err = get_fft()
    if err:
        st.error(f"FFT failed (Tab 1): {err}")
        return None
    phase_baseline_control()

    # --- Reference and geometry ---
    st.subheader("A. Reference and geometry")
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    W(c1.radio, "Reference", [MIRROR, SUBSTRATE], key='r_ref_type',
      help="The measured ratio E_sample/E_ref is multiplied by −r_ref, giving R relative to an ideal metal mirror.")
    is_sub = ss.r_ref_type == SUBSTRATE
    W(c2.number_input, "n_ref (real)", step=0.01, key='r_nref_re', format="%.4f", disabled=not is_sub)
    W(c3.number_input, "n_ref (imag, k)", step=0.01, key='r_nref_im', format="%.4f", disabled=not is_sub,
      help="k > 0 for absorption (convention n + ik).")
    W(c4.number_input, "Incidence angle θ (°)", min_value=0.0, max_value=89.0, step=5.0, key='r_theta', format="%.1f")
    W(c5.radio, "Polarization", ['s', 'p'], key='r_pol', horizontal=True, disabled=ss.r_theta == 0)
    c1, c2, _, _, _ = st.columns([1, 1, 1, 1, 1])
    W(c1.number_input, "Analysis f min (THz)", min_value=0.0, step=0.1, key='r_fmin', format="%.2f",
      help="Frequency range of the response functions (Tab 3).")
    W(c2.number_input, "Analysis f max (THz)", min_value=0.0, step=0.1, key='r_fmax', format="%.2f")

    Rm = reflection_vs_mirror(F, refl_settings())
    f, amp, ph, aerr, perr = Rm['f'], Rm['amp'], Rm['ph'], Rm['aerr'], Rm['perr']
    band = (f >= ss.r_fmin) & (f <= ss.r_fmax)
    if band.sum() < 3:
        st.error("The analysis range contains fewer than 3 frequency points.")
        return None
    if is_sub:
        rr = reference_factor(np.array([1.0]), Rm['n_ref'], ss.r_theta, ss.r_pol)[0]
        st.caption(f"Reference correction: −r_ref = {abs(rr):.4f} · exp({np.angle(rr):+.4f} i).")

    # --- Method ---
    st.subheader("B. Phase correction")
    W(st.radio, "Method", [M_KK, M_FIT, M_MANUAL], key='r_method', horizontal=True,
      help="KK: the time shift between sample and reference is found from the Kramers-Kronig relations (arXiv:2412.18662, "
           "2412.21073). Model fit: |R| is fitted with a dielectric model, then the complex R is fitted together with the time delay. Manual: enter Δt.")
    show_err = ss.p_err
    result = {'f': f[band], 'theta': float(ss.r_theta), 'pol': ss.r_pol, 'aerr': aerr[band], 'perr': perr[band],
              'R_raw': (amp * np.exp(1j * ph))[band], 'model': None}
    dt_final, dt_label = 0.0, ''

    if ss.r_method == M_KK:
        dt_final, dt_label = kk_section(Rm, show_err)
    elif ss.r_method == M_FIT:
        dt_final, dt_label, model = fit_section(Rm, F, show_err)
        result['model'] = model
    else:
        c1, _ = st.columns([1, 4])
        W(c1.number_input, "Δt (ps), sample delayed with respect to the reference", step=0.001, key='man_dt', format="%.4f")
        dt_final, dt_label = float(ss.man_dt), "manual"

    if dt_final is None:
        return None

    # --- Corrected reflection ---
    st.subheader("C. Corrected reflection")
    l_um = C_LIGHT * dt_final * 1e-12 / (2 * np.cos(np.deg2rad(ss.r_theta))) * 1e6
    m1, m2, m3 = st.columns(3)
    m1.metric("Applied time shift Δt", f"{dt_final * 1e3:+.2f} fs", dt_label, delta_color='off')
    m2.metric("Equivalent misplacement l = cΔt / (2 cos θ)", f"{l_um:+.2f} µm")
    m3.metric("Phase change at f max", f"{-2 * np.pi * ss.r_fmax * dt_final:+.3f} rad")
    ph_corr = ph - 2 * np.pi * f * dt_final
    A = amp_factor(result['model']['terms'], result['model']['params']) if result['model'] is not None else 1.0
    if A != 1.0:
        st.caption(f"Amplitude correction: the measured |R| is divided by the fitted A = {A:.4f}.")
    fig = phase_plot_base("")
    add_trace_err(fig, f[band], amp[band] / A, aerr[band] / A, "|R| measured" + (" / A" if A != 1.0 else ""),
                  COLORS['data'], 1, 1, show_err)
    B = phase_baseline(f)
    add_trace_err(fig, f[band], (ph - B)[band], perr[band], "φ raw", COLORS['data'], 1, 2, show_err, dash='dot')
    add_trace_err(fig, f[band], (ph_corr - B)[band], perr[band], "φ corrected", COLORS['corr'], 1, 2, show_err)
    if result['model'] is not None:
        Rmod = R_model(f[band], result['model']['terms'], result['model']['params'], ss.r_theta, ss.r_pol, include_A=False)
        fig.add_trace(go.Scatter(x=f[band], y=np.abs(Rmod), mode='lines', name='Model', line=dict(color=COLORS['model'], dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=f[band], y=np.unwrap(np.angle(Rmod)) - B[band], mode='lines', name='Model', showlegend=False,
                                 line=dict(color=COLORS['model'], dash='dash')), row=1, col=2)
    st.plotly_chart(base_layout(fig, height=400, title="R relative to an ideal mirror", uirev='t2_final'), width="stretch")
    result['R'] = amp[band] / A * np.exp(1j * ph_corr[band])
    result['aerr'] = aerr[band] / A
    result['A'] = A
    result['dt'] = dt_final
    result['method'] = f"{ss.r_method} ({dt_label})"
    return result


def kk_section(Rm, show_err):
    f, amp, ph = Rm['f'], Rm['amp'], Rm['ph']
    st.caption("The measured phase is φ_m = φ_i + 2πfΔt, where Δt is the delay of the sample with respect to the reference "
               "(e.g. a sample misplacement). The inverse (subtractive) KK relation "
               "ln|R(f)| − ln|R(f′)| = (2/π) P∫₀^f_end Ω φ(Ω) [1/(Ω²−f²) − 1/(Ω²−f′²)] dΩ "
               "does not see a linear phase over (0, ∞), so comparing it with the measured |R| gives Δt. "
               "Analytical method: Δ_m(f) = (2/π) P∫₀^f_end Ωφ_m/(Ω²−f²) dΩ − ln|R_m(f)| ≈ 2fΔt ln|(f_end−f)/(f_end+f)| + C. "
               "Below f_low the phase is extrapolated linearly to zero.")
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.number_input, "f_low (THz)", min_value=0.01, step=0.05, key='kk_flow', format="%.2f",
      help="Lowest frequency with good data. Below it, the phase is a straight line to zero at f = 0.")
    W(c2.number_input, "f_end (THz)", min_value=0.1, step=0.1, key='kk_fend', format="%.2f",
      help="Upper limit of the KK integrals. Should be above the resonances of the sample and inside the useful band.")
    W(c3.number_input, "Fit f min (THz)", step=0.05, key='kk_fit_fmin', format="%.2f")
    W(c4.number_input, "Fit f max (THz)", step=0.05, key='kk_fit_fmax', format="%.2f",
      help="Δ_m diverges at f_end: keep the fit range below it.")
    W(c5.number_input, "f′ (THz)", step=0.05, key='kk_fref', format="%.2f",
      help="Reference frequency of the subtractive KK relation (best SNR).")
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.radio, "Δt used for the correction", [KK_ANALYTIC, KK_SCAN], key='kk_use')
    W(c2.number_input, "Scan range ± (ps)", min_value=0.001, step=0.05, key='kk_scan_range', format="%.3f")
    W(c3.number_input, "Scan points", min_value=11, max_value=2001, step=10, key='kk_scan_n')
    W(c4.selectbox, "Low-f |R| (direct KK)", ['constant', 'hagen-rubens'], key='kk_low_extrap',
      help="Extrapolation of |R| below f_low for the direct KK phase (diagnostic only).")
    W(c5.checkbox, "Weight fit with |R| errors", key='kk_weight')

    K, err = memo('kk', kk_settings(), lambda: compute_kk(Rm, kk_settings()))
    if err:
        st.error(f"KK analysis failed: {err}")
        return None, ''
    fit, scan = K['fit'], K['scan']
    dt = fit['dt'] if ss.kk_use == KK_ANALYTIC else scan['dt']
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Δt, analytical fit", f"{fit['dt'] * 1e3:+.2f} fs", f"± {fit['dt_err'] * 1e3:.2f} fs", delta_color='off')
    m2.metric("Fit R² / constant C", f"{fit['r2']:.4f}", f"C = {fit['C']:.4f}", delta_color='off')
    m3.metric("Δt, mismatch minimization", f"{scan['dt'] * 1e3:+.2f} fs", f"grid min {scan['dt_grid'] * 1e3:+.2f} fs", delta_color='off')
    m4.metric("Difference", f"{(fit['dt'] - scan['dt']) * 1e3:+.2f} fs")
    if abs(dt) > 0.95 * ss.kk_scan_range:
        st.warning("The time shift is close to the edge of the scan range: increase the range.")

    fe = K['f_eval']
    col_a, col_b = st.columns(2)
    with col_a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fit['f'], y=fit['delta_m'], mode='markers', name='Δ_m(f) (data)',
                                 marker=dict(color=COLORS['data'], size=5)))
        fig.add_trace(go.Scatter(x=fit['f'], y=fit['delta_fit'], mode='lines', name=f"Fit: Δt = {fit['dt'] * 1e3:+.2f} fs",
                                 line=dict(color=COLORS['corr'])))
        fig.update_xaxes(title_text="Frequency (THz)")
        fig.update_yaxes(title_text="Δ_m")
        st.plotly_chart(base_layout(fig, height=380, title="Analytical method: Δ_m(f)", uirev='kk_dm'), width="stretch")
    with col_b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=scan['dts'] * 1e3, y=scan['mismatch'], mode='lines+markers', name='∫ ||R_calc| − |R_m|| df',
                                 marker=dict(size=4, color=COLORS['data']), line=dict(color=COLORS['data'])))
        if scan['lines'] is not None:
            a1, b1, a2, b2 = scan['lines']
            for a, b, x0, x1 in [(a1, b1, scan['dts'][0], scan['dt']), (a2, b2, scan['dt'], scan['dts'][-1])]:
                xx = np.linspace(max(x0, scan['dt'] - 0.3 * ss.kk_scan_range), min(x1, scan['dt'] + 0.3 * ss.kk_scan_range), 2)
                fig.add_trace(go.Scatter(x=xx * 1e3, y=a * xx + b, mode='lines', showlegend=False, line=dict(color=COLORS['corr'], dash='dash')))
        fig.add_vline(x=scan['dt'] * 1e3, line=dict(color=COLORS['corr'], width=1))
        fig.add_vline(x=fit['dt'] * 1e3, line=dict(color=COLORS['model'], width=1, dash='dot'))
        fig.update_xaxes(title_text="Trial Δt (fs)")
        fig.update_yaxes(title_text="Mismatch", type='log')
        st.plotly_chart(base_layout(fig, height=380, title="Minimization method (red: crossing of the line fits; green: analytical Δt)",
                                    uirev='kk_scan'), width="stretch")

    amp_calc = np.exp(K['lnr_ref'] + kk_lnr_from_phase(f, ph - 2 * np.pi * f * dt, fe, ss.kk_flow, ss.kk_fend, ss.kk_fref))
    fig = phase_plot_base("")
    sel = (f >= ss.kk_flow) & (f < ss.kk_fend)
    add_trace_err(fig, f[sel], amp[sel], Rm['aerr'][sel], "|R| measured", COLORS['data'], 1, 1, show_err)
    fig.add_trace(go.Scatter(x=fe, y=K['amp_calc_raw'], mode='lines', name='|R| from KK, raw phase', line=dict(color=COLORS['win'], dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fe, y=amp_calc, mode='lines', name='|R| from KK, corrected phase', line=dict(color=COLORS['corr'], dash='dash')), row=1, col=1)
    B = phase_baseline(f)
    add_trace_err(fig, f[sel], (ph - B)[sel], Rm['perr'][sel], "φ raw", COLORS['data'], 1, 2, show_err, dash='dot', showlegend=False)
    fig.add_trace(go.Scatter(x=f[sel], y=(ph - 2 * np.pi * f * dt - B)[sel], mode='lines', name='φ corrected', line=dict(color=COLORS['corr'])), row=1, col=2)
    fig.add_trace(go.Scatter(x=fe, y=K['phi_direct'] - phase_baseline(fe), mode='lines', name='φ from direct KK of |R| (diagnostic)',
                             line=dict(color=COLORS['kk'], dash='dash')), row=1, col=2)
    fig.add_vline(x=ss.kk_fref, line=dict(color='gray', width=1, dash='dot'), row=1, col=1)
    st.plotly_chart(base_layout(fig, height=400, title="KK consistency: amplitude from the phase, and phase from the amplitude",
                                uirev='kk_cons'), width="stretch")
    st.caption("The direct KK relation (phase from |R|, with |R| constant above f_end) is sensitive to the truncation of the "
               "integral, and is shown only as a check of the corrected phase.")
    return dt, ('analytical' if ss.kk_use == KK_ANALYTIC else 'minimization')


def fit_section(Rm, F, show_err):
    f, amp, ph, aerr = Rm['f'], Rm['amp'], Rm['ph'], Rm['aerr']
    st.markdown("**Model:** ε(f) = ε∞ − f_p²/(f² + ifγ) [Drude] − f_p²/(f² + ifγ)·(1 + cγ/(γ − if)) [Drude-Smith] "
                "+ Σ f_p²/(f_0² − f² − ifγ) [Lorentz], with f_p = ω_p/2π, γ = 1/(2πτ), all in THz. "
                "A·R, with R = −r(ñ = √ε), is compared with the measured R (relative to an ideal mirror); A = 1 unless the "
                "amplitude factor is enabled.")
    c1, c3, c4, c5 = st.columns([1.5, 1, 1, 1])
    W(c1.checkbox, "Drude term", key='fit_drude')
    W(c1.checkbox, "Drude-Smith term", key='fit_ds')
    W(c1.checkbox, "Amplitude factor A", key='fit_amp',
      help="Constant factor multiplying the model reflection, to absorb an amplitude mismatch between the sample and reference "
           "measurements. The measured R is divided by A before computing the response functions.")
    W(c3.number_input, "Lorentz terms", min_value=0, step=1, key='fit_n_lor')
    W(c4.number_input, "Fit f min (THz)", step=0.1, key='fit_fmin', format="%.2f")
    W(c5.number_input, "Fit f max (THz)", step=0.1, key='fit_fmax', format="%.2f")
    terms = current_terms()
    sync_param_table(terms)
    fm = (f >= ss.fit_fmin) & (f <= ss.fit_fmax)
    if fm.sum() < len(ss.fit_table) + 2:
        st.error("Not enough frequency points in the fit range.")
        return None, '', None

    steps = ss.fit_steps
    sig = fit_signature()
    if steps and steps.get('sig') != sig:
        st.warning("Data, FFT settings, reference or model changed since the last fit: the results below are outdated.")

    # Parameter table (initial values, bounds, fixed)
    st.markdown("**Initial values and bounds** (edit the table; tick *Fixed* to keep a parameter constant)")
    df = pd.DataFrame(ss.fit_table)
    # Shades the name of the first parameter of each term (Streamlit styles only the non-editable columns)
    edited = st.data_editor(shade_term_starts(df, df['key'], ['Parameter']), key='fit_editor', hide_index=True, width="stretch", disabled=['key', 'Parameter'],
                            column_order=['Parameter', 'Initial', 'Min', 'Max', 'Fixed'],
                            column_config={'Initial': st.column_config.NumberColumn(format="%.5g"),
                                           'Min': st.column_config.NumberColumn(format="%.4g"),
                                           'Max': st.column_config.NumberColumn(format="%.4g")})
    table = edited.to_dict('records')
    ss['_fit_table_live'] = table
    p0, lb, ub, fx = table_arrays(table)
    bad = (p0 < lb) | (p0 > ub) | (lb >= ub)
    if np.any(bad):
        st.error("Each initial value must lie between its bounds (Min < Max): " + ", ".join(r['Parameter'] for r, b in zip(table, bad) if b))

    def set_initial(params, msg):
        new = [dict(r) for r in table]
        for r, v in zip(new, params):
            r['Initial'] = float(v)
            if v < r['Min']:
                r['Min'] = float(v)
            if v > r['Max']:
                r['Max'] = float(v)
        ss.fit_table = ss['_fit_table_live'] = new
        ss.pop('fit_editor', None)
        ss['_toast'] = msg
        st.rerun()

    n_lor = sum(t == 'Lorentz' for t in terms)
    if n_lor >= 2:
        cb1, cb2, _ = st.columns([1, 1, 2])
        if cb2.button("⇥ Bound f₀ by neighbours", width="stretch",
                      help="Gives each Lorentz f₀ its own frequency range, so the oscillators cannot change order "
                           "during the fit: the boundary between two oscillators adjacent in frequency is halfway between "
                           "their initial f₀, and is the Max of the lower one and the Min of the higher one. The lowest "
                           "oscillator keeps its Min and the highest keeps its Max."):
            nb = lorentz_neighbour_bounds([r['key'] for r in table], p0)
            if nb is None:
                ss['_toast'] = "⚠️ Two Lorentz terms have the same initial f₀: change one of them first."
            else:
                new = [dict(r) for r in table]
                for r in new:
                    if r['key'] in nb:
                        lo, hi = nb[r['key']]
                        r['Min'] = float(lo) if lo is not None else r['Min']
                        r['Max'] = float(hi) if hi is not None else r['Max']
                ss.fit_table = ss['_fit_table_live'] = new
                ss.pop('fit_editor', None)
                ss['_toast'] = "Lorentz f₀ ranges set halfway between neighbours: the oscillators cannot change order."
            st.rerun()
        if cb1.button("↕ Sort Lorentz terms by f₀", disabled=bool(np.any(bad)), width="stretch",
                     help="Reorders the Lorentz terms so that Lorentz 1 has the lowest initial resonance frequency f₀. "
                          "Each term keeps its own initial value, bounds and Fixed flag, and the fit results shown below "
                          "are reordered with it."):
            names = [r['key'] for r in table]
            perm = lorentz_sort_perm(names, p0)
            if perm == list(range(len(names))):
                ss['_toast'] = "The Lorentz terms are already ordered by f₀."
            else:
                new = [dict(r) for r in table]
                for r, i in zip(new, perm):
                    r.update({k: table[i][k] for k in ('Initial', 'Min', 'Max', 'Fixed')})
                ss.fit_table = ss['_fit_table_live'] = new
                ss.pop('fit_editor', None)
                st_ = ss.fit_steps
                if st_ and st_.get('terms') == terms:
                    st_['p0'] = [st_['p0'][i] for i in perm]
                    for k in ('step1', 'joint'):
                        if k in st_:
                            st_[k]['params'] = np.asarray(st_[k]['params'])[perm]
                            st_[k]['errors'] = np.asarray(st_[k]['errors'])[perm]
                ss['_toast'] = "Lorentz terms sorted by increasing f₀."
            st.rerun()

    # Step buttons
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Step 1** · fit |R|")
        W(st.checkbox, "Weight with |R| errors", key='fit_weight')
        if st.button("① Fit |R|", type="primary", width="stretch", disabled=bool(np.any(bad))):
            try:
                r1 = fit_reflection_amplitude(f[fm], amp[fm], terms, p0, lb, ub, fx, ss.r_theta, ss.r_pol,
                                              amp_err=aerr[fm] if ss.fit_weight else None)
                ss.fit_steps = {'sig': sig, 'terms': terms, 'p0': p0.tolist(), 'step1': r1}
                st.rerun()
            except Exception as e:
                st.error(f"Step 1 failed: {e}")
    with c2:
        st.markdown("**Step 2** · joint fit of complex R and the time delay")
        if ss.fit_dt_mode not in DT_MODES:
            put('fit_dt_mode', DT_FREE)
        W(st.radio, "Time delay Δt", DT_MODES, key='fit_dt_mode',
          help="Keep Δt fixed: Δt stays at the value entered below. "
               "Fit Δt from the step 1 fit only: Δt is found by matching the measured complex R to the step 1 model "
               "(frequency domain, within the search range), then kept fixed in the joint fit. "
               "Fit Δt: Δt is a free parameter of the joint fit, starting from the step 1 estimate (within the search "
               "range around it).")
        if ss.fit_dt_mode == DT_FIXED:
            W(st.number_input, "Δt (ps), sample delayed with respect to the reference", step=0.001, key='fit_dt_fixed',
              format="%.4f")
        else:
            W(st.number_input, "Search range ± (ps)", min_value=0.01, step=0.1, key='fit_dt_range', format="%.2f")
        if st.button("② Joint fit", type="primary", width="stretch", disabled='step1' not in steps or bool(np.any(bad))):
            try:
                p1 = steps['step1']['params']
                R_meas = (amp * np.exp(1j * ph))[fm]
                rng, mode, dt_s1 = float(ss.fit_dt_range), ss.fit_dt_mode, None
                if mode == DT_FIXED:
                    dt0 = float(ss.fit_dt_fixed)
                else:
                    dt0 = dt_s1 = fit_time_shift_spectrum(f[fm], R_meas, R_model(f[fm], terms, p1, ss.r_theta, ss.r_pol),
                                                          dt_range=(-rng, rng))['dt']
                r2 = fit_reflection_complex(f[fm], R_meas, terms, np.clip(p1, lb, ub), lb, ub, fx, ss.r_theta, ss.r_pol,
                                            dt0=dt0, fit_dt=(mode == DT_FREE), dt_bounds=(dt0 - rng, dt0 + rng))
                r2.update(dt_mode=mode, dt_s1=dt_s1)
                steps['joint'] = r2
                st.rerun()
            except Exception as e:
                st.error(f"Step 2 failed: {e}")
    with c3:
        st.markdown("**Use results**")
        if ss.fit_init_from not in ('Step 2', 'Step 1'):
            put('fit_init_from', 'Step 2')
        W(st.radio, "Copy to initial values from", ['Step 2', 'Step 1'], key='fit_init_from', horizontal=True)
        init_key = 'joint' if ss.fit_init_from == 'Step 2' else 'step1'
        if st.button(f"{ss.fit_init_from} → initial values", width="stretch", disabled=init_key not in steps):
            set_initial(steps[init_key]['params'], f"Initial values set to the {ss.fit_init_from.lower()} results.")
        st.caption("The phase correction (Δt) and the model of the following sections come from step 2.")
    if '_toast' in ss:
        st.toast(ss.pop('_toast'))

    # Plots of each step. Data: solid lines with markers and error bands. Initial guess: dotted orange. Fits: dashed
    # (step 1 green, final fit = step 2 black).
    perr = Rm['perr']
    DATA = dict(mode='lines+markers', show_err=show_err, marker_size=independent_points(f[fm]))
    fit_line = lambda color: dict(color=color, dash='dash', width=2)
    same = steps.get('terms') == terms
    s1 = steps.get('step1') if same else None
    s2 = steps.get('joint') if same else None
    col_a, col_b = st.columns(2)
    with col_a:
        fig = go.Figure()
        add_trace_err(fig, f[fm], amp[fm], aerr[fm], "|R| measured", COLORS['data'], **DATA)
        if not np.any(bad):
            fig.add_trace(go.Scatter(x=f[fm], y=np.abs(R_model(f[fm], terms, p0, ss.r_theta, ss.r_pol)), mode='lines',
                                     name='Initial guess', line=dict(color=COLORS['init'], dash='dot')))
        if s1 is not None:
            fig.add_trace(go.Scatter(x=f[fm], y=np.abs(R_model(f[fm], terms, s1['params'], ss.r_theta, ss.r_pol)),
                                     mode='lines', name='Step 1 fit', line=fit_line(COLORS['model'])))
        if s2 is not None:
            fig.add_trace(go.Scatter(x=f[fm], y=np.abs(R_model(f[fm], terms, s2['params'], ss.r_theta, ss.r_pol)),
                                     mode='lines', name='Final fit', line=fit_line(COLORS['ref'])))
        fig.update_xaxes(title_text="Frequency (THz)")
        fig.update_yaxes(title_text="|R|")
        st.plotly_chart(base_layout(fig, height=400, title="Reflection amplitude", uirev='fit_s1'), width="stretch")
    with col_b:
        if s1 is not None:
            fig = go.Figure()
            B = phase_baseline(f[fm])
            add_trace_err(fig, f[fm], ph[fm] - B, perr[fm], "φ raw", COLORS['data'], **DATA)
            if s2 is not None:
                add_trace_err(fig, f[fm], ph[fm] - 2 * np.pi * f[fm] * s2['dt'] - B, perr[fm],
                              f"φ − 2πfΔt, final fit (Δt = {s2['dt'] * 1e3:+.2f} fs)", COLORS['corr'], **DATA)
            fig.add_trace(go.Scatter(x=f[fm], y=np.unwrap(np.angle(R_model(f[fm], terms, s1['params'], ss.r_theta, ss.r_pol))) - B,
                                     mode='lines', name='Step 1 fit', line=fit_line(COLORS['model'])))
            if s2 is not None:
                fig.add_trace(go.Scatter(x=f[fm], y=np.unwrap(np.angle(R_model(f[fm], terms, s2['params'], ss.r_theta, ss.r_pol))) - B,
                                         mode='lines', name='Final fit', line=fit_line(COLORS['ref'])))
            fig.update_xaxes(title_text="Frequency (THz)")
            fig.update_yaxes(title_text=phase_label())
            st.plotly_chart(base_layout(fig, height=400, title="Reflection phase", uirev='fit_s2'), width="stretch")
        else:
            st.info("Run step 1 to see the phase comparison.")

    # Parameter monitor (below the plots)
    if 'step1' in steps and steps.get('terms') != terms:
        st.info("The model terms changed: run step 1 again.")
    elif 'step1' in steps:
        st.markdown("**Fitted parameters**")
        rows = []
        r1, r2 = steps['step1'], steps.get('joint')
        C1, C2 = 'Step 1 · |R| fit', 'Step 2 · joint complex fit'
        for i, r in enumerate(table):
            row = {'Parameter': r['Parameter'], 'Initial (used)': steps['p0'][i] if i < len(steps['p0']) else np.nan,
                   C1: fmt_pm(r1['params'][i], r1['errors'][i])}
            if r2 is not None:
                row[C2] = fmt_pm(r2['params'][i], r2['errors'][i])
            rows.append(row)
        if r2 is not None:
            if r2['dt_mode'] == DT_FREE:
                dt_txt = fmt_pm(r2['dt'] * 1e3, r2['dt_err'] * 1e3) + f" (step 1 estimate {r2['dt_s1'] * 1e3:+.3f})"
            else:
                dt_txt = f"{r2['dt'] * 1e3:+.3f} " + ("(fixed)" if r2['dt_mode'] == DT_FIXED else "(from the step 1 fit)")
            rows.append({'Parameter': 'Δt (fs)', 'Initial (used)': np.nan, C1: '—', C2: dt_txt})
        qual = {'Parameter': 'R² / χ²_red', C1: f"{r1['r2']:.4f} / {r1['chi2_red']:.3g}"}
        if r2 is not None:
            qual[C2] = f"{r2['r2']:.4f} / {r2['chi2_red']:.3g}"
        rows.append(qual)
        mon = pd.DataFrame(rows)
        order = [c for c in ['Parameter', 'Initial (used)', C1, C2] if c in mon]
        mon_keys = [r['key'] for r in table] + [''] * (len(mon) - len(table))
        st.dataframe(shade_term_starts(mon[order].fillna('').astype(str).replace('nan', ''), mon_keys),
                     hide_index=True, width="stretch")
        if not r1['success']:
            st.warning(f"Step 1: {r1['message']}")
        if r2 is not None and not r2['success']:
            st.warning(f"Step 2: {r2['message']}")

    # Save / load the fit parameters
    st.markdown("**Save / load fit parameters**")
    c_save, c_load = st.columns(2)
    with c_save:
        st.caption("Model terms, fit settings, initial values, bounds, fixed flags and the results of steps 1–2 "
                   "(with errors), as a CSV file.")
        csv_fit = fit_params_csv(terms, table, steps, outdated=bool(steps) and steps.get('sig') != sig)
        fname_fit = f"TDS_{ss.tds['samp']['label']}_fit_parameters.csv".replace(' ', '_')
        cs1, cs2 = st.columns(2)
        cs1.download_button("⬇️ Download parameters", csv_fit, fname_fit, "text/csv", width="stretch")
        save_to_folder(cs2, "💾 Save to data folder", fname_fit, csv_fit, key='fit_save')
    with c_load:
        up = st.file_uploader("Upload a fit-parameter file (.csv)", type=['csv'], key='fit_upload')
        try:
            in_folder = sorted(fn for fn in os.listdir(ss.loaded_folder)
                               if fn.lower().endswith('.csv') and is_fit_params_file(os.path.join(ss.loaded_folder, fn)))
        except OSError:
            in_folder = []
        # (no key: the widget is recreated, with the first file selected, when the list of files changes)
        pick = st.selectbox("…or pick one saved in the data folder", in_folder, index=0 if in_folder else None,
                            disabled=up is not None or not in_folder,
                            placeholder="(no fit-parameter files in the data folder)")
        if pick not in in_folder:
            pick = in_folder[0] if in_folder else None
        src = st.radio("Initial values from", FIT_INIT_SOURCES, horizontal=True, key='fit_load_src',
                       help="Which column of the file becomes the initial values. Parameters without a value in that column "
                            "keep the file's initial value.")
        if st.button("📂 Load parameters", width="stretch", disabled=up is None and not pick):
            try:
                if up is not None:
                    text = up.getvalue().decode('utf-8')
                else:
                    with open(os.path.join(ss.loaded_folder, pick)) as fh:
                        text = fh.read()
                apply_fit_params(*parse_fit_params_csv(text), src)
            except Exception as e:   # st.rerun() raises a BaseException, so it is not caught here
                st.error(f"Could not load the file: {e}")

    if 'joint' not in steps or steps.get('terms') != terms:
        return None, '', None
    r2 = steps['joint']
    return r2['dt'], 'model fit (step 2)', {'terms': terms, 'params': np.asarray(r2['params'])}


# ==========================================
# TAB 2 (TRANSMISSION)
# ==========================================
T_HELP = {
    'thick_analytic': "Fresnel coefficients taken as real (weak absorption): n from the phase, k from the amplitude, in closed form. "
                      "The quickest estimate; biased where k is not small compared with n.",
    'thick': "Exact inversion of the complex Fresnel coefficients and propagation. The echoes of the sample are outside the "
             "FFT time window (cut by the window in Tab 1).",
    'echoes': "As the thick sample, plus M round trips inside the sample within the FFT window: use it when the window "
              "holds the first M Fabry-Pérot echoes.",
    'thin': "Infinite Fabry-Pérot sum: all the echoes of the sample overlap with the main pulse (thin sample, or a window "
            "long enough to hold all of them).",
    'general': "Sample on a substrate, with M₁ echoes in the substrate and M₂ in the sample within the window. The reference "
               "is the bare substrate.",
    'tinkham': "Film much thinner than the wavelength on a substrate (or free-standing): σ = (1 + n_sub)/(Z₀d)·(1/T − 1). "
               "ñ of the film is obtained from σ and the film ε∞.",
}


def trans_inputs():
    """Parameters of the transmission model (Tab 2), with the thickness in m."""
    model = ss.t_model
    use_sub = ss.t_sub or model == 'general'
    n1 = complex(ss.t_n1_re, ss.t_n1_k) if use_sub else 1.0 + 0j
    return dict(model=model, d2=ss.t_d_um * 1e-6, n1=n1, d1=ss.t_d1_um * 1e-6 if model == 'general' else 0.0, n3=1.0,
                M1=int(ss.t_M1), M2=int(ss.t_M2), eps_inf_film=float(ss.t_epsinf_film))


def invert_model(key, fb, Ab, Pb, Aeb, Peb, p):
    kw = {k: v for k, v in p.items() if k not in ('model', 'd2')}
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        return invert_transmission_with_errors(key, fb, Ab, Pb, p['d2'], amp_err=Aeb, phase_err=Peb, **kw)


def echo_caption(fb, Ab, Pb, F, p):
    """Round-trip times in the sample (and substrate) against the time left in the FFT window after the sample pulse."""
    t = ss.tds['t']
    t_left = min(float(ss.fft_tmax), float(t.max())) - F['t_peak_samp']
    with np.errstate(divide='ignore', invalid='ignore'):
        n_est = np.nanmedian(np.real(n_thick_analytic(fb, Ab, Pb, p['d2'], p['n1'], p['n3'])))
    parts = []
    if np.isfinite(n_est) and n_est > 0:
        tau = 2 * n_est * p['d2'] / C_LIGHT * 1e12
        parts.append(f"sample round trip 2nd/c ≈ {tau:.3g} ps (n ≈ {n_est:.3g}) → **{int(t_left // tau) if tau > 0 else 0}** "
                     f"echo(es) in the window")
    if p['model'] == 'general' and p['d1'] > 0:
        tau1 = 2 * np.real(p['n1']) * p['d1'] / C_LIGHT * 1e12
        parts.append(f"substrate round trip ≈ {tau1:.3g} ps → **{int(t_left // tau1)}** echo(es)")
    if parts:
        st.caption(f"FFT window ends {t_left:.3g} ps after the sample peak: " + "; ".join(parts) + ".")


def run_tab2_transmission():
    st.header("2. Transmission Analysis")
    st.caption("Inverts the measured T = E_sample/E_reference for the complex refractive index ñ = n + ik of the sample, "
               "using the transfer functions of Neu & Schmuttenmaer, J. Appl. Phys. 124, 231101 (2018), Sec. VI. The "
               "reference is the same path without the sample (air, or the bare substrate).")
    if ss.tds is None:
        no_data_info()
        return None
    F, err = get_fft()
    if err:
        st.error(f"FFT failed (Tab 1): {err}")
        return None
    phase_baseline_control()
    c1, c2, c3, c4, _ = st.columns(5)
    W(c1.number_input, "Analysis f min (THz)", min_value=0.0, step=0.1, key='t_fmin', format="%.2f")
    W(c2.number_input, "Analysis f max (THz)", min_value=0.0, step=0.1, key='t_fmax', format="%.2f")
    W(c3.number_input, "Thickness d (µm)", min_value=0.0001, step=10.0, key='t_d_um', format="%.4f",
      help="Thickness of the sample (or of the film, for Tinkham).")
    W(c4.number_input, "Phase offset (× 2π)", step=1, key='t_n2pi',
      help="Adds 2πm to the measured phase, if the unwrapping missed whole turns at low frequency.")

    left, right = st.columns([3, 2])
    with left:
        W(st.radio, "Transmission model", list(T_MODELS), key='t_model', format_func=lambda k: T_MODELS[k])
        st.caption(T_HELP[ss.t_model])
    with right:
        model = ss.t_model
        if model == 'general':
            st.caption("Substrate (reference: bare substrate)")
        else:
            W(st.checkbox, "Sample on a substrate (reference: bare substrate)", key='t_sub',
              help="The sample sits on the exit side of a substrate of index n_sub; the reference goes through the bare "
                   "substrate.")
        if ss.t_sub or model == 'general':
            s1, s2, s3 = st.columns(3)
            W(s1.number_input, "n_sub", min_value=0.01, step=0.01, key='t_n1_re', format="%.4f")
            W(s2.number_input, "k_sub", min_value=0.0, step=0.001, key='t_n1_k', format="%.4f")
            if model == 'general':
                W(s3.number_input, "d_sub (µm)", min_value=0.0, step=10.0, key='t_d1_um', format="%.2f")
        e1, e2, _ = st.columns(3)
        if model == 'general':
            W(e1.number_input, "M₁ (substrate echoes)", min_value=0, step=1, key='t_M1')
        if model in ('echoes', 'general'):
            W(e2.number_input, "M₂ (sample echoes)", min_value=0, step=1, key='t_M2')
        if model == 'tinkham':
            W(e1.number_input, "Film ε∞", step=0.5, key='t_epsinf_film', format="%.3f",
              help="Background permittivity of the film, used only to give ñ (and ε) of the film from σ. Use the same "
                   "value for 'ε∞ removed from σ' in Tab 3 to get back the Tinkham σ.")

    f, A, P, Ae, Pe = F['X'][:5]
    band = (f >= ss.t_fmin) & (f <= ss.t_fmax) & (f > 0)
    if band.sum() < 3:
        st.error("The analysis range contains fewer than 3 frequency points.")
        return None
    fb, Ab, Pb, Aeb, Peb = f[band], A[band], P[band] + 2 * np.pi * int(ss.t_n2pi), Ae[band], Pe[band]
    p = trans_inputs()
    if p['d2'] <= 0:
        st.error("The thickness must be positive.")
        return None
    if model != 'tinkham':
        echo_caption(fb, Ab, Pb, F, p)
    inv = invert_model(model, fb, Ab, Pb, Aeb, Peb, p)
    n = inv['n']
    bad = ~np.isfinite(n) | (inv['resid'] > 1e-6)
    if np.any(bad):
        st.warning(f"The inversion did not converge at {bad.sum()} of {len(fb)} frequencies (shown as gaps). Check the "
                   f"thickness, the phase offset and the number of echoes; with echoes, T(ñ) is not one-to-one and the "
                   f"iteration can land on another branch.")
        n = np.where(bad, np.nan + 1j * np.nan, n)

    # Measured T and T recomputed from the extracted ñ
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        lt = log_T_model(model, n, fb, p['d2'], p['n1'], p['d1'], p['n3'], p['M1'], p['M2'], p['eps_inf_film'])
    base = phase_baseline(fb)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["|T(ω)|", "Phase φ_T(ω)"])
    add_trace_err(fig, fb, Ab, Aeb, "Measured", COLORS['data'], 1, 1, ss.p_err, legendgroup='meas')
    add_trace_err(fig, fb, Pb - base, Peb, "Measured", COLORS['data'], 1, 2, ss.p_err, legendgroup='meas', showlegend=False)
    fig.add_trace(go.Scatter(x=fb, y=np.exp(np.real(lt)), mode='lines', name='Model T(ñ)', legendgroup='mod',
                             line=dict(color=COLORS['model'], dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fb, y=np.imag(lt) - base, mode='lines', name='Model T(ñ)', legendgroup='mod', showlegend=False,
                             line=dict(color=COLORS['model'], dash='dash')), row=1, col=2)
    fig.update_xaxes(title_text="Frequency (THz)")
    fig.update_yaxes(title_text="|T|", row=1, col=1)
    fig.update_yaxes(title_text=phase_label().replace("φ", "φ_T"), row=1, col=2)
    st.plotly_chart(base_layout(fig, height=380, title="Transmission in the analysis range (model: T recomputed from the "
                                "extracted ñ)", uirev='t2t'), width="stretch")

    # Extracted dielectric function ε = ñ², with the other models for comparison
    others = [k for k in T_MODELS if k != model]
    W(st.multiselect, "Compare with the models", others, key='t_compare', format_func=lambda k: T_MODELS[k],
      help="Overlays ε from other models (with the same parameters) on the plot below.")
    eps = n**2
    eps_err = None
    if Aeb is not None and Peb is not None:
        dA, dP = 2 * n * inv['dn_damp'], 2 * n * inv['dn_dphase']   # dε = 2ñ dñ
        eps_err = (np.sqrt((dA.real * Aeb)**2 + (dP.real * Peb)**2) + 1j * np.sqrt((dA.imag * Aeb)**2 + (dP.imag * Peb)**2))
    fig = make_subplots(rows=1, cols=2, subplot_titles=["ε₁", "ε₂"])
    add_trace_err(fig, fb, np.real(eps), None if eps_err is None else np.real(eps_err), T_MODELS[model], COLORS['real'], 1, 1,
                  ss.p_err, legendgroup='sel')
    add_trace_err(fig, fb, np.imag(eps), None if eps_err is None else np.imag(eps_err), T_MODELS[model], COLORS['imag'], 1, 2,
                  ss.p_err, legendgroup='sel', showlegend=False)
    palette = ['#2ca02c', '#9467bd', '#ff7f0e', '#8c564b', '#7f7f7f']
    for i, k in enumerate([k for k in ss.t_compare if k in others]):
        nk = invert_model(k, fb, Ab, Pb, None, None, p)['n']
        ek = np.where(np.isfinite(nk), nk**2, np.nan)
        for col, y in ((1, np.real(ek)), (2, np.imag(ek))):
            fig.add_trace(go.Scatter(x=fb, y=y, mode='lines', name=T_MODELS[k], legendgroup=k, showlegend=col == 1,
                                     line=dict(color=palette[i % len(palette)], dash='dot')), row=1, col=col)
    fig.update_xaxes(title_text="Frequency (THz)")
    fig.update_yaxes(title_text="ε₁", row=1, col=1)
    fig.update_yaxes(title_text="ε₂", row=1, col=2)
    st.plotly_chart(base_layout(fig, height=380, title="Extracted dielectric function ε = ε₁ + iε₂ = ñ²", uirev='t2n'),
                    width="stretch")
    if model == 'tinkham':
        st.caption(f"Sheet conductivity at {fb[len(fb) // 2]:.2f} THz: σd = {inv['sig_sheet'][len(fb) // 2]:.3g} S.")

    d_txt = f"d = {ss.t_d_um:g} µm"
    if ss.t_sub or model == 'general':
        d_txt += f", substrate ñ = {p['n1'].real:g} + {p['n1'].imag:g}i" + (f", {ss.t_d1_um:g} µm" if model == 'general' else "")
    if model in ('echoes', 'general'):
        d_txt += (f", M₁ = {p['M1']}" if model == 'general' else "") + f", M₂ = {p['M2']}"
    keep = ~bad
    dn = (inv['dn_damp'][keep], inv['dn_dphase'][keep])
    return {'f': fb[keep], 'n': n[keep], 'dn': dn, 'R': None, 'model': None, 'method': f"{T_MODELS[model]}; {d_txt}",
            'theta': 0.0, 'pol': 's', 'aerr': Aeb[keep], 'perr': Peb[keep],
            'T_amp': Ab[keep], 'T_phase': Pb[keep], 'transmission': True, 'd': p['d2']}


# ==========================================
# TAB 3: RESPONSE FUNCTIONS
# ==========================================
def complex_fig(x, y, yerr, ymod_x, ymod, title, labels, ylab, show_err, uirev):
    fig = make_subplots(rows=1, cols=2, subplot_titles=labels)
    add_trace_err(fig, x, np.real(y), None if yerr is None else np.real(yerr), labels[0], COLORS['real'], 1, 1, show_err)
    add_trace_err(fig, x, np.imag(y), None if yerr is None else np.imag(yerr), labels[1], COLORS['imag'], 1, 2, show_err)
    if ymod is not None:
        fig.add_trace(go.Scatter(x=ymod_x, y=np.real(ymod), mode='lines', name='Model', line=dict(color=COLORS['model'], dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=ymod_x, y=np.imag(ymod), mode='lines', name='Model', showlegend=False,
                                 line=dict(color=COLORS['model'], dash='dash')), row=1, col=2)
    fig.update_xaxes(title_text=f"Frequency ({ss.res_xunit})")
    fig.update_yaxes(title_text=ylab[0], row=1, col=1)
    fig.update_yaxes(title_text=ylab[1], row=1, col=2)
    return base_layout(fig, height=360, title=title, uirev=uirev)


def dynamic_range(f, noise_fmin):
    """Dynamic range of the reference spectrum, DR(f) = |E_ref(f)| / noise floor, with the noise floor taken as the median
    |E_ref| at f >= noise_fmin (Tab 1 FFT). Returns DR at f, the noise floor and the frequency where the floor starts."""
    F, err = get_fft()
    if err:
        return None, None, None
    fr, Ar = F['ref_fft'][0], F['ref_fft'][1]
    sel = fr >= noise_fmin
    if sel.sum() < 5:                        # not enough points above noise_fmin: use the top 20% of the spectrum
        noise_fmin = float(fr[int(0.8 * len(fr))])
        sel = fr >= noise_fmin
    floor = float(np.median(Ar[sel]))
    return np.interp(f, fr, Ar) / floor, floor, noise_fmin


def alpha_max(n_re, d, DR):
    """Largest measurable absorption coefficient (cm⁻¹), α_max = (2/d) ln[DR · 4n/(n + 1)²] (Jepsen & Fischer,
    Opt. Lett. 30, 29 (2005)), with d in m; NaN where the argument of the log is below 1."""
    arg = DR * 4 * n_re / (n_re + 1)**2
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(arg > 1, 2 / (d * 100) * np.log(arg), np.nan)


def run_tab3(result):
    st.header("3. Response Functions")
    if ss.tds is None:
        no_data_info()
        return
    if result is None:
        st.info("Complete the analysis in Tab 2 first.")
        return
    trans = result.get('transmission', False)
    st.caption(f"{'Transmission model' if trans else 'Phase correction'}: **{result['method']}**")
    c1, c2, c3, c4, c5 = st.columns(5)
    W(c1.selectbox, "Frequency unit", list(X_UNITS.keys()), key='res_xunit')
    W(c2.selectbox, "Conductivity unit", list(SIG_UNITS.keys()), key='res_sig_unit')
    W(c3.number_input, "ε∞ removed from σ", step=1.0, key='res_epsinf', format="%.3f",
      help="σ = −iε₀ω(ε − ε∞). Use 1 for the total conductivity, or the background permittivity to get the free-carrier part.")
    has_model = result.get('model') is not None
    if has_model:
        eps_inf_fit = float(result['model']['params'][0])
        if c3.button(f"Use fitted ε∞ = {eps_inf_fit:.3g}"):
            ss['_pending'] = {'res_epsinf': eps_inf_fit}
            st.rerun()
    c4.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    W(c4.checkbox, "Error bands", key='res_err')
    W(c5.checkbox, "Show model", key='res_model', disabled=not has_model)
    amax = None
    if trans and result.get('d'):
        c1, c2, c3, _, _ = st.columns(5)
        W(c1.number_input, "Noise floor from f ≥ (THz)", min_value=0.0, step=0.5, key='res_noise_fmin', format="%.2f",
          help="The noise floor is the median reference amplitude above this frequency (Tab 1 FFT), and the dynamic range "
               "is DR(f) = |E_ref(f)| / noise floor.")
        c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        W(c2.checkbox, "Show α_max", key='res_amax',
          help="Largest absorption coefficient the measurement can resolve, α_max = (2/d)·ln[DR·4n/(n+1)²] (Jepsen & "
               "Fischer, Opt. Lett. 30, 29 (2005)). Above it, the transmitted field is below the noise floor and α is "
               "not reliable.")
        DR, floor, fn = dynamic_range(result['f'], float(ss.res_noise_fmin))
        if DR is not None:
            amax = alpha_max(np.real(result['n']), result['d'], DR)
            i = int(np.argmax(DR))
            c3.caption(f"Noise floor from f ≥ {fn:.2f} THz. Peak DR = {DR[i]:.3g} ({20 * np.log10(DR[i]):.0f} dB) at "
                       f"{result['f'][i]:.2f} THz.")

    f = result['f']
    q, qe = response_from(f, R=result.get('R'), n=result.get('n'), aerr=result.get('aerr'), perr=result.get('perr'),
                          theta=result['theta'], pol=result['pol'], eps_inf=float(ss.res_epsinf), dn=result.get('dn'))
    neg = np.mean(np.imag(q['n']) < 0)
    if neg > 0.05 and trans:
        st.warning(f"k < 0 (gain, unphysical for a passive sample) in {100 * neg:.0f}% of the analysis range. Check the "
                   f"thickness, the reference (with a substrate, the reference must be the bare substrate) and the number "
                   f"of echoes in Tab 2.")
    elif neg > 0.05:
        st.warning(f"k < 0 (gain, unphysical for a passive sample) in {100 * neg:.0f}% of the analysis range. Check the phase "
                   f"correction: e.g. for KK, f_end should lie above the resonances of the sample; for the model fit, the model "
                   f"may be missing a term.")
    xs = X_UNITS[ss.res_xunit]
    sig_s = SIG_UNITS[ss.res_sig_unit]
    show_err = ss.res_err
    mod = None
    fd = np.linspace(f.min(), f.max(), 600)
    if has_model and ss.res_model:
        nm = n_from_eps(eps_model(fd, result['model']['terms'], result['model']['params']))
        mod, _ = response_from(fd, n=nm, eps_inf=float(ss.res_epsinf))
        mod['R'] = R_model(fd, result['model']['terms'], result['model']['params'], result['theta'], result['pol'], include_A=False)

    if result.get('R') is not None:
        R = result['R']
        Rq = np.abs(R) + 1j * np.unwrap(np.angle(R))
        Re = None if result.get('aerr') is None else result['aerr'] + 1j * result['perr']
        Rmod = None if mod is None else np.abs(mod['R']) + 1j * np.unwrap(np.angle(mod['R']))
        st.plotly_chart(complex_fig(f * xs, Rq, Re, fd * xs, Rmod, "Corrected reflection R (relative to an ideal mirror)",
                                    ["|R|", "Phase φ (rad)"], ["|R|", "φ (rad)"], show_err, 'r3_R'), width="stretch")
    # Dielectric function and optical conductivity: full width, one below the other
    st.plotly_chart(complex_fig(f * xs, q['eps'], qe['eps'], fd * xs, None if mod is None else mod['eps'],
                                "Dielectric function ε = ε₁ + iε₂", ["ε₁", "ε₂"], ["ε₁", "ε₂"], show_err, 'r3_eps'), width="stretch")
    unit = ss.res_sig_unit
    st.plotly_chart(complex_fig(f * xs, q['sig'] * sig_s, None if qe['sig'] is None else qe['sig'] * sig_s, fd * xs,
                                None if mod is None else mod['sig'] * sig_s, f"Optical conductivity σ = σ₁ + iσ₂ ({unit})",
                                ["σ₁", "σ₂"], [f"σ₁ ({unit})", f"σ₂ ({unit})"], show_err, 'r3_sig'), width="stretch")
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(complex_fig(f * xs, q['n'], qe['n'], fd * xs, None if mod is None else mod['n'],
                                    "Refractive index ñ = n + ik", ["n", "k"], ["n", "k"], show_err, 'r3_n'), width="stretch")
    with col_b:
        lq = q['alpha'] + 1j * q['loss']
        le = None if qe['alpha'] is None else np.real(qe['alpha']) + 1j * np.real(qe['loss'])
        lm = None if mod is None else mod['alpha'] + 1j * mod['loss']
        fig = complex_fig(f * xs, lq, le, fd * xs, lm, "Absorption coefficient and loss function",
                          ["α (cm⁻¹)", "−Im(1/ε)"], ["α (cm⁻¹)", "−Im(1/ε)"], show_err, 'r3_abs')
        if amax is not None and ss.res_amax:
            fig.add_trace(go.Scatter(x=f * xs, y=amax, mode='lines', name='α_max',
                                     line=dict(color=COLORS['win'], dash='dash')), row=1, col=1)
        st.plotly_chart(fig, width="stretch")

    # Export
    out = pd.DataFrame({'freq_THz': f})
    if result.get('R') is not None:
        out['R_amp'], out['R_phase_raw'] = np.abs(result['R']), np.unwrap(np.angle(result['R_raw']))
        if result.get('A', 1.0) != 1.0:
            out['R_amp_raw'] = np.abs(result['R_raw'])
        out['R_phase_corr'] = np.unwrap(np.angle(result['R']))
        if result.get('aerr') is not None:
            out['R_amp_err'], out['R_phase_err'] = result['aerr'], result['perr']
    if result.get('T_amp') is not None:
        out['T_amp'], out['T_phase'] = result['T_amp'], result['T_phase']
        if result.get('aerr') is not None:
            out['T_amp_err'], out['T_phase_err'] = result['aerr'], result['perr']
    for k, (a, b) in {'n': ('n', 'k'), 'eps': ('eps1', 'eps2'), 'sig': ('sig1_S_per_m', 'sig2_S_per_m')}.items():
        out[a], out[b] = np.real(q[k]), np.imag(q[k])
        if qe[k] is not None:
            out[a + '_err'], out[b + '_err'] = np.real(qe[k]), np.imag(qe[k])
    out['alpha_cm-1'], out['loss'] = q['alpha'], q['loss']
    if amax is not None:
        out['alpha_max_cm-1'] = amax
    if has_model:
        nmf = n_from_eps(eps_model(f, result['model']['terms'], result['model']['params']))
        out['model_n'], out['model_k'] = np.real(nmf), np.imag(nmf)
        out['model_eps1'], out['model_eps2'] = np.real(nmf**2), np.imag(nmf**2)
    header = (f"# THz-TDS analysis. Ref: {ss.tds['ref']['label']}; Sample: {ss.tds['samp']['label']}; Geometry: {geom}; "
              f"Method: {result['method']}; Δt = {result.get('dt', 0.0):.6g} ps; eps_inf removed from sigma = {ss.res_epsinf}\n")
    if has_model:
        header += "# Model: " + ", ".join(f"{n}={v:.6g}" for n, v in zip(model_param_names(result['model']['terms']), result['model']['params'])) + "\n"
    csv_text = header + out.to_csv(index=False)
    fname = f"TDS_{ss.tds['samp']['label']}_response.csv".replace(' ', '_')
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("⬇️ Download CSV", csv_text, fname, "text/csv", width="stretch")
    save_to_folder(c2, "💾 Save CSV to data folder", fname, csv_text, key='res_save')


with tab2:
    result = run_tab2_reflection() if geom == 'Reflection' else run_tab2_transmission()
with tab3:
    run_tab3(result)
