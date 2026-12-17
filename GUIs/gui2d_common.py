"""Shared code of the 2D THz GUIs (2DAnalysisGUI.py and 2DBatchAnalysisGUI.py).

* Session state and widgets, as in the TDS and TRTS GUIs: ``W`` creates a keyed widget that keeps its value across
  reruns and tabs, ``put`` sets a value before the widget is drawn, ``rerun_with`` reruns with new values and
  ``memo`` caches a calculation in Session State until its inputs change.
* Plot helpers (layout, error bands, colour maps, heatmaps cropped to the shown range).
* The processing steps of a 2D scan (still-background removal, 2D window, 2D FFT, time-frequency maps, pulse spectra
  for the normalization, Gaussian filter), shared by both GUIs so that a batch is processed exactly as the
  single-scan analysis.
* Live fit panels: peaks (line widths), decays (dynamics) and trends, built on mcgillthz.twodim_fits.

Both GUIs keep their parameters in ``analysis_config.json`` in the data folder (same name and keys as the legacy 2D
GUIs, so their configs still load).
"""

import hashlib
import json
import os
import subprocess
import sys
import types
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import hilbert

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mcgillthz.twodim_analysis import window_2d, compute_2d_fft, apply_2d_gaussian_filter      # noqa: E402
from mcgillthz.thz2d_import import (load_thz2d_scan, extract_thz2d_bases, pick_thz2d_sets,       # noqa: E402
                                    is_thz2d_file, is_thz2d_block, load_reference_scan, thz2d_base)
from mcgillthz.fft_utils import do_fft_all_taus, do_fft, get_asym_window                        # noqa: E402
from mcgillthz import twodim_fits as tf                                                          # noqa: E402

CONFIG_NAME = "analysis_config.json"
WINDOWS = ['hann', 'tukey', 'hamming', 'blackman', 'nuttall', 'blackmanharris', 'hann-sin', 'hann-log', 'boxcar']
T_WINDOWS = ['tukey', 'hann', 'hamming', 'blackman', 'nuttall', 'blackmanharris', 'boxcar']   # window_2d (scipy only)
PARTS = ['Amplitude', 'Real', 'Imaginary', 'Phase']
NORMS = ['None', 'B-pulse FFT', 'A-pulse FFT', 'B-pulse power', 'A-pulse power']
CMAPS = ['jet', 'magma', 'inferno', 'viridis', 'plasma', 'cividis', 'turbo', 'hot', 'bwr', 'RdBu', 'seismic',
         'coolwarm', 'icefire', 'twilight']
SEQ_CMAPS = ['viridis', 'plasma', 'magma', 'inferno', 'cividis', 'coolwarm', 'turbo', 'jet']
COLORS = {'A': '#d62728', 'B': '#1f77b4', 'AB': '#000000', 'NL': '#7f7f7f', 'ref': '#000000', 'data': '#1f77b4',
          'init': '#ff7f0e', 'fit': '#000000', 'real': '#d62728', 'imag': '#1f77b4', 'win': '#7f7f7f'}
PEAK_COLORS = ['#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22']
DIAG_LINES = [(0, 0), (1, 0), (-1, 0), (2, 0)]     # guide lines (m, b) of the 2D maps: ν_τ = m·ν_t + b

# Keys whose values are in the t / τ coordinates (or their frequencies) of one time convention: a config saved with
# the other convention does not set them.
CONVENTION_KEYS = ['fft_min_time', 'fft_max_time', 'win_min_time', 'win_max_time', 'win_flat_tau_start',
                   'win_flat_tau_end', 'win_min_tau', 'win_max_tau', 'win_t_base_min', 'win_t_base_max',
                   'gauss_center_t', 'gauss_center_tau', 't7_fft_min_t', 't7_fft_max_t', 'pk_center_t', 'pk_center_tau',
                   't1_min_t', 't1_max_t', 't1_tau', 't2_tau', 'tds_tau', 'win_tau_show', 'g_env_tmin', 'g_env_tmax',
                   'g_taus', 'b_pf_tau', 'b_tds_tau', 'b_g_tmin', 'b_g_tmax', 'b_g_start', 'b_g_end',
                   'b_cs_m', 'b_cs_b', 'b_cs_c']

ss = st.session_state

# ====================================================================================================== state/widgets
_WRITTEN = set()


def begin_run(defaults):
    """Call once at the top of a GUI: applies the values of rerun_with, then the defaults of missing keys."""
    _WRITTEN.clear()
    # Keep the values of widgets that are not drawn in this run (Streamlit deletes the state of a keyed widget that
    # is not drawn; writing it back detaches it from that clean-up)
    for k in list(ss.get('_widget_keys', set())):
        if k in ss:
            put(k, ss[k])
    if '_pending' in ss:
        for k, v in ss.pop('_pending').items():
            put(k, v)
    for k, v in defaults.items():
        if k not in ss:
            put(k, v)


def put(k, v):
    ss[k] = v
    _WRITTEN.add(k)


def W(widget_fn, label, *args, key, **kwargs):
    """Creates a keyed widget, passing the value stored in Session State as its initial value (so that widgets first
    drawn in a tab that is not open still show the stored value)."""
    name = widget_fn.__name__
    ss.setdefault('_widget_keys', set()).add(key)
    if key in _WRITTEN:     # value comes from Session State: an explicit default would trigger Streamlit's warning
        for arg in ('value', 'index', 'default'):
            kwargs.pop(arg, None)
    elif key in ss:
        v = ss[key]
        if name in ('selectbox', 'radio', 'multiselect', 'pills', 'segmented_control', 'select_slider'):
            options = list(args[0]) if args else list(kwargs.get('options', []))
        if name in ('selectbox', 'radio'):
            if v in options:
                kwargs['index'] = options.index(v)
        elif name == 'multiselect' or (name in ('pills', 'segmented_control') and kwargs.get('selection_mode') == 'multi'):
            kwargs['default'] = [o for o in v if o in options] if isinstance(v, (list, tuple)) else None
        elif name in ('pills', 'segmented_control'):
            kwargs['default'] = v if v in options else None
        elif name == 'select_slider':
            if (v in options) or (isinstance(v, (list, tuple)) and all(o in options for o in v)):
                kwargs['value'] = v
        else:
            kwargs['value'] = v
    return widget_fn(label, *args, key=key, **kwargs)


def rerun_with(pending=None):
    """st.rerun() that keeps the values of all widgets, then applies `pending` (Streamlit drops the state of keyed
    widgets that are not drawn in a run, so a rerun requested before the rest of the page is drawn would reset
    them)."""
    keep = {k: ss[k] for k in ss.get('_widget_keys', set()) | _WRITTEN if k in ss}
    keep.update(pending or {})
    ss['_pending'] = keep
    st.rerun()


def ensure_option(key, options, default=None):
    """Puts a valid value in a select widget's key before it is drawn."""
    if ss.get(key) not in options and options:
        put(key, default if default in options else options[0])


def arr_hash(*arrays):
    h = hashlib.md5()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def memo(name, key_obj, fn):
    """Caches fn() in Session State while key_obj does not change. Returns (value, error message or None)."""
    key = json.dumps(key_obj, sort_keys=True, default=str)
    store = ss.setdefault('_memo', {})
    cache = store.get(name)
    if cache is None or cache[0] != key:
        try:
            cache = (key, fn(), None)
        except Exception as e:      # noqa: BLE001 - shown in the GUI
            cache = (key, None, f"{type(e).__name__}: {e}")
        store[name] = cache
    return cache[1], cache[2]


def clear_memo():
    ss['_memo'] = {}


# ============================================================================================================== files
def _tk_dialog(code):
    result = subprocess.run([sys.executable, "-c", "import tkinter as tk\nfrom tkinter import filedialog\n"
                             "root = tk.Tk()\nroot.attributes('-topmost', True)\nroot.withdraw()\n" + code],
                            capture_output=True, text=True)
    return result.stdout.strip()


def select_folder(title="Select the folder with the 2D THz data"):
    return _tk_dialog(f"print(filedialog.askdirectory(title={title!r}))")


def list_scans(folder):
    """2D scans of the new acquisition program in a folder: (bases with NAME_A / NAME_B / NAME_AB csv files and a
    thz2d header, sorted; number of other A/B/AB sets, which are old LabVIEW data)."""
    try:
        files = set(os.listdir(folder))
    except OSError:
        return [], 0
    names = sorted({f[:-7] for f in files if f.endswith('_AB.csv') and f"{f[:-7]}_A.csv" in files
                    and f"{f[:-7]}_B.csv" in files})
    new = [n for n in names if is_thz2d_file(os.path.join(folder, f"{n}_AB.csv"))]
    return new, len(names) - len(new)


def list_blocks(folder):
    """Blocks saved by the acquisition program (.npz), which can be references for the linear THz-TDS."""
    try:
        return sorted(f for f in os.listdir(folder) if is_thz2d_block(f))
    except OSError:
        return []


def preferred_scans(names):
    """One file set per scan (export of the average > export > average > first repetition), as pick_thz2d_sets."""
    kept, _ = pick_thz2d_sets(names)
    return kept


def scan_kind(name):
    if name.endswith('_avg_cor'):
        return 'export of the average'
    if name.endswith('_cor'):
        return 'export'
    if name.endswith('_avg'):
        return 'average'
    return 'repetition'


def load_config_file(folder):
    """analysis_config.json of a folder as a flat dict (the legacy GUIs nest the plot settings), with the legacy
    window names ('tukey (alpha=0.5)') split into a name and an α. None if there is none."""
    path = os.path.join(folder, CONFIG_NAME)
    if not folder or not os.path.exists(path):
        return None
    with open(path) as f:
        raw = json.load(f)
    cfg = {}
    for k, v in raw.items():
        if isinstance(v, dict) and k in ('plotting', 'active', 'active_plotting', 'plotting_settings'):
            cfg.update(v)
        else:
            cfg[k] = v
    for key, alpha_key in (('fft_window_type', 'fft_tukey_alpha'), ('t7_fft_win', 't7_tukey_alpha')):
        v = cfg.get(key)
        if isinstance(v, str) and v.startswith('tukey ('):
            cfg[key] = 'tukey'
            try:
                cfg.setdefault(alpha_key, float(v.split('=')[1].rstrip(')')))
            except (IndexError, ValueError):
                cfg.setdefault(alpha_key, 0.5)
    return cfg


def save_config_file(folder, values):
    """Writes analysis_config.json, keeping the keys of an existing file that are not in `values` (e.g. those of the
    other 2D GUI)."""
    path = os.path.join(folder, CONFIG_NAME)
    cfg = load_config_file(folder) or {}
    cfg.update(values)
    with open(path, 'w') as f:
        json.dump(cfg, f, indent=4, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return path


def apply_config(cfg, keys, convention):
    """The values of `cfg` for `keys`, without the time / delay coordinates when cfg was saved with another time
    convention. Returns (values, message or None)."""
    cfg_conv = cfg.get('time_convention', 'steady')
    same = cfg_conv == convention
    out = {k: v for k, v in cfg.items() if k in keys and (same or k not in CONVENTION_KEYS)}
    msg = None if same else (f"`{CONFIG_NAME}` was saved with the {cfg_conv}-nonlinearity convention: its time / delay "
                             "ranges, windows and filter centres were not loaded (they are in the other coordinates).")
    return out, msg


# ============================================================================================================= colours
@lru_cache(maxsize=64)
def _mpl_scale(name):
    cmap = plt.get_cmap(name)
    out = []
    for i in range(256):
        r, g, b, _ = cmap(i / 255.0)
        out.append((i / 255.0, f'rgb({int(255 * r)}, {int(255 * g)}, {int(255 * b)})'))
    return tuple(out)


def plotly_cmap(name):
    low = name.lower()
    if low == 'bwr':
        return 'RdBu_r'
    if low == 'icefire':
        return 'IceFire'
    if low == 'rdbu':
        return 'RdBu_r'
    try:
        return [list(c) for c in _mpl_scale(name)]
    except ValueError:
        return name


def sequence_colors(n, cmap='viridis', end=0.9):
    cm = plt.get_cmap(cmap)
    vals = np.linspace(0, end, n) if n > 1 else [0.0]
    return ['#%02x%02x%02x' % tuple(int(255 * c) for c in cm(v)[:3]) for v in vals]


def value_colors(values, cmap='viridis', end=0.9):
    """Colours that follow the values (e.g. temperatures) instead of their order."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return []
    lo, hi = np.nanmin(v), np.nanmax(v)
    nv = (v - lo) / (hi - lo) * end if hi > lo else np.full(len(v), 0.0)
    cm = plt.get_cmap(cmap)
    return ['#%02x%02x%02x' % tuple(int(255 * c) for c in cm(x)[:3]) for x in nv]


def hex_to_rgba(h, alpha):
    h = h.lstrip('#')
    return f'rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})'


def default_cmap(part, div=False):
    if part == 'Phase':
        return 'twilight'
    if part in ('Real', 'Imaginary') or div:
        return 'bwr'
    return 'jet'


# =============================================================================================================== plots
def base_layout(fig, height=420, title=None, uirev=None, has_legend=True):
    """Legend above the plot area, figure title at the top left (as the TDS / TRTS GUIs)."""
    top = (95 if title else 70) if has_legend else (45 if title else 20)
    plot_h = max(height - top - 50, 100)
    fig.update_layout(template="plotly_white", height=height, margin=dict(t=top, b=10, l=10, r=10), uirevision=uirev,
                      title=dict(text=title or '', x=0, xanchor='left', y=1 - 8 / height, yanchor='top', font=dict(size=15)),
                      legend=dict(orientation='h', yanchor='bottom', y=1 + 26 / plot_h, xanchor='right', x=1))
    return fig


def add_trace_err(fig, x, y, err, name, color, row=None, col=None, show_err=True, dash='solid', width=1.8,
                  secondary_y=None, showlegend=True, mode='lines', legendgroup=None, marker_size=5, opacity=1.0):
    """A line, plus a shaded ±err band if err is given."""
    kw = {}
    if row is not None:
        kw.update(row=row, col=col)
    if secondary_y is not None:
        kw['secondary_y'] = secondary_y
    x, y = np.asarray(x, float), np.asarray(y, float)
    if show_err and err is not None and np.any(np.asarray(err) > 0):
        err = np.nan_to_num(np.asarray(err, float))
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([y + err, (y - err)[::-1]]),
                                 fill='toself', fillcolor=hex_to_rgba(color, 0.2), line=dict(width=0),
                                 hoverinfo='skip', showlegend=False, legendgroup=legendgroup or name), **kw)
    fig.add_trace(go.Scatter(x=x, y=y, mode=mode, name=name, line=dict(color=color, dash=dash, width=width),
                             marker=dict(color=color, size=marker_size), opacity=opacity, showlegend=showlegend,
                             legendgroup=legendgroup or name), **kw)


def part_of(z, part):
    if part == 'Amplitude':
        return np.abs(z)
    if part == 'Real':
        return np.real(z)
    if part == 'Imaginary':
        return np.imag(z)
    if part == 'Phase':
        return np.angle(z)
    raise ValueError(part)


def log_of(z):
    z = np.abs(z)
    pos = z[z > 0]
    floor = pos.min() if pos.size else 1e-12
    return np.log10(np.where(z > 0, z, floor))


def auto_limits(Z, kind):
    """Colour limits: symmetric about 0 ('div'), [min, max] percentiles ('seq') or [−π, π] ('phase')."""
    Z = np.asarray(Z, float)
    Z = Z[np.isfinite(Z)]
    if kind == 'phase':
        return -np.pi, np.pi
    if Z.size == 0:
        return 0.0, 1.0
    if kind == 'div':
        m = float(np.percentile(np.abs(Z), 99.9)) or 1.0
        return -m, m
    lo, hi = float(np.percentile(Z, 0.1)), float(np.percentile(Z, 99.9))
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def limit_kind(part, div=False, log=False):
    if part == 'Phase':
        return 'phase'
    if log:
        return 'seq'
    return 'div' if (part in ('Real', 'Imaginary') or div) else 'seq'


def color_controls(key, Z, kind, default_cmap_name='jet', label="🎨 Colour scale", container=None):
    """Popover with the colour map and the colour limits (automatic or entered). Returns (cmap, zmin, zmax)."""
    box = (container or st).popover(label, width="stretch")
    a_lo, a_hi = auto_limits(Z, kind)
    with box:
        ensure_option(f'{key}_cmap', CMAPS, default_cmap_name)
        W(st.selectbox, "Colour map", CMAPS, key=f'{key}_cmap')
        if f'{key}_auto' not in ss:
            put(f'{key}_auto', True)
        W(st.checkbox, "Automatic limits", key=f'{key}_auto',
          help="Symmetric about 0 for signed values, 0.1–99.9 percentiles otherwise, ±π for phases.")
        if ss[f'{key}_auto'] or f'{key}_min' not in ss:
            put(f'{key}_min', float(a_lo))
            put(f'{key}_max', float(a_hi))
        c1, c2 = st.columns(2)
        W(c1.number_input, "min", key=f'{key}_min', format="%.4g", disabled=ss[f'{key}_auto'])
        W(c2.number_input, "max", key=f'{key}_max', format="%.4g", disabled=ss[f'{key}_auto'])
    lo, hi = (a_lo, a_hi) if ss[f'{key}_auto'] else (float(ss[f'{key}_min']), float(ss[f'{key}_max']))
    return ss[f'{key}_cmap'], lo, hi


def heatmap(z, x, y, xlabel, ylabel, zlabel='', cmap='jet', zmin=None, zmax=None, title=None, height=500,
            xr=None, yr=None, uirev=None, xunit='', yunit='', smooth=False, colorbar=True):
    """Heatmap of z (len(y) × len(x)), cropped to the ranges xr / yr (so only what is shown is sent to the browser)."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z)
    xs = np.ones(len(x), bool) if xr is None else (x >= xr[0] - 1e-9) & (x <= xr[1] + 1e-9)
    ys = np.ones(len(y), bool) if yr is None else (y >= yr[0] - 1e-9) & (y <= yr[1] + 1e-9)
    if xs.sum() < 2:
        xs = np.ones(len(x), bool)
    if ys.sum() < 2:
        ys = np.ones(len(y), bool)
    Z = z[np.ix_(ys, xs)]
    fig = go.Figure(go.Heatmap(
        z=Z, x=x[xs], y=y[ys], colorscale=plotly_cmap(cmap), zmin=zmin, zmax=zmax, zsmooth='best' if smooth else False,
        showscale=colorbar, colorbar=dict(title=dict(text=zlabel, side='right')),
        hovertemplate=f"{xlabel.split(' (')[0]}: %{{x:.3f}} {xunit}<br>{ylabel.split(' (')[0]}: %{{y:.3f}} {yunit}"
                      f"<br>{zlabel or 'z'}: %{{z:.4g}}<extra></extra>"))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel)
    if xr is not None:
        fig.update_xaxes(range=list(xr))
    if yr is not None:
        fig.update_yaxes(range=list(yr))
    return base_layout(fig, height=height, title=title, uirev=uirev, has_legend=False)


def df_map(df, xcol='time'):
    """(x, columns as floats, values (n_col × n_x)) of a DataFrame with an x column and one column per delay."""
    x = df[xcol].values.astype(float)
    cols = df.columns[1:].astype(float)
    return x, np.asarray(cols, float), df.drop(columns=xcol).values.T


def add_guides(fig, xmax, ymax, lines=DIAG_LINES, color='white'):
    """Dashed guide lines ν_τ = m·ν_t + b on a 2D frequency map."""
    for m, b in lines:
        xx = np.array([0.0, xmax])
        fig.add_trace(go.Scatter(x=xx, y=m * xx + b, mode='lines', line=dict(color=color, dash='dash', width=1),
                                 hoverinfo='skip', showlegend=False))
    return fig


def nearest_col(df, value):
    """Column label of df (after the first) whose float value is nearest to `value`."""
    vals = np.asarray(df.columns[1:].astype(float))
    return df.columns[1 + int(np.argmin(np.abs(vals - float(value))))]


def fmt_tau(v):
    return f"{float(v):g} ps"


def parse_list(text):
    vals = []
    for p in str(text).replace(';', ',').split(','):
        try:
            vals.append(float(p))
        except ValueError:
            pass
    return vals


def csv_download(container, label, df, file_name, key):
    container.download_button(label, data=df.to_csv(index=False), file_name=file_name, mime="text/csv",
                              key=key, width="stretch")


# ========================================================================================================= processing
def window_arg(name, alpha):
    return ('tukey', float(alpha)) if name == 'tukey' else name


def pow2_options(n_min=16, n_max=16384):
    return [2 ** k for k in range(int(np.log2(n_min)), int(np.log2(n_max)) + 1)]


def apply_view(scan, s):
    """Leaked background / pulse-A leak present or removed (THzExpNew.set_view), as in the settings."""
    want = (bool(s.get('view_background')) and scan.has_background, bool(s.get('view_leak')) and scan.has_leak)
    if (scan.view['background'], scan.view['leak']) != want:
        scan.set_view(background=want[0], leak=want[1])


def compute_nl(scan, s):
    """NL used by the analysis: the NL of the chosen view, minus the still background (the B2 window of the old
    GUIs) when its removal is on. Returns a dict: nl (DataFrame), still (DataFrame or None), profile, n, error."""
    apply_view(scan, s)
    out = {'nl': scan.NL.copy(), 'still': None, 'profile': None, 'n': 0, 'error': None}
    if s.get('still_bg_apply'):
        bg, n, prof = scan.still_background(s['still_t_min'], s['still_t_max'], s['still_tau_min'], s['still_tau_max'])
        if bg is None:
            out['error'] = "The still-background window holds no data (no delay or no probe time inside it): nothing removed."
        else:
            cols = out['nl'].columns[1:]
            out['nl'][cols] = scan.NL[cols].values - bg[cols].values
            out.update(still=bg, profile=prof, n=n)
    return out


def compute_windowed(nl, s):
    return window_2d(nl, t_window=window_arg(s['win_w_type'], s['win_tukey_alpha']),
                     flat_tau_start=float(s['win_flat_tau_start']), flat_tau_end=float(s['win_flat_tau_end']),
                     min_tau=float(s['win_min_tau']), max_tau=float(s['win_max_tau']),
                     min_time=float(s['win_min_time']), max_time=float(s['win_max_time']),
                     subtract_baseline=bool(s['win_sub_baseline']), t_base_min=float(s['win_t_base_min']),
                     t_base_max=float(s['win_t_base_max']))


def window_profiles(df, s):
    """The 1D windows along t and τ that window_2d multiplies (window_2d's own construction)."""
    ones = df.copy()
    ones[ones.columns[1:]] = 1.0
    w = compute_windowed(ones, dict(s, win_sub_baseline=False)).drop(columns='time').values
    return w.max(axis=1), w.max(axis=0)


def compute_fft2d(windowed, scan, s):
    """2D FFT of the windowed NL (compute_2d_fft, t = 0 and τ = 0 at the centre of the padded arrays)."""
    ft, f_t, f_tau = compute_2d_fft(windowed, window=None, t0_index=int(scan.t0_index), tau0_index=int(scan.tau0_index),
                                    Nt=int(s['fft2d_Nt']), Ntau=int(s['fft2d_Ntau']))
    return {'ft': ft, 'freq_t': f_t, 'freq_tau': f_tau}


def complex_fft_all(df, window, tmin=-np.inf, tmax=np.inf, pad=1):
    """1D FFT of every delay column: (frequencies, complex spectra (n_delays × n_f)), with the package's phase
    convention turned back into numpy's (spectrum = amp·exp(−i·phase))."""
    amp, ph = do_fft_all_taus(df, window=window, min_time=tmin, max_time=tmax, pad_power2=int(pad))
    return amp['freq'].values, (amp.iloc[:, 1:].values * np.exp(-1j * ph.iloc[:, 1:].values)).T


def static_pulse(scan):
    """The pulse that stays at the same probe time for every τ: B in the steady convention, A in the moving one."""
    return 'A' if getattr(scan, 'time_convention', 'steady') == 'moving' else 'B'


def pulse_spectrum(scan, ch, s):
    """Reference spectrum of pulse A or B for the normalization, on the rfft grid of the 2D FFT (probe window of
    Tab 4, padded to fft2d_Nt): the average over τ for the pulse that stays put, its trace at τ = 0 for the one
    that moves (averaging a moving pulse would wash out its phase)."""
    win = window_arg(s['win_w_type'], s['win_tukey_alpha'])
    df = getattr(scan, ch)
    pad = int(max(1, np.log2(int(s['fft2d_Nt']))))
    if ch != static_pulse(scan):
        df = df[['time', df.columns[1 + int(scan.tau0_index)]]]
    f, Z = complex_fft_all(df, win, float(s['win_min_time']), float(s['win_max_time']), pad)
    return f, Z.mean(axis=0)


def spectrum_on_axis(f_r, spec, freq_t):
    """A one-sided spectrum on the two-sided probe-frequency axis (complex conjugate at negative frequencies)."""
    re = np.interp(np.abs(freq_t), f_r, np.real(spec), left=np.nan, right=np.nan)
    im = np.interp(np.abs(freq_t), f_r, np.imag(spec), left=np.nan, right=np.nan)
    return re + 1j * im * np.where(freq_t < 0, -1.0, 1.0)


def normalize(z, method, spectra, freq, floor_pct=2.0, axis=-1):
    """Normalizes complex spectra along the probe-frequency axis `axis`: 'X-pulse FFT' divides by the pulse spectrum
    (times 2, as the legacy GUIs: 2·Z·P*/|P|²), blanking where |P| is below floor_pct % of its maximum; 'X-pulse
    power' divides by Σ|P|. spectra = {'A': (f_rfft, P), 'B': (f_rfft, P)}."""
    if method in (None, 'None'):
        return z
    ch = 'A' if method.startswith('A') else 'B'
    if ch not in spectra or spectra[ch] is None:
        return z
    f_r, P = spectra[ch]
    if 'power' in method:
        return z / np.sum(np.abs(P))
    Pa = spectrum_on_axis(f_r, P, freq)
    with np.errstate(divide='ignore', invalid='ignore'):
        ok = np.abs(Pa) >= floor_pct / 100.0 * np.nanmax(np.abs(Pa))
        n = np.where(ok, 2.0 / Pa, np.nan)
    shape = [1] * np.ndim(z)
    shape[axis] = -1
    return z * n.reshape(shape)


def gaussian_mask(freq_t, freq_tau, ct, ctau, fwt, fwtau):
    """The Gaussian filter of apply_2d_gaussian_filter (plus its mirror at (−ν_t, −ν_τ))."""
    Ft, Ftau = np.meshgrid(freq_t, freq_tau)
    st_, stau = max(fwt, 1e-9) / tf.FWHM_GAUSS, max(fwtau, 1e-9) / tf.FWHM_GAUSS
    G = np.exp(-0.5 * ((Ft - ct) ** 2 / st_ ** 2 + (Ftau - ctau) ** 2 / stau ** 2))
    return G + np.exp(-0.5 * ((Ft + ct) ** 2 / st_ ** 2 + (Ftau + ctau) ** 2 / stau ** 2))


def compute_filtered(F, windowed, scan, s):
    """apply_2d_gaussian_filter on the 2D FFT F: the filtered NL in the time domain (DataFrame like the NL)."""
    ns = types.SimpleNamespace(ft_data=F['ft'], freq_t=F['freq_t'], freq_tau=F['freq_tau'], windowed=windowed,
                               t0_index=int(scan.t0_index), tau0_index=int(scan.tau0_index))
    return apply_2d_gaussian_filter(ns, float(s['gauss_center_t']), float(s['gauss_center_tau']),
                                    max(float(s['gauss_fwhm_t']), 1e-6), max(float(s['gauss_fwhm_tau']), 1e-6))


def filtered_tf(filtered, scan, s):
    """Time-frequency map of the filtered NL (FFT along t with the filter tab's window) and the pulse spectra on the
    same grid (for its normalization)."""
    win = window_arg(s['t7_fft_win'], s.get('t7_tukey_alpha', 0.5))
    f, Z = complex_fft_all(filtered, win, float(s['t7_fft_min_t']), float(s['t7_fft_max_t']), int(s['t7_fft_pad']))
    spectra = {}
    for ch in ('A', 'B'):
        df = getattr(scan, ch)
        if ch != static_pulse(scan):
            df = df[['time', df.columns[1 + int(scan.tau0_index)]]]
        fp, P = complex_fft_all(df, win, float(s['t7_fft_min_t']), float(s['t7_fft_max_t']), int(s['t7_fft_pad']))
        spectra[ch] = (fp, P.mean(axis=0))
    return f, Z, spectra


def envelope_vs_tau(df, tmin=-np.inf, tmax=np.inf, how='Envelope peak'):
    """Per delay: the peak of the Hilbert envelope, or the RMS, of the trace within tmin ≤ t ≤ tmax."""
    t, taus, Z = df_map(df)
    m = (t >= tmin) & (t <= tmax)
    if m.sum() < 2:
        m = np.ones(len(t), bool)
    Z = Z[:, m]
    if how == 'RMS':
        return taus, np.sqrt(np.mean(Z ** 2, axis=1))
    return taus, np.max(np.abs(hilbert(Z, axis=1)), axis=1)


# ---------------------------------------------------------------------------------------------------------- cuts
LINE_TYPES = ['ν_τ = m·ν_t + b', 'ν_t = c (vertical)']
CUT_X = ['Probe frequency ν_t', 'Excitation frequency ν_τ']


def line_points(line, freq_t, freq_tau, t_range, n=600):
    """(ν_t, ν_τ) points of a line inside the map: line = {'type', 'm', 'b', 'c'}."""
    lo_t, hi_t = max(t_range[0], freq_t.min()), min(t_range[1], freq_t.max())
    if line['type'].startswith('ν_t'):
        vtau = np.linspace(freq_tau.min(), freq_tau.max(), n)
        return np.full(n, float(line['c'])), vtau
    vt = np.linspace(lo_t, hi_t, n)
    vtau = float(line['m']) * vt + float(line['b'])
    m = (vtau >= freq_tau.min()) & (vtau <= freq_tau.max())
    return vt[m], vtau[m]


def sample_map(Z, freq_t, freq_tau, pts_t, pts_tau):
    """Complex Z (n_tau × n_t) interpolated at the points (bilinear)."""
    pts = np.column_stack([pts_tau, pts_t])
    ir = RegularGridInterpolator((freq_tau, freq_t), np.real(Z), bounds_error=False, fill_value=np.nan)
    ii = RegularGridInterpolator((freq_tau, freq_t), np.imag(Z), bounds_error=False, fill_value=np.nan)
    return ir(pts) + 1j * ii(pts)


def line_cut(Z, freq_t, freq_tau, line, x_axis, t_range):
    """A cut along a line: (x along the chosen axis, complex values). For a vertical line the x axis is ν_τ."""
    vt, vtau = line_points(line, freq_t, freq_tau, t_range)
    if len(vt) == 0:
        return np.array([]), np.array([])
    z = sample_map(Z, freq_t, freq_tau, vt, vtau)
    x = vtau if (line['type'].startswith('ν_t') or x_axis == CUT_X[1]) else vt
    return x, z


def band_value(x, y, centre, width, method):
    """One number from a curve: at the centre, or the max / min / mean / integral within centre ± width/2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) == 0:
        return np.nan
    m = np.abs(x - centre) <= width / 2
    if method == 'Value at centre' or m.sum() == 0:
        return float(np.interp(centre, x[np.argsort(x)], y[np.argsort(x)]))
    xs, ys = x[m], y[m]
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    return {'Maximum': float(np.max(ys)), 'Minimum': float(np.min(ys)), 'Mean': float(np.mean(ys)),
            'Integral': float(np.trapezoid(ys, xs)) if len(xs) > 1 else float(ys[0])}[method]


BAND_METHODS = ['Value at centre', 'Maximum', 'Minimum', 'Mean', 'Integral']


# ========================================================================================================= fit panels
def _peak_result_df(res, xunit=''):
    rows = []
    for r in res['table']:
        row = {'Peak': r['peak'], f'Centre ({xunit})': r['centre'], '± centre': r['centre_err'],
               f'FWHM ({xunit})': r['fwhm'], '± FWHM': r['fwhm_err'], 'Amplitude': r['amplitude'],
               '± amplitude': r['amplitude_err'], 'Area': r['area'], '± area': r['area_err']}
        if 'eta' in r:
            row['η'], row['± η'] = r['eta'], r['eta_err']
        rows.append(row)
    return pd.DataFrame(rows)


def peak_settings(key):
    """The peak-fit settings of a panel (shape, peaks, baseline, sign, range, automatic or table starting values)."""
    return {k: ss.get(f'{key}_{k}') for k in ('shape', 'n', 'baseline', 'sign', 'xmin', 'xmax', 'auto', 'weight')}


def peak_fit_panel(key, x, y, xlabel, ylabel, err=None, title=None, height=470, x_default=None, defaults=None):
    """Live fit of a sum of peaks to (x, y), with its controls: line shape, number of peaks, baseline, peak sign,
    fit range, automatic or entered starting values / bounds / fixed parameters. Draws the data, the starting curve,
    the fit with its components and residuals, and the table of centres, FWHM, amplitudes and areas.
    Returns the fit result (twodim_fits.fit_peaks) or None."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        st.info("Not enough data points to fit.")
        return None
    x_lo, x_hi = float(np.nanmin(x[ok])), float(np.nanmax(x[ok]))
    d = {'shape': 'Lorentzian', 'n': 1, 'baseline': 'Constant', 'sign': 'Positive', 'auto': True, 'live': True,
         'weight': False, 'xmin': x_lo if x_default is None else x_default[0],
         'xmax': x_hi if x_default is None else x_default[1]}
    d.update(defaults or {})
    for k, v in d.items():
        if f'{key}_{k}' not in ss:
            put(f'{key}_{k}', v)
    c = st.columns([1.2, 0.8, 1, 1, 1, 1, 1.1])
    W(c[0].selectbox, "Line shape", tf.LINESHAPES, key=f'{key}_shape')
    W(c[1].number_input, "Peaks", min_value=1, max_value=6, step=1, key=f'{key}_n')
    W(c[2].selectbox, "Baseline", list(tf.BASELINES), key=f'{key}_baseline')
    W(c[3].selectbox, "Peak sign", tf.PEAK_SIGNS, key=f'{key}_sign',
      help="Positive for amplitude spectra; Negative for dips (e.g. a negative real part); Either lets each "
           "amplitude take any sign.")
    W(c[4].number_input, "Fit from", step=0.05, key=f'{key}_xmin', format="%.3f")
    W(c[5].number_input, "Fit to", step=0.05, key=f'{key}_xmax', format="%.3f")
    with c[6]:
        W(st.toggle, "Live fit", key=f'{key}_live', help="Fits again whenever the data or the settings change.")
        W(st.toggle, "Auto start", key=f'{key}_auto',
          help="Starting values and bounds guessed from the data (most prominent peaks and their half widths). "
               "Switch off to edit them, fix parameters, or start from the last fit.")
    shape, n, base, sign = ss[f'{key}_shape'], int(ss[f'{key}_n']), ss[f'{key}_baseline'], ss[f'{key}_sign']
    lo, hi = sorted((float(ss[f'{key}_xmin']), float(ss[f'{key}_xmax'])))
    m = ok & (x >= lo) & (x <= hi)
    names = tf.peak_param_names(shape, n, base)
    if m.sum() < len(names) + 2:
        st.warning(f"Only {int(m.sum())} points in the fit range: widen it or use fewer peaks.")
        return None
    xs, ys = x[m], y[m]
    es = np.asarray(err, float)[m] if err is not None else None
    try:
        g0, glb, gub, _ = tf.guess_peaks(xs, ys, shape, n, base, sign)
    except ValueError as e:
        st.warning(str(e))
        return None

    # Starting values: automatic, or the editable table (seeded with the automatic ones)
    tkey = f'{key}_table'
    if ss[f'{key}_auto']:
        p0, lb, ub, fixed = g0, glb, gub, np.zeros(len(names), bool)
    else:
        table = ss.get(tkey)
        if not table or [r['key'] for r in table] != names:
            table = [{'key': nm, 'Parameter': nm.replace('_', ' '), 'Initial': float(v), 'Min': float(a), 'Max': float(b),
                      'Fixed': False} for nm, v, a, b in zip(names, g0, glb, gub)]
            ss[tkey] = table
            ss[f'{key}_ver'] = ss.get(f'{key}_ver', 0) + 1
        with st.expander("Starting values, bounds and fixed parameters", expanded=True):
            ed = st.data_editor(pd.DataFrame(table), key=f"{key}_editor_{ss.get(f'{key}_ver', 0)}", hide_index=True,
                                width="stretch", disabled=['key', 'Parameter'],
                                column_order=['Parameter', 'Initial', 'Min', 'Max', 'Fixed'],
                                column_config={k: st.column_config.NumberColumn(format="%.5g") for k in ('Initial', 'Min', 'Max')})
            live_table = ed.to_dict('records')
            b1, b2, _ = st.columns([1, 1, 2])
            if b1.button("↺ Guess again from the data", key=f'{key}_reguess', width="stretch"):
                ss[tkey] = None
                rerun_with()
            last = ss.get(f'{key}_last')
            if b2.button("Last fit → starting values", key=f'{key}_tostart', width="stretch",
                         disabled=last is None or list(last.get('names', [])) != names):
                new = [dict(r) for r in live_table]
                for r, v in zip(new, last['params']):
                    r['Initial'] = float(v)
                    r['Min'], r['Max'] = min(r['Min'], float(v)), max(r['Max'], float(v))
                ss[tkey] = new
                ss[f'{key}_ver'] = ss.get(f'{key}_ver', 0) + 1
                rerun_with()
        table = live_table
        p0 = np.array([float(r['Initial']) for r in table])
        lb = np.array([float(r['Min']) for r in table])
        ub = np.array([float(r['Max']) for r in table])
        fixed = np.array([bool(r['Fixed']) for r in table])
        bad = (lb >= ub) | (p0 < lb) | (p0 > ub)
        if np.any(bad):
            st.error("Each starting value must lie between its bounds (Min < Max): "
                     + ", ".join(nm for nm, b in zip(names, bad) if b))
            return None

    sig = [arr_hash(xs, ys), shape, n, base, sign, lo, hi, p0.tolist(), lb.tolist(), ub.tolist(), fixed.tolist()]
    res = None
    if ss[f'{key}_live']:
        res, e = memo(f'fit_{key}', sig, lambda: tf.fit_peaks(xs, ys, shape, n, base, p0, lb, ub, fixed, es, sign))
        if e:
            st.warning(f"Fit failed: {e}")
    else:
        if st.button("▶ Fit", key=f'{key}_go', type="primary"):
            try:
                ss[f'{key}_manual'] = (json.dumps(sig, default=str),
                                       tf.fit_peaks(xs, ys, shape, n, base, p0, lb, ub, fixed, es, sign))
            except Exception as e:      # noqa: BLE001
                st.warning(f"Fit failed: {e}")
        man = ss.get(f'{key}_manual')
        if man is not None:
            res = man[1]
            if man[0] != json.dumps(sig, default=str):
                st.caption("⚠️ Data or settings changed since this fit: press ▶ Fit again.")
    if res is not None:
        ss[f'{key}_last'] = {'names': names, 'params': [float(v) for v in res['params']]}
        if not res['success']:
            st.warning(f"The fit did not converge: {res['message']}")

    # Plot
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.04)
    add_trace_err(fig, x[ok], y[ok], err[ok] if err is not None else None, "data", COLORS['data'], 1, 1,
                  mode='lines+markers', marker_size=4)
    xf = np.linspace(lo, hi, 600)
    x_ref = 0.5 * (lo + hi)
    fig.add_trace(go.Scatter(x=xf, y=tf.multi_peak(xf, p0, shape, n, base, x_ref), mode='lines', name='start',
                             line=dict(color=COLORS['init'], dash='dot', width=1.5)), row=1, col=1)
    if res is not None:
        fig.add_trace(go.Scatter(x=xf, y=res['curve'](xf), mode='lines', name=f"fit (R² = {res['r2']:.4f})",
                                 line=dict(color=COLORS['fit'], dash='dash', width=2.2)), row=1, col=1)
        if n > 1 or base != 'None':
            bl = res['curve'](xf) - np.sum(res['components'](xf), axis=0)
            for i, comp in enumerate(res['components'](xf)):
                fig.add_trace(go.Scatter(x=xf, y=comp + bl, mode='lines', name=f'peak {i + 1}',
                                         line=dict(color=PEAK_COLORS[i % len(PEAK_COLORS)], width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=ys - res['curve'](xs), mode='markers', name='residual', showlegend=False,
                                 marker=dict(color=COLORS['data'], size=4)), row=2, col=1)
        fig.add_hline(y=0, line=dict(color='gray', width=1, dash='dot'), row=2, col=1)
    fig.add_vrect(x0=lo, x1=hi, fillcolor='gray', opacity=0.07, line_width=0, row=1, col=1)
    fig.update_xaxes(title_text=xlabel, row=2, col=1)
    fig.update_yaxes(title_text=ylabel, row=1, col=1)
    fig.update_yaxes(title_text="residual", row=2, col=1)
    st.plotly_chart(base_layout(fig, height=height, title=title, uirev=f'{key}_plot'), width="stretch", key=f'{key}_chart')
    if res is not None:
        unit = xlabel.split('(')[-1].rstrip(')') if '(' in xlabel else ''
        df = _peak_result_df(res, unit)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="%.4g") for c_ in df.columns if c_ != 'Peak'})
        extra = []
        if base != 'None':
            nb = len(names) - len(tf.BASELINES[base])
            extra.append("baseline " + ", ".join(f"{nm} = {v:.4g}" for nm, v in zip(names[nb:], res['params'][nb:])))
        st.caption(f"R² = {res['r2']:.5f} · reduced χ² = {res['chi2_red']:.4g} · {res['n_points']} points"
                   + (" · " + "; ".join(extra) if extra else "") + ". Errors: 1σ from the covariance of the fit.")
        csv_download(st, "📥 Fit results (CSV)", df, f"peak_fit_{key}.csv", key=f'{key}_dl')
        res['fig'] = fig
    return res


def decay_fit_panel(key, x, y, xlabel, ylabel, err=None, title=None, height=430, defaults=None, show_plot=True):
    """Live fit of a decay (mono-/bi-exponential, stretched exponential, damped oscillation) from τ_s on. Draws the
    data and the fit (linear or log delay axis) and the table of parameters, with the linewidth Γ = 1/(πτ)
    equivalent to each decay time. Returns the fit result (twodim_fits.fit_decay) or None."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        st.info("Not enough data points to fit.")
        return None
    d = {'model': 'Mono-exponential', 'auto_start': True, 'start': float(x[ok][np.argmax(np.abs(y[ok]))]),
         'end': float(np.nanmax(x[ok])), 'fix_c': False, 'live': True, 'logx': False, 'weight': False}
    d.update(defaults or {})
    for k, v in d.items():
        if f'{key}_{k}' not in ss:
            put(f'{key}_{k}', v)
    c = st.columns([1.4, 1, 1, 1, 1.1, 1.1])
    W(c[0].selectbox, "Model", list(tf.DECAY_MODELS), key=f'{key}_model',
      help="\n\n".join(f"{k}: {v}" for k, v in tf.DECAY_FORMULAS.items()))
    W(c[1].checkbox, "τ_s at the extremum", key=f'{key}_auto_start',
      help="The fit starts at the delay of the largest |y|.")
    start_auto = float(x[ok][np.argmax(np.abs(y[ok]))])
    if ss[f'{key}_auto_start']:
        put(f'{key}_start', start_auto)
    W(c[2].number_input, "τ_s (ps)", step=0.1, key=f'{key}_start', format="%.3f", disabled=ss[f'{key}_auto_start'])
    W(c[3].number_input, "τ_end (ps)", step=0.5, key=f'{key}_end', format="%.3f")
    with c[4]:
        W(st.checkbox, "Offset C = 0", key=f'{key}_fix_c')
        W(st.checkbox, "Log delay axis", key=f'{key}_logx')
    with c[5]:
        W(st.toggle, "Live fit", key=f'{key}_live')
        if err is not None:
            W(st.checkbox, "Weight by errors", key=f'{key}_weight')
    model = ss[f'{key}_model']
    start, end = float(ss[f'{key}_start']), float(ss[f'{key}_end'])
    sig = [arr_hash(x, y, err if err is not None else 0), model, start, end, bool(ss[f'{key}_fix_c']),
           bool(ss.get(f'{key}_weight'))]
    sig_e = err if (err is not None and ss.get(f'{key}_weight')) else None
    fit = lambda: tf.fit_decay(x, y, model, start, end, sigma=sig_e, fix_offset=bool(ss[f'{key}_fix_c']))
    res = None
    if ss[f'{key}_live']:
        res, e = memo(f'decay_{key}', sig, fit)
        if e:
            st.warning(f"Fit failed: {e}")
    else:
        if st.button("▶ Fit", key=f'{key}_go', type="primary"):
            try:
                ss[f'{key}_manual'] = (json.dumps(sig, default=str), fit())
            except Exception as e:      # noqa: BLE001
                st.warning(f"Fit failed: {e}")
        man = ss.get(f'{key}_manual')
        if man is not None:
            res = man[1]
            if man[0] != json.dumps(sig, default=str):
                st.caption("⚠️ Data or settings changed since this fit: press ▶ Fit again.")
    fig = go.Figure()
    logx = bool(ss[f'{key}_logx'])
    pm = ok & (x > 0) if logx else ok
    fig.add_trace(go.Scatter(x=x[pm], y=y[pm], mode='lines+markers', name='data', marker=dict(size=5, color=COLORS['data']),
                             line=dict(color=COLORS['data'], width=1.2),
                             error_y=dict(type='data', array=np.asarray(err, float)[pm], visible=True, thickness=1)
                             if err is not None else None))
    if res is not None:
        xc = np.linspace(res['start'], res['end'], 600)
        if logx:
            xc = np.unique(np.concatenate([xc, np.geomspace(max(res['start'], 1e-3), max(res['end'], 2e-3), 300)]))
            xc = xc[(xc > 0) & (xc >= res['start'])]
        fig.add_trace(go.Scatter(x=xc, y=res['curve'](xc), mode='lines', name=f"fit (R² = {res['r2']:.4f})",
                                 line=dict(color=COLORS['fit'], dash='dash', width=2.2)))
        fig.add_vline(x=res['start'], line=dict(color='gray', dash='dot', width=1))
        if not res['success']:
            st.warning(f"The fit did not converge: {res['message']}")
    fig.add_hline(y=0, line=dict(color='gray', dash='dot', width=1))
    fig.update_xaxes(title_text=xlabel, type='log' if logx else 'linear')
    fig.update_yaxes(title_text=ylabel)
    base_layout(fig, height=height, title=title, uirev=f'{key}_plot')
    if show_plot:
        st.plotly_chart(fig, width="stretch", key=f'{key}_chart')
    if res is not None:
        df = decay_result_df(res)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="%.4g") for c_ in ('Value', '±')})
        st.caption(f"{tf.DECAY_FORMULAS[model]}, fitted for {res['start']:g} ≤ τ ≤ {res['end']:g} ps. "
                   f"R² = {res['r2']:.5f}. Γ = 1/(πτ) is the Lorentzian FWHM of a field (amplitude) decaying as "
                   "exp(−t/τ); for an intensity-like quantity use 1/(2πτ).")
        csv_download(st, "📥 Fit results (CSV)", df, f"decay_fit_{key}.csv", key=f'{key}_dl')
        res['fig'] = fig
    return res


def decay_result_df(res):
    rows = [{'Parameter': nm + (f" ({tf.DECAY_UNITS.get(nm)})" if tf.DECAY_UNITS.get(nm) else ''), 'Value': v,
             '±': e} for nm, v, e in zip(res['names'], res['params'], res['errors'])]
    for nm, (g, ge) in res['linewidths'].items():
        rows.append({'Parameter': f"Γ = 1/(π·{nm}) (THz)", 'Value': g, '±': ge})
    return pd.DataFrame(rows)


def trend_fit_panel(key, x, y, err, xlabel, ylabel, mode='Other', title=None, height=420, polar=False):
    """Fit of a trend y(x) (e.g. a fit parameter against temperature, field or angle) with the models of the mode.
    Returns the result or None."""
    models = ['None'] + tf.MODE_TRENDS.get(mode, list(tf.TREND_MODELS))
    if f'{key}_model' not in ss or ss[f'{key}_model'] not in models:
        put(f'{key}_model', 'None')
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        st.info("No values to plot.")
        return None
    if f'{key}_xmin' not in ss:
        put(f'{key}_xmin', float(np.nanmin(x[ok])))
        put(f'{key}_xmax', float(np.nanmax(x[ok])))
    c = st.columns([2, 1, 1, 1])
    W(c[0].selectbox, "Trend model", models, key=f'{key}_model',
      help="\n\n".join(f"{k}: {tf.TREND_MODELS[k]['formula']}" for k in models[1:]))
    W(c[1].number_input, "Fit from", key=f'{key}_xmin', format="%.4g")
    W(c[2].number_input, "Fit to", key=f'{key}_xmax', format="%.4g")
    has_err = err is not None and np.any(np.isfinite(err) & (np.asarray(err, float) > 0))
    if has_err:
        if f'{key}_weight' not in ss:
            put(f'{key}_weight', True)
        W(c[3].checkbox, "Weight by errors", key=f'{key}_weight')
    res = None
    model = ss[f'{key}_model']
    if model != 'None':
        lo, hi = sorted((float(ss[f'{key}_xmin']), float(ss[f'{key}_xmax'])))
        m = ok & (x >= lo) & (x <= hi)
        sig_e = np.asarray(err, float)[m] if (has_err and ss.get(f'{key}_weight')) else None
        res, e = memo(f'trend_{key}', [arr_hash(x[m], y[m], sig_e if sig_e is not None else 0), model],
                      lambda: tf.fit_trend(x[m], y[m], model, sigma=sig_e))
        if e:
            st.warning(f"Trend fit failed: {e}")
    if polar:
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=y[ok], theta=x[ok], mode='markers+lines', name='data',
                                      marker=dict(size=8, color=COLORS['data'])))
        if res is not None:
            xc = np.linspace(0, 360, 721)
            fig.add_trace(go.Scatterpolar(r=res['curve'](xc), theta=xc, mode='lines', name='fit',
                                          line=dict(color=COLORS['fit'], dash='dash')))
        base_layout(fig, height=height + 60, title=title, uirev=f'{key}_plot')
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x[ok], y=y[ok], mode='markers+lines', name='data', line=dict(color='gray', dash='dot'),
                                 marker=dict(size=9, color=COLORS['data']),
                                 error_y=dict(type='data', array=np.asarray(err, float)[ok], visible=True) if has_err else None))
        if res is not None:
            lo_, hi_ = float(np.nanmin(x[ok])), float(np.nanmax(x[ok]))
            xc = np.linspace(lo_ - 0.02 * (hi_ - lo_), hi_ + 0.02 * (hi_ - lo_), 600)
            fig.add_trace(go.Scatter(x=xc, y=res['curve'](xc), mode='lines', name=f"{model} fit (R² = {res['r2']:.4f})",
                                     line=dict(color=COLORS['fit'], dash='dash', width=2)))
        fig.update_xaxes(title_text=xlabel)
        fig.update_yaxes(title_text=ylabel)
        base_layout(fig, height=height, title=title, uirev=f'{key}_plot')
    st.plotly_chart(fig, width="stretch", key=f'{key}_chart')
    if res is not None:
        df = pd.DataFrame({'Parameter': res['names'], 'Value': res['params'], '±': res['errors']})
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="%.5g") for c_ in ('Value', '±')})
        st.caption(f"{res['formula']}. R² = {res['r2']:.5f}, reduced χ² = {res['chi2_red']:.4g}.")
        res['fig'] = fig
    return res


# ============================================================================================================ report
def register_fig(name, fig):
    """Keeps the figures drawn in this run for the report tab (it is drawn last)."""
    if fig is not None:
        ss.setdefault('_report_figs', {})[name] = fig


def figures_pdf(figs, title, lines):
    """PDF (bytes) with a title page and one figure per page (needs kaleido). Works with PyFPDF 1.7 and fpdf2."""
    import tempfile
    import warnings
    from fpdf import FPDF

    def latin(txt):
        return str(txt).encode('latin-1', 'replace').decode('latin-1')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        pdf = FPDF()
        pdf.set_auto_page_break(True, 15)
        pdf.add_page()
        pdf.set_font("Helvetica", 'B', 16)
        pdf.cell(0, 10, latin(title), 0, 1, 'C')
        pdf.set_font("Helvetica", '', 10)
        for ln in lines:
            pdf.multi_cell(0, 6, latin(ln))
        with tempfile.TemporaryDirectory() as tmp:
            for i, (name, fig) in enumerate(figs.items()):
                path = os.path.join(tmp, f"f{i}.png")
                f2 = go.Figure(fig)
                f2.update_layout(template="plotly_white", width=1100, height=max(int(fig.layout.height or 500), 400))
                f2.write_image(path, scale=2)
                pdf.add_page()
                pdf.set_font("Helvetica", 'B', 13)
                pdf.cell(0, 10, latin(name), 0, 1)
                pdf.image(path, x=10, y=25, w=190)
            out = pdf.output(dest='S')
    return out.encode('latin-1') if isinstance(out, str) else bytes(out)


def figures_html(figs, title, lines):
    """Self-contained interactive HTML report (no extra packages needed)."""
    parts = [f"<html><head><meta charset='utf-8'><title>{title}</title></head><body style='font-family:sans-serif'>",
             f"<h1>{title}</h1>"] + [f"<p>{ln}</p>" for ln in lines]
    for i, (name, fig) in enumerate(figs.items()):
        parts.append(f"<h2>{name}</h2>")
        parts.append(fig.to_html(full_html=False, include_plotlyjs='cdn' if i == 0 else False))
    parts.append("</body></html>")
    return "\n".join(parts)
