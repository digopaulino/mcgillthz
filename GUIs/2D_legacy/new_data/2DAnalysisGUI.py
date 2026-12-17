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
from scipy.interpolate import RegularGridInterpolator
from fpdf import FPDF
from datetime import datetime

# --- DYNAMIC PATH RESOLUTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))  # GUIs/2D_legacy/<folder>/ -> repository root
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# --- IMPORT USER PACKAGE ---
try:
    from mcgillthz.twodim_analysis import THzExp, window_2d, apply_2d_gaussian_filter
    from mcgillthz.thz2d_import import load_thz2d_scan, thz2d_base, load_reference_scan, is_thz2d_block
    from mcgillthz.fft_utils import do_fft_all_taus, do_fft
    from mcgillthz.tds_analysis import get_T_tds
except ImportError as e:
    st.error(f"Import Error: {e}\nEnsure your folder structure matches: parent/mcgillthz/ and parent/GUIs/")
    st.stop()

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="2D THz Analysis (new acquisition)", layout="wide")
st.title("2D THz Spectroscopy Analysis (Interactive) · data from the new acquisition program")

# --- INITIALIZE PARAMETER STATES ---
# How the scan files are read (also used by the batch / temperature / field GUIs through analysis_config.json)
LOADING_KEYS = ['zero_reference', 'time_convention']
LEGACY_KEYS = ['tau_sign', 'bg_removed', 'add_leak_back']        # in older configs; no longer used
# Parameters in the t / tau coordinates (or their frequencies) of one time convention: a config saved with the
# other convention does not set them
# (the Tab 1 plot range, Min / Max t, is the same in both: the lab probe-time range by default)
CONVENTION_KEYS = ['fft_min_time', 'fft_max_time', 'win_min_time', 'win_max_time',
                   'win_flat_tau_start', 'win_flat_tau_end', 'win_min_tau', 'win_max_tau',
                   'win_t_base_min', 'win_t_base_max', 'gauss_center_t', 'gauss_center_tau',
                   't7_fft_min_t', 't7_fft_max_t']

# Still-background removal (Tab 2, as the B2 window of the old GUIs), in the lab frame
STILL_KEYS = ['still_bg_apply', 'still_t_min', 'still_t_max', 'still_tau_min', 'still_tau_max']

ANALYSIS_KEYS = LOADING_KEYS + STILL_KEYS + [
    'fft_window_type', 'fft_min_time', 'fft_max_time', 'fft_pad_p2',
    'win_w_type', 'win_tukey_alpha', 'win_min_time', 'win_max_time',
    'win_flat_tau_start', 'win_flat_tau_end', 'win_min_tau', 'win_max_tau',
    'win_sub_baseline', 'win_t_base_min', 'win_t_base_max',
    'fft2d_Nt', 'fft2d_Ntau',
    'gauss_center_t', 'gauss_center_tau', 'gauss_fwhm_t', 'gauss_fwhm_tau',
    't7_fft_win', 't7_fft_min_t', 't7_fft_max_t', 't7_fft_pad'
]

PLOTTING_KEYS = [
    't1_min_t', 't1_max_t', 't1_vmax',
    'tab2_nl_multiplier',
    't5_x_max', 't5_y_max', 't5_vmin', 't5_vmax', 't5_autoscale'
]

KEYS_TO_SAVE = ANALYSIS_KEYS + PLOTTING_KEYS

def get_formatted_config_dict(state):
    config_data = {k: state[k] for k in ANALYSIS_KEYS if k in state}
    plotting_data = {k: state[k] for k in PLOTTING_KEYS if k in state}
    if plotting_data:
        config_data['plotting'] = plotting_data
    return config_data

static_defaults = {
    'zero_reference': 'AB max',
    'time_convention': 'steady',
    't1_min_t': -9.0,
    't1_max_t': 10.0,
    't1_vmax': 0.1,
    'tab2_nl_multiplier': 1.0,
    'fft_window_type': 'hann',
    'fft_min_time': -6.0,
    'fft_max_time': 6.0,
    'fft_pad_p2': 1,
    't5_x_max': 3.0,
    't5_y_max': 2.0,
    't5_vmin': 0.0,
    't5_vmax': 1.0,
    't5_autoscale': True,
    'win_w_type': 'tukey',
    'win_tukey_alpha': 0.5,
    'win_min_time': -9.0,
    'win_max_time': 10.0,
    'win_flat_tau_start': -0.5,
    'win_flat_tau_end': 1.5,
    'win_min_tau': -1.5,
    'win_max_tau': 2.5,
    'win_sub_baseline': False,
    'win_t_base_min': -2.0,
    'win_t_base_max': -1.0,
    'fft2d_Nt': 1024,
    'fft2d_Ntau': 128,
    'gauss_center_t': 0.0, 'gauss_center_tau': 0.0, 'gauss_fwhm_t': 3.0, 'gauss_fwhm_tau': 3.0,
    't7_fft_win': 'hann', 't7_fft_min_t': -6.0, 't7_fft_max_t': 6.0, 't7_fft_pad': 1,
    'still_bg_apply': False, 'still_t_min': 8.0, 'still_t_max': 10.0, 'still_tau_min': 4.0, 'still_tau_max': 5.0,
}

for k, v in static_defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if 'scan' not in st.session_state: st.session_state.scan = None
if 'bg_file_override' not in st.session_state: st.session_state.bg_file_override = None
if 'base_name' not in st.session_state: st.session_state.base_name = ""
if 'fft_A' not in st.session_state: st.session_state.fft_A = None
if 'fft_B' not in st.session_state: st.session_state.fft_B = None

# Reference Scan States
if 'ref_scan' not in st.session_state: st.session_state.ref_scan = None
if 'ref_base_name' not in st.session_state: st.session_state.ref_base_name = ""
if 'fft_ref_A' not in st.session_state: st.session_state.fft_ref_A = None
if 'fft_ref_B' not in st.session_state: st.session_state.fft_ref_B = None

if 'cs_lines' not in st.session_state: st.session_state.cs_lines =[]
if 't7_cs_taus' not in st.session_state: st.session_state.t7_cs_taus =[]
if 't7_cs_vts' not in st.session_state: st.session_state.t7_cs_vts =[]
if 't1_fig' not in st.session_state: st.session_state.t1_fig = None

# --- HELPER FUNCTIONS ---
def still_defaults(scan):
    """The still-background window by default: the last 2 ps of the lab probe time and the last ps of tau."""
    t_lo, t_hi = scan.lab_time_range
    tau_lo, tau_hi = scan.lab_tau_range
    return {'still_t_min': max(t_lo, t_hi - 2.0), 'still_t_max': t_hi,
            'still_tau_min': max(tau_lo, tau_hi - 1.0), 'still_tau_max': tau_hi}


def update_no_bg(scan):
    """scan.no_bg (the NL the following tabs use): the NL of the current view, minus the still background when
    its removal is on. Returns False if it is on but its window holds no data (then nothing is removed)."""
    ss = st.session_state
    scan.still_bg_df, scan.still_profile, scan.still_n_taus, scan.still_settings = None, None, 0, None
    scan.no_bg = scan.NL.copy()
    scan.metadata['still background'] = 'not removed'
    if not ss.get('still_bg_apply'):
        return True
    win = tuple(float(ss[k]) for k in ['still_t_min', 'still_t_max', 'still_tau_min', 'still_tau_max'])
    bg, n, profile = scan.still_background(*win)
    if bg is None:
        return False
    cols = scan.no_bg.columns[1:]
    scan.no_bg[cols] = scan.NL[cols].values - bg[cols].values
    scan.still_bg_df, scan.still_profile, scan.still_n_taus, scan.still_settings = bg, profile, n, win
    scan.metadata['still background'] = (f"removed: average over {n} delays of lab probe time {win[0]:g} to {win[1]:g} ps, "
                                         f"tau (steady convention) {win[2]:g} to {win[3]:g} ps")
    return True


def reset_downstream(scan):
    """Forget everything computed from scan.no_bg (windowing, FFTs, filters) and the Tab 1 grid."""
    for attr in ['windowed', 'filtered_df', 'filtered_tf_df', 'ft_1d_df']:
        if hasattr(scan, attr):
            delattr(scan, attr)
    scan.ft_data = None
    for k in ['fft_A', 'fft_B', 'fft_AB', 'fft_NL']:
        st.session_state[k] = None
    st.session_state.t1_fig = None


def select_file(title="Select a 2D Data File", filetypes=(("CSV Files", "*.csv"),)):
    filetypes = list(filetypes) + [("All Files", "*.*")]
    script = f"""
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.attributes('-topmost', True)
root.withdraw()
file_path = filedialog.askopenfilename(
    title="{title}",
    filetypes={filetypes!r}
)
print(file_path)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    return result.stdout.strip()

def get_plotly_cmap(cmap_name):
    cmap_lower = cmap_name.lower()
    if cmap_lower == 'bwr': return 'RdBu_r'
    if cmap_lower == 'icefire': return 'IceFire'
    try:
        cmap = plt.get_cmap(cmap_lower)
        colors =[]
        for i in range(256):
            rgba = cmap(i / 255.0)
            colors.append([i / 255.0, f'rgba({int(rgba[0]*255)}, {int(rgba[1]*255)}, {int(rgba[2]*255)}, {rgba[3]})'])
        return colors
    except ValueError:
        mapping = {'hot': 'Hot', 'jet': 'Jet', 'blackbody': 'Blackbody'}
        return mapping.get(cmap_lower, cmap_name)
    

def add_cs_line(m, b, name, color, is_vertical=False, x_val=0.0):
    st.session_state.cs_lines.append({
        'm': m, 'b': b, 'name': name, 'color': color, 
        'is_vertical': is_vertical, 'x_val': x_val
    })

def get_mapped_1d_fft(scan, fft_1d_avg):
    """Maps 1D pulse FFT onto the 2D full probe frequency axis."""
    freq_1d = scan.ft_1d_df['freq'].values
    interp_r = np.interp(np.abs(scan.freq_t), freq_1d, np.real(fft_1d_avg))
    interp_i = np.interp(np.abs(scan.freq_t), freq_1d, np.imag(fft_1d_avg))
    sign_f = np.sign(scan.freq_t)
    sign_f[sign_f == 0] = 1 
    return interp_r + 1j * (interp_i * sign_f)

def get_2d_projections(scan, value_to_plot, norm_method='None'):
    """Calculates the 1D projections of the 2D FFT by summing across the axes.
       Strictly considers only positive probe frequencies (ν_t >= 0) to avoid redundancy."""
    z_comp = scan.ft_data.copy()
    
    norm_ch = 'A' if 'A-pulse' in norm_method else 'B' if 'B-pulse' in norm_method else None
    if norm_ch and 'FFT' in norm_method:
        avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
        if avg_fft is not None:
            mapped = get_mapped_1d_fft(scan, avg_fft)
            conj = np.conj(mapped)[np.newaxis, :]
            mag_sq = (np.abs(mapped)**2)[np.newaxis, :]
            z_comp = 2 * (z_comp * conj) / mag_sq
    elif norm_ch and 'Power' in norm_method:
        avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
        if avg_fft is not None:
            scalar_norm = np.sum(np.abs(avg_fft))
            z_comp = z_comp / scalar_norm
        
    if value_to_plot == 'Amplitude': z_2d = np.abs(z_comp)
    elif value_to_plot == 'Real': z_2d = np.real(z_comp)
    elif value_to_plot == 'Imaginary': z_2d = np.imag(z_comp)
    elif value_to_plot == 'Phase': z_2d = np.angle(z_comp)
    
    # 1. Mask for positive probe frequencies (t-axis is axis 1)
    pos_t_mask = scan.freq_t >= 0
    freq_t_pos = scan.freq_t[pos_t_mask]
    z_2d_pos = z_2d[:, pos_t_mask]
    
    # 2. Project onto Probe Freq (sum across all Excitation freqs, output length = len(freq_t_pos))
    proj_probe = np.sum(z_2d_pos, axis=0) 
    
    # 3. Project onto Excitation Freq (sum strictly across POSITIVE Probe freqs, output length = len(freq_tau))
    proj_exc = np.sum(z_2d_pos, axis=1)   
    
    return freq_t_pos, proj_probe, proj_exc


# --- INTERACTIVE PLOTLY RENDERERS ---
def plotly_2x2_grid(scan, title, min_t=None, max_t=None, vmax=0.1):
    fig = make_subplots(rows=2, cols=2, subplot_titles=['AB', 'Nonlinear', 'A', 'B'], 
                        shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.1)
    dfs =[scan.AB, scan.NL, scan.A, scan.B]
    positions =[(1,1), (1,2), (2,1), (2,2)]
    t = dfs[0]['time'].values
    tau = dfs[0].columns[1:].astype(float)

    for i, df in enumerate(dfs):
        data = df.drop(columns='time').values.T
        mask = (t >= min_t) & (t <= max_t) if (min_t and max_t) else np.ones_like(t, dtype=bool)
        vmax_abs = np.max(np.abs(data[:, mask]))
        current_vmax = vmax if i == 1 else vmax_abs

        fig.add_trace(go.Heatmap(
            z=data, x=t, y=tau,
            colorscale='RdBu_r', zmin=-current_vmax, zmax=current_vmax,
            coloraxis="coloraxis" if i != 1 else "coloraxis2",
            hovertemplate="Time: %{x:.2f} ps<br>Delay: %{y:.2f} ps<br>Field: %{z:.4f}<extra></extra>"
        ), row=positions[i][0], col=positions[i][1])

    fig.update_layout(title_text=title, height=750, template="plotly_white",
        coloraxis=dict(colorscale='RdBu_r', colorbar_x=0.45, colorbar_title="A/B/AB (a.u.)"),
        coloraxis2=dict(colorscale='RdBu_r', cmin=-vmax, cmax=vmax, colorbar_x=1.0, colorbar_title="NL (a.u.)"))
    if min_t and max_t: fig.update_xaxes(range=[min_t, max_t])
    fig.update_xaxes(title_text="THz time t (ps)", row=2)
    fig.update_yaxes(title_text="Excitation delay τ (ps)", col=1)
    return fig

def plotly_spectrum(data_B, fft_B, data_A, fft_A, tau_val, uirevision, log_scale_y, max_freq, ref_data_B=None, ref_fft_B=None, ref_data_A=None, ref_fft_A=None):
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"Time Domain (τ = {tau_val} ps)", f"Spectrum (τ = {tau_val} ps)"])
    
    fig.add_trace(go.Scatter(x=data_B[0], y=data_B[1], name='THz B', line=dict(color='blue')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fft_B[0], y=fft_B[1], name='THz B FFT', line=dict(color='blue'), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=data_A[0], y=data_A[1], name='THz A', line=dict(color='red')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fft_A[0], y=fft_A[1], name='THz A FFT', line=dict(color='red'), showlegend=False), row=1, col=2)

    if ref_data_B is not None and ref_fft_B is not None:
        fig.add_trace(go.Scatter(x=ref_data_B[0], y=ref_data_B[1], name='Ref B', line=dict(color='blue', dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=ref_fft_B[0], y=ref_fft_B[1], name='Ref B FFT', line=dict(color='blue', dash='dash'), showlegend=False), row=1, col=2)
    if ref_data_A is not None and ref_fft_A is not None:
        fig.add_trace(go.Scatter(x=ref_data_A[0], y=ref_data_A[1], name='Ref A', line=dict(color='red', dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=ref_fft_A[0], y=ref_fft_A[1], name='Ref A FFT', line=dict(color='red', dash='dash'), showlegend=False), row=1, col=2)

    fig.update_xaxes(title_text="Time (ps)", row=1, col=1)
    fig.update_yaxes(title_text="Electric Field (a.u.)", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (THz)", row=1, col=2)
    
    # If Zoom is NOT locked, force the default ranges. Otherwise, let frontend memory handle it!
    if uirevision != "fixed":
        fig.update_xaxes(range=[ np.min(data_B[0]), np.max(data_B[0]) ], row=1, col=1, showgrid=True)
        fig.update_xaxes(range=[0, max_freq], row=1, col=2, showgrid=True)
        fig.update_yaxes(title_text="FFT Amplitude (a.u.)", type="log" if log_scale_y else "linear", row=1, col=2)
    else:
        fig.update_yaxes(title_text="FFT Amplitude (a.u.)", row=1, col=2)
    
    fig.update_layout(height=450, hovermode="x unified", uirevision=uirevision, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
    return fig

def plotly_spectrum_extra(data_AB, fft_AB, data_NL, fft_NL, tau_val, uirevision, log_scale_y, max_freq, nl_mult=1.0):
    nl_label = f"NL x {nl_mult:.1f}" if nl_mult != 1.0 else "NL"
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"AB & {nl_label} Time Domain (τ = {tau_val} ps)", f"AB & {nl_label} Spectrum (τ = {tau_val} ps)"])
    
    fig.add_trace(go.Scatter(x=data_AB[0], y=data_AB[1], name='AB', line=dict(color='black')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fft_AB[0], y=fft_AB[1], name='AB FFT', line=dict(color='black'), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=data_NL[0], y=data_NL[1], name=nl_label, line=dict(color='grey')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fft_NL[0], y=fft_NL[1], name=f'{nl_label} FFT', line=dict(color='grey'), showlegend=False), row=1, col=2)

    fig.update_xaxes(title_text="Time (ps)", row=1, col=1)
    fig.update_yaxes(title_text="Electric Field (a.u.)", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (THz)", row=1, col=2)
    
    if uirevision != "fixed":
        fig.update_xaxes(range=[ np.min(data_AB[0]), np.max(data_AB[0]) ], row=1, col=1, showgrid=True)
        fig.update_xaxes(range=[0, max_freq], row=1, col=2, showgrid=True)
        fig.update_yaxes(title_text="FFT Amplitude (a.u.)", type="log" if log_scale_y else "linear", row=1, col=2)
    else:
        fig.update_yaxes(title_text="FFT Amplitude (a.u.)", row=1, col=2)
    
    fig.update_layout(height=450, hovermode="x unified", uirevision=uirevision, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
    return fig

def plotly_transmission(freq, T_A, T_B, uirevision, max_freq, delta_t_A, delta_t_B, is_reflection=False):
    # Determine titles based on geometry
    phase_title = "Phase - Lin. Offset (rad)" if (delta_t_A != 0 or delta_t_B != 0) else "Phase (rad)"
    amp_title = "Reflection Amplitude" if is_reflection else "Transmission Amplitude"
    main_title = "THz-TDS Reflection" if is_reflection else "THz-TDS Transmission"
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=[amp_title, phase_title])
    
    # --- PLOT 1: Amplitude (T[0]) ---
    fig.add_trace(go.Scatter(x=T_B[0], y=T_B[1], name='B Amplitude', line=dict(color='blue', dash='solid')), row=1, col=1)
    fig.add_trace(go.Scatter(x=T_A[0], y=T_A[1], name='A Amplitude', line=dict(color='red', dash='solid')), row=1, col=1)

    fig.update_xaxes(title_text="Frequency (THz)", row=1, col=1)
    fig.update_yaxes(title_text=amp_title, row=1, col=1)

    # --- PLOT 2: Phase (T[1]) ---
    if delta_t_A != 0 or delta_t_B != 0:
        offsetA = 2 * np.pi * delta_t_A * T_A[0]
        offsetB = 2 * np.pi * delta_t_B * T_B[0]
    else:
        offsetA = np.zeros(len(T_A[0]))
        offsetB = np.zeros(len(T_B[0]))

    fig.add_trace(go.Scatter(x=T_B[0], y=T_B[2]-offsetB, name='B Phase', line=dict(color='blue', dash='dash')), row=1, col=2)
    fig.add_trace(go.Scatter(x=T_A[0], y=T_A[2]-offsetA, name='A Phase', line=dict(color='red', dash='dash')), row=1, col=2)

    fig.update_xaxes(title_text="Frequency (THz)", row=1, col=2)
    fig.update_yaxes(title_text=phase_title, row=1, col=2)
    
    # --- ZOOM & RANGE ENFORCEMENT ---
    if uirevision != "fixed":
        fig.update_xaxes(range=[0, max_freq], row=1, col=1)
        fig.update_xaxes(range=[0, max_freq], row=1, col=2)
        
        fig.update_yaxes(range=[-0.1, 1.1], row=1, col=1)
        if delta_t_A != 0 or delta_t_B != 0:
            fig.update_yaxes(range=[-3.14, 3.14], row=1, col=2)
    
    fig.update_layout(title=main_title, height=450, hovermode="x unified", uirevision=uirevision, template="plotly_white", margin=dict(l=0, r=0, t=40, b=0))
    return fig

def plotly_optical_constants(freq, T_A, T_B, uirevision, max_freq):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Refractive Index (n)", "Absorption (α)"])
    
    c = 29.9792458 # Speed of light in cm/ps (allows frequency in THz to output alpha in cm^-1)
    
    for T, name, color in zip([T_A, T_B],['A', 'B'], ['red', 'blue']):
        R_amp = T[1]
        phi = T[2]
        
        # Prevent division by zero
        denom = 1 + R_amp**2 - 2 * R_amp * np.cos(phi)
        denom = np.where(denom == 0, np.nan, denom) 
        
        n = (1 - R_amp**2) / denom
        alpha = (4 * np.pi * T[0] / c) * (2 * R_amp * np.sin(phi) / denom)
        
        fig.add_trace(go.Scatter(x=T[0], y=n, name=f'{name}', line=dict(color=color, dash='solid')), row=1, col=1)
        fig.add_trace(go.Scatter(x=T[0], y=alpha, name='', line=dict(color=color, dash='solid')), row=1, col=2)

    fig.update_xaxes(title_text="Frequency (THz)", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (THz)", row=1, col=2)
    fig.update_yaxes(title_text="Refractive Index n", row=1, col=1)
    fig.update_yaxes(title_text="Absorption α (cm⁻¹)", row=1, col=2)
    
    if uirevision != "fixed":
        fig.update_xaxes(range=[0, max_freq], row=1, col=1)
        fig.update_xaxes(range=[0, max_freq], row=1, col=2)
        
    fig.update_layout(title="Extracted Optical Constants", height=450, hovermode="x unified", uirevision=uirevision, template="plotly_white", margin=dict(l=0, r=0, t=40, b=0))
    return fig

def plotly_2d_map_simple(df, title, min_t=None, max_t=None, vmin=None, vmax=None):
    t = df['time'].values
    tau = df.columns[1:].astype(float)
    data = df.drop(columns='time').values.T

    if vmin is None or vmax is None:
        mask = (t >= min_t) & (t <= max_t) if (min_t and max_t) else np.ones_like(t, dtype=bool)
        vmax_abs = np.max(np.abs(data[:, mask]))
        if vmin is None: vmin = -vmax_abs
        if vmax is None: vmax = vmax_abs

    fig = go.Figure(data=go.Heatmap(
        z=data, x=t, y=tau,
        colorscale='RdBu_r', zmin=vmin, zmax=vmax,
        hovertemplate="Time: %{x:.2f} ps<br>Delay: %{y:.2f} ps<br>Field: %{z:.4f}<extra></extra>"
    ))
    fig.update_layout(title=title, xaxis_title="THz time t (ps)", yaxis_title="Excitation delay τ (ps)", height=550, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
    if min_t and max_t: fig.update_xaxes(range=[min_t, max_t])
    return fig

def plotly_2d_fft(ft_data, freq_t, freq_tau, title, vmin=0, vmax=3, cmap='magma', log_scale=False, value_to_plot='Amplitude', plot_guidelines=True, cs_lines=None, x_max=3.0, y_max=None):
    if value_to_plot == 'Amplitude': z_data = np.abs(ft_data)
    elif value_to_plot == 'Real': z_data = np.real(ft_data)
    elif value_to_plot == 'Imaginary': z_data = np.imag(ft_data)
    elif value_to_plot == 'Phase': z_data = np.angle(ft_data)

    if log_scale and value_to_plot != 'Phase':
        z_data = np.where(np.abs(z_data) > 0, np.log10(np.abs(z_data)), vmin)

    fig = go.Figure(data=go.Heatmap(
        z=z_data, x=freq_t, y=freq_tau,
        colorscale=get_plotly_cmap(cmap), zmin=vmin, zmax=vmax,
        hovertemplate="ν_t: %{x:.2f} THz<br>ν_τ: %{y:.2f} THz<br>Value: %{z:.4f}<extra></extra>"
    ))
    
    if plot_guidelines:
        line_kws = dict(color='white', dash='dash', width=1.5)
        fig.add_trace(go.Scatter(x=[0, 10], y=[0, 0], mode='lines', line=line_kws, hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=[0, 10], y=[0, 10], mode='lines', line=line_kws, hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=[0, 10], y=[0, -10], mode='lines', line=line_kws, hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=[0, 10], y=[0, 20], mode='lines', line=line_kws, hoverinfo='skip', showlegend=False))

    if cs_lines is not None:
        t_min, t_max_data = 0.0, min(10.0, freq_t.max())
        tau_min, tau_max = freq_tau.min(), freq_tau.max()
        for line in cs_lines:
            if line.get('is_vertical', False):
                x_v = line['x_val']
                if t_min <= x_v <= t_max_data:
                    fig.add_trace(go.Scatter(x=[x_v, x_v], y=[tau_min, tau_max], mode='lines', line=dict(color=line['color'], width=3), name=line['name']))
            else:
                vt = np.linspace(t_min, t_max_data, 500)
                vtau = line['m'] * vt + line['b']
                mask = (vtau >= tau_min) & (vtau <= tau_max)
                if np.any(mask):
                    fig.add_trace(go.Scatter(x=vt[mask], y=vtau[mask], mode='lines', line=dict(color=line['color'], width=3), name=line['name']))

    fig.update_layout(title=title, xaxis_title="Probe frequency ν_t (THz)", yaxis_title="Excitation frequency ν_τ (THz)", height=650 if not cs_lines else 450, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
    if y_max is None: y_max = freq_tau.max()
    fig.update_xaxes(range=[0, x_max]); fig.update_yaxes(range=[-y_max, y_max])
    return fig

def plotly_time_freq_map(fft_df, title, cmap, log_scale=False, value_to_plot='Amplitude', vmin=None, vmax=None, x_max=3.0):
    freq_t = fft_df['freq'].values
    taus = fft_df.columns[1:].astype(float)
    z_data_complex = fft_df.drop(columns='freq').values.T

    if value_to_plot == 'Amplitude': z_data = np.abs(z_data_complex)
    elif value_to_plot == 'Real': z_data = np.real(z_data_complex)
    elif value_to_plot == 'Imaginary': z_data = np.imag(z_data_complex)
    elif value_to_plot == 'Phase': z_data = np.angle(z_data_complex)

    if log_scale and value_to_plot != 'Phase':
        z_data = np.where(np.abs(z_data) > 0, np.log10(np.abs(z_data)), np.nan)

    fig = go.Figure(data=go.Heatmap(
        z=z_data, x=freq_t, y=taus,
        colorscale=get_plotly_cmap(cmap), zmin=vmin, zmax=vmax,
        hovertemplate="ν_t: %{x:.2f} THz<br>τ: %{y:.2f} ps<br>Value: %{z:.4f}<extra></extra>"
    ))
    fig.update_layout(title=title, xaxis_title="Probe frequency ν_t (THz)", yaxis_title="Excitation delay τ (ps)", height=600, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
    fig.update_xaxes(range=[0, x_max])
    return fig

def plotly_cross_sections_generic(x_axis, y_axis, z_comp, cs_lines, x_axis_type, y_axis_type, x_max_limit=None, x_range=None):
    """
    Generic cross-section plotter for any 2D complex data.
    x_axis: 1D array of x coordinates (e.g. freq_t)
    y_axis: 1D array of y coordinates (e.g. freq_tau or tau)
    x_max_limit: largest x (e.g. probe frequency) the lines are sampled to
    x_range: [min, max] of the 1D plot's horizontal axis
    """
    fig = go.Figure()
    if not cs_lines:
        fig.update_layout(title="No lines added.", template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
        return fig

    interp_r = RegularGridInterpolator((y_axis, x_axis), np.real(z_comp), bounds_error=False, fill_value=np.nan)
    interp_i = RegularGridInterpolator((y_axis, x_axis), np.imag(z_comp), bounds_error=False, fill_value=np.nan)

    x_min, x_max_data = x_axis.min(), x_axis.max()
    if x_max_limit is not None: x_max_data = min(x_max_data, x_max_limit)
    if "Probe" in x_axis_type and x_range is not None:
        x_min = max(x_min, x_range[0])           # only the part that is shown
    y_min, y_max = y_axis.min(), y_axis.max()

    for line in cs_lines:
        is_vert = line.get('is_vertical', False)
        
        if is_vert:
            v_y_arr = np.linspace(y_min, y_max, 500)
            v_x_arr = np.full_like(v_y_arr, line['x_val'])
        else:
            v_x_full = np.linspace(x_min, x_max_data, 2000)
            v_y_full = line['m'] * v_x_full + line['b']
            mask = (v_y_full >= y_min) & (v_y_full <= y_max)
            if not np.any(mask): continue
            v_x_arr = v_x_full[mask]
            v_y_arr = v_y_full[mask]

        pts = np.column_stack((v_y_arr, v_x_arr))
        z_line = interp_r(pts) + 1j * interp_i(pts)

        if y_axis_type == 'Amplitude': y_vals = np.abs(z_line)
        elif y_axis_type == 'Real': y_vals = np.real(z_line)
        elif y_axis_type == 'Imaginary': y_vals = np.imag(z_line)
        elif y_axis_type == 'Phase': y_vals = np.angle(z_line)

        if "Probe" in x_axis_type:
            plot_x, x_lbl = v_x_arr, x_axis_type
        else:
            plot_x, x_lbl = v_y_arr, x_axis_type

        fig.add_trace(go.Scatter(x=plot_x, y=y_vals, name=line['name'], line=dict(color=line['color'], width=2)))

    fig.update_xaxes(showgrid=True, gridcolor='lightgray', gridwidth=1)
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    fig.update_layout(title=f"1D Cross Sections ({y_axis_type})", xaxis_title=x_lbl, yaxis_title=f"{y_axis_type} (a.u.)", height=450, template="plotly_white", 
                      hovermode="x unified", margin=dict(l=0, r=0, t=40, b=0))
    return fig

def plotly_cross_sections(scan, z_comp, cs_lines, x_axis_type, y_axis_type, max_probe_freq=3.0):
    """Tab 6 (and its PDF page): the 1D plot runs over 0 ... max_probe_freq against the probe frequency, and over
    -max ... max against the excitation frequency, with max the excitation range of the 2D maps (Tab 5)."""
    if "Probe" in x_axis_type:
        x_range = [0.0, max_probe_freq]
    else:
        max_exc = float(st.session_state.get('t5_y_max') or max_probe_freq)
        x_range = [-max_exc, max_exc]
    return plotly_cross_sections_generic(scan.freq_t, scan.freq_tau, z_comp, cs_lines, x_axis_type, y_axis_type,
                                         x_max_limit=max_probe_freq, x_range=x_range)


def get_interactions(chi_id, nuA, nuB, label_prefix, color):
    # Wave-mixing mapping
    mapping = {
        "chi2": [(1, 1), (1, -1)],
        "chi3": [(2, 1), (2, -1), (1, 2), (1, -2), (1, 0), (0, 1)],
        "chi4": [(3, 1), (3, -1), (2, 2), (2, -2), (2, 0), (0, 2), (1, 2), (1, -1), (0, 0)],
        "chi5": [(4, 1), (4, -1), (3, 2), (3, -2), (2, 3), (2, -3), (2, 1), (2, -1), (1, 0), (0, 1)],
        "chi7": [(6, 1), (6, -1), (5, 2), (5, -2), (4, 3), (4, -3), (3, 4), (3, -4), (2, 5), (2, -5), (1, 6), (1, -6)]
    }
    # Self-interacting terms
    self_mapping = {
        "chi2": [(2, 0), (0, 2), (0, 0)],
        "chi3": [(3, 0), (0, 3)],
        "chi4": [(4, 0), (0, 4)],
        "chi5": [(5, 0), (0, 5), (3, 0), (0, 3)]
    }

    pairs = mapping.get(chi_id, [])
    self_pairs = self_mapping.get(chi_id, [])

    interactions = []
    # Combine wave-mixing and self-interacting terms
    for cA, cB in pairs + self_pairs:
        symbol = 'circle' if (cA, cB) in self_pairs else 'x'
        x = cA * nuA + cB * nuB
        y = cA * nuA

        if x < 0:
            x = -x
            y = -y
            m_cA, m_cB = -cA, -cB
        else:
            m_cA, m_cB = cA, cB

        label_parts = []
        if m_cA != 0:
            sign = "+" if m_cA > 0 else "-"
            val = abs(m_cA) if abs(m_cA) > 1 else ""
            label_parts.append(f"{sign}{val}ν_A")
        if m_cB != 0:
            sign = "+" if m_cB > 0 else "-"
            val = abs(m_cB) if abs(m_cB) > 1 else ""
            label_parts.append(f"{sign}{val}ν_B")

        label = " ".join(label_parts)
        if label.startswith("+"): label = label[1:]
        if not label: label = "0"

        interactions.append({'x': x, 'y': y, 'label': f"{label_prefix}: {label}", 'color': color, 'symbol': symbol})
    return interactions

# --- LAYOUT: TABS ---
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "1. Import & 2x2 Grid", 
    "2. Leaked Background & Leak", 
    "3. Individual FFTs (TDS)", 
    "4. Windowing", 
    "5. 2D FFT",
    "6. Cross Sections",
    "7. 2D Gaussian Filter",
    "8. FFT Explorer",
    "9. Output Summary"
])

# ==========================================
# TAB 1: Import & 2x2 Grid
# ==========================================
with tab1:
    st.header("1. Import Data")
    st.caption("Select any file of a scan written by the new acquisition program: an export of its post-processing tab "
               "(e.g. `PREFIX_avg_cor_AB.csv`), the average (`PREFIX_avg_AB.csv`) or one repetition (`PREFIX_AB.csv`, "
               "`PREFIX_1_AB.csv` …). These files are already intensity-calibrated, and the exports already have the "
               "leak removed, so this GUI has no calibration or leak-subtraction step. The program saves fractions; "
               "they are converted to % on loading, as in the old data.")
    col_btn, col_path = st.columns([1, 4])
    with col_btn:
        if st.button("📁 Browse Data File", width="stretch"):
            chosen_path = select_file("Select a 2D Data File (e.g. PREFIX_avg_cor_AB.csv)")
            if chosen_path:
                st.session_state.base_name = thz2d_base(chosen_path)
                st.session_state.bg_file_override = None
                st.rerun()

    with col_path:
        st.text_input("Base Experiment Path", value=st.session_state.base_name, disabled=True)

    st.subheader("Loading Options")
    st.caption("Everything available is loaded: the data, the leaked background and the export's leak. The data start "
               "processed (both removed); see them with either still present on Tab 2. Values are in %.")
    c3, c4 = st.columns(2)
    zero_opts = ['AB max', 'header']
    st.session_state['zero_reference'] = c3.selectbox(
        "Time zeros (t = 0, τ = 0)", options=zero_opts,
        index=zero_opts.index(st.session_state['zero_reference']) if st.session_state['zero_reference'] in zero_opts else 0,
        format_func=lambda o: "At the largest |AB|" if o == 'AB max' else "From the file header",
        help="At the largest |AB| (default, as the old GUIs): t = 0 and τ = 0 at the maximum of |AB|. "
             "From the file header: t = 0 at its time-zero pixel, τ = 0 at the stage's Δτ = 0.")
    conv_opts = ['steady', 'moving']
    st.session_state['time_convention'] = c4.selectbox(
        "Time Convention", options=conv_opts,
        index=conv_opts.index(st.session_state['time_convention']) if st.session_state['time_convention'] in conv_opts else 0,
        format_func=lambda o: {'steady': "Steady nonlinearity", 'moving': "Moving nonlinearity"}[o],
        help="Steady nonlinearity: a larger τ moves pulse A back in time, away from pulse B; t is the lab probe time "
             "(as in the old GUIs). Moving nonlinearity: τ is flipped, so a larger τ moves pulse A (and the "
             "nonlinear signal) to later probe times, and the probe time becomes t − τ, which keeps pulse A and the "
             "nonlinearity at the same t for every τ (pulse B moves instead). Every following tab uses the convention "
             "chosen here; reload to change it.")

    c5, c6, c7 = st.columns(3)
    st.session_state['t1_min_t'] = c5.number_input("Min t (ps)", value=float(st.session_state['t1_min_t']), step=1.0)
    st.session_state['t1_max_t'] = c6.number_input("Max t (ps)", value=float(st.session_state['t1_max_t']), step=1.0)
    st.session_state['t1_vmax'] = c7.number_input("vmax (NL Plot)", value=float(st.session_state['t1_vmax']), step=0.01, format="%.4f")

    col_load, col_plot = st.columns(2)
    if col_load.button("Load Data", type="primary", width="stretch"):
        if not st.session_state.base_name:
            st.error("Please select a valid base file path first.")
        else:
            base_dir = os.path.dirname(st.session_state.base_name)
            config_path = os.path.join(base_dir, "analysis_config.json")

            with st.spinner("Loading data..."):
                try:
                    scan = load_thz2d_scan(st.session_state.base_name, config=st.session_state,
                                           background_file=st.session_state.get('bg_file_override'))
                except Exception as e:
                    st.error(f"Could not load the scan: {e}")
                    st.stop()
                st.session_state.scan = scan
                st.session_state['still_bg_apply'] = False
                for k, v in still_defaults(scan).items():         # a config below may replace them
                    st.session_state[k] = v

                # Defaults from the data (the time and delay ranges depend on the time convention)
                taus = scan.NL.columns[1:].astype(float)
                ts = scan.NL['time'].values
                max_tau, min_tau = float(taus.max()), float(taus.min())
                max_t, min_t = float(ts.max()), float(ts.min())
                lab_t_min, lab_t_max = scan.lab_time_range        # = (min_t, max_t) for the steady convention
                dynamic = {
                    't1_min_t': lab_t_min, 't1_max_t': lab_t_max, 'fft_min_time': min_t, 'fft_max_time': max_t,
                    'win_min_time': min_t, 'win_max_time': max_t, 'win_min_tau': min_tau, 'win_max_tau': max_tau,
                    'win_flat_tau_end': max_tau - 1.0,
                    't1_vmax': float(np.max(np.abs(scan.NL.drop(columns='time').values))),
                }

                if os.path.exists(config_path):
                    try:
                        with open(config_path, 'r') as f:
                            cfg = json.load(f)
                        cfg_conv = cfg.get('time_convention', 'steady')       # older configs: the steady one
                        same_conv = cfg_conv == scan.time_convention
                        for k, v in cfg.items():
                            if k in ['plotting', 'active', 'active_plotting', 'plotting_settings'] and isinstance(v, dict):
                                for pk, pv in v.items():
                                    if same_conv or pk not in CONVENTION_KEYS:
                                        st.session_state[pk] = pv
                            elif k in LOADING_KEYS or k in LEGACY_KEYS:  # the loading options stay as chosen above
                                continue
                            elif same_conv or k not in CONVENTION_KEYS:
                                st.session_state[k] = v
                        if same_conv:
                            st.success("Loaded saved parameters from `analysis_config.json`.")
                        else:
                            for k in CONVENTION_KEYS:
                                st.session_state[k] = dynamic.get(k, static_defaults[k])
                            st.session_state['load_msg'] = (
                                f"`analysis_config.json` was saved with the {cfg_conv}-nonlinearity "
                                f"convention: its other parameters were loaded, but its time / delay ranges, windows and "
                                f"filter centres were not (they are in the other coordinates). Defaults from the data are "
                                f"used for them; saving the parameters will store this convention.")
                    except Exception as e:
                        st.warning(f"Error loading config: {e}")
                else:
                    for k, v in dynamic.items():
                        st.session_state[k] = v
                    st.session_state['load_msg'] = "No config found. Dynamic defaults applied from dataset."

                if not update_no_bg(scan):
                    st.session_state['still_bg_apply'] = False
                    update_no_bg(scan)
                    st.session_state['load_msg'] = ((st.session_state.get('load_msg') or '') +
                                                    " The saved still-background window holds no data of this scan: "
                                                    "the still background was not removed.").strip()

                # Clear previous plots and results on new load
                st.session_state.t1_fig = None
                for k in ['fft_A', 'fft_B', 'fft_AB', 'fft_NL']:
                    st.session_state[k] = None
                st.rerun()

    if col_plot.button("Plot Grid", type="secondary", width="stretch"):
        if st.session_state.scan is None:
            st.error("Please load data first.")
        else:
            with st.spinner("Rendering Interactive Grid..."):
                st.session_state.t1_fig = plotly_2x2_grid(st.session_state.scan, title=os.path.basename(st.session_state.base_name),
                                      min_t=st.session_state.t1_min_t, max_t=st.session_state.t1_max_t, vmax=st.session_state.t1_vmax)
                st.rerun()

    if st.session_state.scan is not None:
        scan_t1 = st.session_state.scan
        if st.session_state.get('load_msg'):
            st.info(st.session_state.pop('load_msg'))
        st.markdown(f"**Loaded:** `{os.path.basename(scan_t1.name)}` · {scan_t1.NL.shape[1] - 1} delays × "
                    f"{scan_t1.NL.shape[0]} pixels · values in % · data: *{scan_t1.view_note()}* · "
                    f"time convention: *{'moving nonlinearity (t → t − τ)' if scan_t1.time_convention == 'moving' else 'steady nonlinearity'}*  \n"
                    f"Leaked background: *{scan_t1.background_note}* · pulse-A leak: *{scan_t1.leak_note}*")
        with st.expander("📄 Data File Header (Metadata)", expanded=False):
            st.json(scan_t1.metadata)
            st.json(scan_t1.header)

    if st.session_state.t1_fig is not None:
        st.plotly_chart(st.session_state.t1_fig, width="stretch")

# ==========================================
# TAB 2: Leaked Background & Leak
# ==========================================
with tab2:
    st.header("2. Leaked Background & Leak")
    if st.session_state.scan is None:
        st.info("Please load data in Tab 1 first.")
    else:
        scan_t2 = st.session_state.scan
        st.caption("The data are loaded processed: without the leaked background (a copy of pulse B that the detector "
                   "leaks into AB, measured before each repetition with pulse A parked) and, for exports of the "
                   "post-processing tab, without the pulse-A leak it removed. Here you can see the data with either "
                   "still present. The processed data are the default.")

        col_bgf, col_bgb = st.columns([4, 1])
        with col_bgf:
            st.text_input("Background file", value=scan_t2.background_file or "(none found)", disabled=True)
        with col_bgb:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("📁 Choose another…", width="stretch"):
                bg_path = select_file("Select the background file (PREFIX_..._bg.csv)")
                if bg_path:
                    st.session_state.bg_file_override = bg_path
                    try:
                        scan_new = load_thz2d_scan(st.session_state.base_name, config=st.session_state, background_file=bg_path)
                        update_no_bg(scan_new)
                        reset_downstream(scan_new)
                        st.session_state.scan = scan_new
                        st.session_state.t1_fig = None
                    except Exception as e:
                        st.error(f"Could not load the scan with that background file: {e}")
                    st.rerun()

        st.markdown(f"**Leaked background:** {scan_t2.background_note}  \n**Pulse-A leak:** {scan_t2.leak_note}")
        if scan_t2.has_background:
            h = scan_t2.bg_header
            info = [f"{lbl}: **{h[key]}**" for key, lbl in
                    [('Pulse A parked at (fs)', 'pulse A parked at (fs)'), ('Background cycles', 'cycles'),
                     ('Background subtracted below pixel', 'subtracted below pixel'),
                     ('Averages completed', 'averaged repetitions'), ('Repetition', 'repetition')] if key in h]
            if info:
                st.caption(" · ".join(info))

        # Views: processed first (default), then what can be put back
        views = [("Processed", False, False)]
        if scan_t2.has_background:
            views.append(("With the leaked background", True, False))
        if scan_t2.has_leak:
            views.append(("With the pulse-A leak", False, True))
        if scan_t2.has_background and scan_t2.has_leak:
            views.append(("With both", True, True))
        labels = [v[0] for v in views]
        current = next((i for i, v in enumerate(views)
                        if (v[1], v[2]) == (scan_t2.view['background'], scan_t2.view['leak'])), 0)

        if len(views) == 1:
            st.info("Nothing to put back for this scan: no background or leak file was found. The data are shown processed.")
        else:
            choice = st.radio("Data shown here and used in the following tabs:", options=labels, index=current,
                              horizontal=True, key=f"t2_view_{id(scan_t2)}_{current}")
            _, want_bg, want_leak = views[labels.index(choice)]
            if (want_bg, want_leak) != (scan_t2.view['background'], scan_t2.view['leak']):
                scan_t2.set_view(background=want_bg, leak=want_leak)
                update_no_bg(scan_t2)            # the still background is averaged again from the new view
                reset_downstream(scan_t2)
                st.session_state.scan = scan_t2
                st.rerun()
            if not scan_t2.is_processed:
                st.warning(f"The following tabs use the data with the {scan_t2.view_note()}. Choose *Processed* to go back.")

            # Maps: the data shown, and everything the processing removed
            nl_shown = scan_t2.NL
            nl_proc = scan_t2.channel_view('NL')
            nl_all = scan_t2.channel_view('NL', background=True, leak=True)
            removed = nl_all.copy()
            removed[removed.columns[1:]] = nl_all[nl_all.columns[1:]].values - nl_proc[nl_proc.columns[1:]].values
            colA, colB, colS = st.columns([4.5, 4.5, 1])
            max_val_t2 = float(max(np.max(np.abs(nl_shown.drop(columns='time').values)),
                                   np.max(np.abs(removed.drop(columns='time').values))))
            with colS:
                st.markdown("<br><br>", unsafe_allow_html=True)
                t2_vmax = st.number_input("vmax (%)", value=max_val_t2, step=0.001, format="%.4f", key='t2_vmax')
            with colA:
                st.plotly_chart(plotly_2d_map_simple(nl_shown, f"NL ({scan_t2.view_note()})", vmin=-t2_vmax, vmax=t2_vmax),
                                width="stretch", key="t2_nl_shown")
            with colB:
                parts = [n for ok, n in ((scan_t2.has_background, "background"), (scan_t2.has_leak, "leak")) if ok]
                st.plotly_chart(plotly_2d_map_simple(removed, "Removed by the processing (" + " + ".join(parts) + ")",
                                                     vmin=-t2_vmax, vmax=t2_vmax),
                                width="stretch", key="t2_removed")

            # One delay: every available version
            taus_t2 = scan_t2.NL.columns[1:].astype(float)
            sel_tau_t2 = st.select_slider("Compare one delay τ (ps)", options=list(taus_t2), value=taus_t2[0], key="t2_tau")
            col_t2 = scan_t2.NL.columns[1:][list(taus_t2).index(sel_tau_t2)]
            fig_cmp = go.Figure()
            line_styles = [dict(color='black', width=2), dict(color='#1f77b4'), dict(color='#d62728'), dict(color='grey', dash='dot')]
            for (lbl, bg, lk), style in zip(views, line_styles):
                v = scan_t2.channel_view('NL', background=bg, leak=lk)
                fig_cmp.add_trace(go.Scatter(x=v['time'], y=v[col_t2], name=lbl, line=style))
            fig_cmp.update_layout(title=f"NL at τ = {sel_tau_t2} ps", xaxis_title="THz time t (ps)", yaxis_title="Field (%)",
                                  height=350, template="plotly_white", hovermode="x unified", margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_cmp, width="stretch", key="t2_nl_compare")

        # Still background (B2 window of the old GUIs)
        st.divider()
        st.subheader("Still background")
        moving_t2 = scan_t2.time_convention == 'moving'
        st.caption("As the B2 window of the old GUIs: the NL is averaged over τ inside a rectangular window, and that "
                   "average trace (zero outside the window's probe times) is removed from every delay. The window is "
                   "in the lab frame, where this background is still: lab probe time and τ of the steady convention"
                   + (". With the moving convention these are not the axes of the maps (t − τ and −τ): the window is "
                      "drawn there as a slanted parallelogram." if moving_t2 else ", the axes of the maps.")
                   + " Default: the last 2 ps of probe time and the last ps of τ.")
        t_lab_lo, t_lab_hi = scan_t2.lab_time_range
        tau_lab_lo, tau_lab_hi = scan_t2.lab_tau_range
        t_lbl = "lab probe time" if moving_t2 else "t"
        tau_lbl = "τ (steady convention)" if moving_t2 else "τ"
        cw1, cw2, cw3, cw4, cw5 = st.columns([1, 1, 1, 1, 0.6])
        st.session_state['still_t_min'] = cw1.number_input(f"Min {t_lbl} (ps)", value=float(st.session_state['still_t_min']), step=0.1, format="%.3f")
        st.session_state['still_t_max'] = cw2.number_input(f"Max {t_lbl} (ps)", value=float(st.session_state['still_t_max']), step=0.1, format="%.3f")
        st.session_state['still_tau_min'] = cw3.number_input(f"Min {tau_lbl} (ps)", value=float(st.session_state['still_tau_min']), step=0.1, format="%.3f")
        st.session_state['still_tau_max'] = cw4.number_input(f"Max {tau_lbl} (ps)", value=float(st.session_state['still_tau_max']), step=0.1, format="%.3f")
        with cw5:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("↺ Defaults", width="stretch", key="still_defaults_btn"):
                for k, v in still_defaults(scan_t2).items():
                    st.session_state[k] = v
                st.rerun()
        st.caption(f"Data: lab probe time {t_lab_lo:.2f} to {t_lab_hi:.2f} ps, τ {tau_lab_lo:.2f} to {tau_lab_hi:.2f} ps"
                   + (" (steady convention)" if moving_t2 else ""))

        cb1, cb2 = st.columns(2)
        if cb1.button("Remove the still background", type="primary", width="stretch", key="still_apply_btn"):
            st.session_state['still_bg_apply'] = True
            if update_no_bg(scan_t2):
                reset_downstream(scan_t2)
                st.session_state.scan = scan_t2
                st.rerun()
            else:
                st.session_state['still_bg_apply'] = False
                update_no_bg(scan_t2)
                st.error("The window holds no data (no delay or no probe time inside it): nothing was removed.")
        if cb2.button("Keep the still background", width="stretch", key="still_undo_btn",
                      disabled=getattr(scan_t2, 'still_settings', None) is None):
            st.session_state['still_bg_apply'] = False
            update_no_bg(scan_t2)
            reset_downstream(scan_t2)
            st.session_state.scan = scan_t2
            st.rerun()

        win_now = tuple(float(st.session_state[k]) for k in ['still_t_min', 'still_t_max', 'still_tau_min', 'still_tau_max'])
        applied = getattr(scan_t2, 'still_settings', None)
        if applied is None:
            st.info("The still background is not removed: the following tabs use the NL above.")
        else:
            st.success(f"Still background removed: average of {scan_t2.still_n_taus} delays. The following tabs use "
                       "the NL without it.")
            if any(abs(a - b) > 1e-9 for a, b in zip(applied, win_now)):
                st.warning("The window above is not the one in use: press *Remove the still background* to apply it.")

        # Window on the NL, and the NL the following tabs use
        tw0, tw1 = sorted(win_now[:2])
        uw0, uw1 = sorted(win_now[2:])
        corners = [(tw0, uw0), (tw1, uw0), (tw1, uw1), (tw0, uw1), (tw0, uw0)]
        if moving_t2:       # lab (t, τ) -> shown (t − τ_moving, τ_moving) with τ_moving = −τ
            xs_w, ys_w = [t_ + u for t_, u in corners], [-u for _, u in corners]
        else:
            xs_w, ys_w = [t_ for t_, _ in corners], [u for _, u in corners]
        colW1, colW2, colWS = st.columns([4.5, 4.5, 1])
        max_val_still = float(np.max(np.abs(scan_t2.NL.drop(columns='time').values)))
        with colWS:
            st.markdown("<br><br>", unsafe_allow_html=True)
            still_vmax = st.number_input("vmax (%)", value=max_val_still, step=0.001, format="%.4f", key='t2_still_vmax')
        with colW1:
            fig_w = plotly_2d_map_simple(scan_t2.NL, f"NL ({scan_t2.view_note()}) and the window", vmin=-still_vmax, vmax=still_vmax)
            fig_w.add_trace(go.Scatter(x=xs_w, y=ys_w, mode='lines', line=dict(color='black', width=2, dash='dash'),
                                       name='Window', hoverinfo='skip', showlegend=False))
            st.plotly_chart(fig_w, width="stretch", key="t2_still_window")
        with colW2:
            ttl = "NL used next (still background removed)" if applied is not None else "NL used next (nothing removed)"
            st.plotly_chart(plotly_2d_map_simple(scan_t2.no_bg, ttl, vmin=-still_vmax, vmax=still_vmax),
                            width="stretch", key="t2_still_after")
        if applied is not None and scan_t2.still_profile is not None:
            prof = scan_t2.still_profile
            fig_p = go.Figure(go.Scatter(x=prof['time'], y=prof['still background'], name='Still background',
                                         line=dict(color='black', width=2)))
            fig_p.update_layout(title="Still background removed from every delay (lab frame)", xaxis_title="Lab probe time (ps)",
                                yaxis_title="Field (%)", height=300, template="plotly_white", margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_p, width="stretch", key="t2_still_profile")

        # Traces of the background block
        if scan_t2.has_background:
            bg_df = scan_t2.bg_df
            fig_bg = go.Figure()
            styles = {'subtracted': dict(color='black', width=2), 'NL': dict(color='grey', dash='dot'),
                      'A': dict(color='red'), 'B': dict(color='blue')}
            names = {'subtracted': 'Subtracted background', 'NL': 'Measured NL (block)', 'A': 'A (block)', 'B': 'B (block)'}
            show_ab = st.checkbox("Also show A and B of the background block", value=False, key="t2_show_ab")
            for col in bg_df.columns[1:]:
                if col in ('A', 'B') and not show_ab:
                    continue
                fig_bg.add_trace(go.Scatter(x=bg_df['time'], y=bg_df[col], name=names.get(col, col), line=styles.get(col)))
            fig_bg.update_layout(title="Background block (measured with pulse A parked)", xaxis_title="Lab probe time (ps)",
                                 yaxis_title="Field (%)", height=380, template="plotly_white", hovermode="x unified",
                                 margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_bg, width="stretch", key="t2_bg_traces")

# ==========================================
# TAB 3: Individual FFTs & TDS
# ==========================================
with tab3:
    st.header("3. Individual FFTs & THz-TDS")
    if st.session_state.scan is None:
        st.info("Please load data in Tab 1 first.")
    else:
        st.subheader("Reference Scan (Optional for THz-TDS)")
        col_ref_btn, col_ref_path = st.columns([1, 4])
        with col_ref_btn:
            if st.button("📁 Browse Reference", width="stretch"):
                ref_path = select_file("Select a Reference: 2D scan file (e.g. Ref_AB.csv) or saved block (.npz)",
                                       filetypes=(("2D scan or block", "*.csv *.npz"), ("CSV Files", "*.csv"),
                                                  ("Saved blocks", "*.npz")))
                if ref_path:
                    # a block (.npz) is kept as the file; a 2D scan as its base (NAME of NAME_AB.csv ...)
                    st.session_state.ref_base_name = ref_path if ref_path.lower().endswith('.npz') else thz2d_base(ref_path)
                    st.session_state.ref_scan = None
                    st.rerun()
        with col_ref_path:
            st.text_input("Reference Path", value=st.session_state.ref_base_name, disabled=True,
                          help="A 2D scan (any of its NAME_A / NAME_B / NAME_AB csv files; its first delay is used) "
                               "or a single block saved by the acquisition program (.npz: "
                               "Save current / autosave), whose A and B traces are used.")
        if is_thz2d_block(st.session_state.ref_base_name):
            st.caption("Reference is a single block (.npz) of the acquisition program: its A and B traces are used "
                       "(converted from fractions to %).")

        if st.session_state.ref_base_name:
            c_tds1, c_tds2 = st.columns(2)
            plot_ref = c_tds1.checkbox("Plot Reference Scan", value=True, key="tds_plot_ref")
            is_reflection = c_tds2.checkbox("Measurement is Reflection Geometry", value=False, key="tds_is_reflection")
            st.session_state['tds_fit_range'] = st.slider(
                "Phase Unwrapping Fit Range (THz)", 
                min_value=0.0, max_value=6.0, value=(0.4, 1.0), step=0.1,
                help="Frequency range used to perform linear phase unwrapping in get_T_tds. Pick range with no absorptions."
            )

        st.divider()

        c1, c2, c3, c4 = st.columns(4)
        win_opts =['hann', 'hamming', 'tukey (alpha=0.5)', 'boxcar']
        idx = win_opts.index(st.session_state['fft_window_type']) if st.session_state['fft_window_type'] in win_opts else 0
        st.session_state['fft_window_type'] = c1.selectbox("Window", options=win_opts, index=idx)
        st.session_state['fft_min_time'] = c2.number_input("Min Time (ps)", value=float(st.session_state['fft_min_time']))
        st.session_state['fft_max_time'] = c3.number_input("Max Time (ps)", value=float(st.session_state['fft_max_time']))
        st.session_state['fft_pad_p2'] = c4.number_input("Padding (Power of 2)", value=int(st.session_state['fft_pad_p2']), step=1)

        w_type_backend = ('tukey', 0.5) if st.session_state['fft_window_type'] == 'tukey (alpha=0.5)' else st.session_state['fft_window_type']
        
        if st.button("Compute Individual FFTs", width="stretch"):
            with st.spinner("Computing..."):
                scan = st.session_state.scan
                
                
                # Compute Sample FFTs (use scan.no_bg!)
                fft_A, _ = do_fft_all_taus(scan.A, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
                fft_B, _ = do_fft_all_taus(scan.B, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
                fft_AB, _ = do_fft_all_taus(scan.AB, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
                fft_NL, _ = do_fft_all_taus(scan.no_bg, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
                st.session_state.fft_A = fft_A
                st.session_state.fft_B = fft_B
                st.session_state.fft_AB = fft_AB
                st.session_state.fft_NL = fft_NL

                # Compute Reference FFTs
                if st.session_state.ref_base_name:
                    ref_scan = load_reference_scan(st.session_state.ref_base_name, config=st.session_state)
                    for w in getattr(ref_scan, 'warnings', []):
                        st.warning(f"Reference: {w}")

                    ref_fft_A, _ = do_fft_all_taus(ref_scan.A, window=w_type_backend, 
                                            min_time=st.session_state['fft_min_time'], 
                                            max_time=st.session_state['fft_max_time'], 
                                            pad_power2=st.session_state['fft_pad_p2'])
                    ref_fft_B, _ = do_fft_all_taus(ref_scan.B, window=w_type_backend, 
                                            min_time=st.session_state['fft_min_time'], 
                                            max_time=st.session_state['fft_max_time'], 
                                            pad_power2=st.session_state['fft_pad_p2'])
                    st.session_state.ref_scan = ref_scan
                    st.session_state.fft_ref_A = ref_fft_A
                    st.session_state.fft_ref_B = ref_fft_B
                
                st.success("FFTs Computed successfully!")

        if st.session_state.fft_A is not None and st.session_state.fft_B is not None:
            st.divider()
            scan = st.session_state.scan
            taus = scan.A.columns[1:].astype(float)
            
            c_opts1, c_opts2, c_opts3, c_opts4 = st.columns(4)
            fixed_zoom = c_opts1.checkbox("🔒 Keep Zoom/Pan fixed when sliding", value=False)
            log_scale_y = c_opts2.checkbox("Show FFT Spectra in Log Scale", value=True, key="tab2_log_y")
            max_freq_tab2 = c_opts3.number_input("Max Frequency (THz)", value=4.0, step=0.5, key="tab2_max_f")
            nl_mult = c_opts4.number_input("NL Plot Multiplier", value=float(st.session_state['tab2_nl_multiplier']), step=1.0, key="tab2_nl_multiplier_input")
            st.session_state['tab2_nl_multiplier'] = nl_mult
            
            selected_tau = st.select_slider("Select Excitation Delay τ (ps)", options=taus, value=taus[0], key="tab2_tau")
            col_match =[c for c in scan.A.columns[1:] if abs(float(c) - selected_tau) < 1e-5][0]
            
            data_B_arr = np.array([scan.B['time'] , scan.B[col_match]])
            data_A_arr = np.array([scan.A['time'] , scan.A[col_match]])

            fft_B_arr = do_fft(data_B_arr, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])

            fft_A_arr = do_fft(data_A_arr, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])

            data_AB_arr = np.array([scan.AB['time'], scan.AB[col_match]])
            # Apply multiplier and use scan.no_bg
            data_NL_arr = np.array([scan.no_bg['time'], scan.no_bg[col_match] * nl_mult])
            
            fft_AB_arr = do_fft(data_AB_arr, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
            fft_NL_arr = do_fft(data_NL_arr, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])

            ref_data_B_arr = None; ref_fft_B_arr = None
            ref_data_A_arr = None; ref_fft_A_arr = None
            
            if st.session_state.ref_scan is not None:
                r_scan = st.session_state.ref_scan
                ref_col = r_scan.A.columns[1]

                ref_data_B_arr = np.array([r_scan.B['time'] - np.min(r_scan.B['time']) + np.min(scan.B['time']), r_scan.B[ref_col]])
                ref_data_A_arr = np.array([r_scan.A['time'] - np.min(r_scan.A['time']) + np.min(scan.A['time']), r_scan.A[ref_col]])

                delta_t_A = data_A_arr[0][np.argmax(data_A_arr[1])] - ref_data_A_arr[0][np.argmax(ref_data_A_arr[1])]
                delta_t_B = data_B_arr[0][np.argmax(data_B_arr[1])] - ref_data_B_arr[0][np.argmax(ref_data_B_arr[1])]

                ref_fft_A_arr = do_fft(ref_data_A_arr, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
                ref_fft_B_arr = do_fft(ref_data_B_arr, window=w_type_backend, 
                                           min_time=st.session_state['fft_min_time'], 
                                           max_time=st.session_state['fft_max_time'], 
                                           pad_power2=st.session_state['fft_pad_p2'])
                
            uirev_val = "fixed" if fixed_zoom else str(selected_tau)
            
            # --- 1D Time & Spectrum Plots ---
            # Respect the "Plot Reference Scan" toggle
            r_dA, r_fA = (ref_data_A_arr, ref_fft_A_arr) if st.session_state.get("tds_plot_ref", True) else (None, None)
            r_dB, r_fB = (ref_data_B_arr, ref_fft_B_arr) if st.session_state.get("tds_plot_ref", True) else (None, None)

            fig_spec = plotly_spectrum(data_B_arr, fft_B_arr, data_A_arr, fft_A_arr, selected_tau, uirev_val, log_scale_y, max_freq_tab2,
                                       ref_data_B=r_dB, ref_fft_B=r_fB, 
                                       ref_data_A=r_dA, ref_fft_A=r_fA)
            st.plotly_chart(fig_spec, width="stretch", key="tab2_spectrum_plot")

            # Plot AB and NL channels below A and B
            fig_spec_extra = plotly_spectrum_extra(data_AB_arr, fft_AB_arr, data_NL_arr, fft_NL_arr, selected_tau, uirev_val, log_scale_y, max_freq_tab2, nl_mult=nl_mult)
            st.plotly_chart(fig_spec_extra, width="stretch", key="tab2_spectrum_plot_extra")

            # --- THz-TDS Transmission Plot ---
            if st.session_state.ref_scan is not None:
                try:
                    fit_range = st.session_state.get('tds_fit_range', (0.4, 1.0))
                    
                    # Tranmission calculation and plot
                    T_A = get_T_tds(ref_data_A_arr, ref_fft_A_arr, data_A_arr, fft_A_arr, freqs_for_fit=list(fit_range))
                    T_B = get_T_tds(ref_data_B_arr, ref_fft_B_arr, data_B_arr, fft_B_arr, freqs_for_fit=list(fit_range))
                    
                    fig_tds = plotly_transmission(st.session_state.fft_A['freq'], T_A, T_B, uirev_val, max_freq_tab2, delta_t_A, delta_t_B)
                    st.plotly_chart(fig_tds, width="stretch", key="tab2_transmission_plot")
                    
                    # Absorption
                    if st.session_state.get("tds_is_reflection", False):
                        # print('In reflection')
                        st.subheader("THz-TDS in Reflection", help='Using exact equations for thick slab.')
                        fig_opt = plotly_optical_constants(st.session_state.fft_A['freq'], T_A, T_B, uirev_val, max_freq_tab2)
                        st.plotly_chart(fig_opt, width="stretch", key="tab2_optical_constants_plot")

                    else:
                        st.subheader("THz-TDS Absorption", help='Proportional value calculated assuming thick slab.')
                        fig_abs = go.Figure()
                        
                        # Compute alpha: prevent log(0)
                        eps = 1e-10
                        alpha_A = -np.log(np.clip(T_A[1], eps, None))
                        alpha_B = -np.log(np.clip(T_B[1], eps, None))
                        
                        # Reference FFT logs
                        ref_alpha_A = np.log(np.clip(ref_fft_A_arr[1], eps, None))
                        ref_alpha_B = np.log(np.clip(ref_fft_B_arr[1], eps, None))
                        
                        fig_abs.add_trace(go.Scatter(x=T_A[0], y=alpha_A, name='THz A', line=dict(color='red')))
                        fig_abs.add_trace(go.Scatter(x=T_B[0], y=alpha_B, name='THz B', line=dict(color='blue')))
                        
                        fig_abs.add_trace(go.Scatter(x=ref_fft_A_arr[0], y=ref_alpha_A, name='Ref A (log FFT)', line=dict(color='red', dash='dash'), opacity=0.4))
                        fig_abs.add_trace(go.Scatter(x=ref_fft_B_arr[0], y=ref_alpha_B, name='Ref B (log FFT)', line=dict(color='blue', dash='dash'), opacity=0.4))

                        fig_abs.update_layout(
                            xaxis_title="Frequency (THz)", yaxis_title="-ln(|T|)",
                            height=400, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0),
                            hovermode="x unified"
                        )
                        fig_abs.update_xaxes(range=[0, max_freq_tab2], showgrid=True)
                        fig_abs.update_yaxes(rangemode="nonnegative")
                        st.plotly_chart(fig_abs, width="stretch", key="tab2_absorption_plot")
                except Exception as e:
                    st.error(f"Error calculating THz-TDS Transmission: {e}")

# ==========================================
# TAB 4: Windowing
# ==========================================
with tab4:
    st.header("4. Window the Data")
    if st.session_state.scan is None or not hasattr(st.session_state.scan, 'no_bg'):
        st.info("Please load data in Tab 1 first.")
    else:
        st.subheader("Probe Time (t) Parameters")
        c1, c2, c3, c4 = st.columns(4)
        win_opts =['tukey', 'hann', 'hamming']
        w_idx = win_opts.index(st.session_state['win_w_type']) if st.session_state['win_w_type'] in win_opts else 0
        st.session_state['win_w_type'] = c1.selectbox("Time Window Type", options=win_opts, index=w_idx)
        st.session_state['win_tukey_alpha'] = c2.number_input("Tukey Alpha", value=float(st.session_state['win_tukey_alpha']), step=0.1)
        st.session_state['win_min_time'] = c3.number_input("min_time (ps)", value=float(st.session_state['win_min_time']))
        st.session_state['win_max_time'] = c4.number_input("max_time (ps)", value=float(st.session_state['win_max_time']))
        
        t_window_param = (st.session_state['win_w_type'], st.session_state['win_tukey_alpha']) if st.session_state['win_w_type'] == 'tukey' else st.session_state['win_w_type']
        
        st.subheader("Excitation Delay (τ) Parameters")
        c5, c6, c7, c8 = st.columns(4)
        st.session_state['win_min_tau'] = c5.number_input("Minimum τ", value=float(st.session_state['win_min_tau']))
        st.session_state['win_flat_tau_start'] = c6.number_input("Flat τ window start", value=float(st.session_state['win_flat_tau_start']))
        st.session_state['win_flat_tau_end'] = c7.number_input("Flat τ window end", value=float(st.session_state['win_flat_tau_end']))
        st.session_state['win_max_tau'] = c8.number_input("Maximum τ", value=float(st.session_state['win_max_tau']))

        st.subheader("Baseline Subtraction")
        cb1, cb2, cb3 = st.columns([2, 1.5, 1.5])
        st.session_state['win_sub_baseline'] = cb1.checkbox("Subtract Baseline at each Delay", value=bool(st.session_state['win_sub_baseline']))
        st.session_state['win_t_base_min'] = cb2.number_input("t_base_min (ps)", value=float(st.session_state['win_t_base_min']), step=0.1)
        st.session_state['win_t_base_max'] = cb3.number_input("t_base_max (ps)", value=float(st.session_state['win_t_base_max']), step=0.1)

        if st.button("Apply Window", width="stretch"):
            scan = st.session_state.scan
            with st.spinner("Applying window and baseline correction..."):
                scan.windowed = window_2d(scan.no_bg, t_window=t_window_param, 
                                          flat_tau_start=st.session_state['win_flat_tau_start'], 
                                          flat_tau_end=st.session_state['win_flat_tau_end'], 
                                          min_tau=st.session_state['win_min_tau'], max_tau=st.session_state['win_max_tau'],
                                          min_time=st.session_state['win_min_time'], max_time=st.session_state['win_max_time'],
                                          subtract_baseline=st.session_state['win_sub_baseline'], 
                                          t_base_min=st.session_state['win_t_base_min'], t_base_max=st.session_state['win_t_base_max'])
                st.session_state.scan = scan
                st.success("Window and baseline operations applied successfully!")

        if hasattr(st.session_state.scan, 'windowed'):
            colA, colB, colS = st.columns([4.5, 4.5, 1])
            scan_t4 = st.session_state.scan
            max_val_t4 = float(np.max(np.abs(scan_t4.no_bg.drop(columns='time').values)))
            max_val_t4 = max(max_val_t4, float(np.max(np.abs(scan_t4.windowed.drop(columns='time').values))))
            
            with colS:
                st.markdown("<br><br>", unsafe_allow_html=True)
                t4_vmax = st.number_input("vmax", value=max_val_t4, step=0.01, format="%.4f", key='t4_vmax')

            with colA:
                fig1 = plotly_2d_map_simple(scan_t4.no_bg, "Before: NL", vmin=-t4_vmax, vmax=t4_vmax)
                t_b_min = st.session_state['win_t_base_min']
                t_b_max = st.session_state['win_t_base_max']
                taus_t4 = scan_t4.no_bg.columns[1:].astype(float)
                tau_m, tau_M = taus_t4.min(), taus_t4.max()
                x_base =[t_b_min, t_b_max, t_b_max, t_b_min, t_b_min]
                y_base =[tau_m, tau_m, tau_M, tau_M, tau_m]
                fig1.add_trace(go.Scatter(x=x_base, y=y_base, mode='lines', 
                                          line=dict(color='black', width=1.5, dash='dash'), 
                                          name='Baseline Region', hoverinfo='skip'))
                st.plotly_chart(fig1, width="stretch")
            with colB:
                fig2 = plotly_2d_map_simple(scan_t4.windowed, "After: Windowed NL", vmin=-t4_vmax, vmax=t4_vmax)
                st.plotly_chart(fig2, width="stretch")

# ==========================================
# TAB 5: 2D FFT
# ==========================================
with tab5:
    st.header("5. 2D FFT")
    if st.session_state.scan is None or not hasattr(st.session_state.scan, 'windowed'):
        st.info("Please complete Tab 4 (Windowing) first.")
    else:
        col_controls, col_plot = st.columns([1, 3])
        
        with col_controls:
            st.subheader("Computation")
            st.session_state['fft2d_Nt'] = st.number_input("Nt (Probe Time padding)", value=int(st.session_state['fft2d_Nt']), step=256)
            st.session_state['fft2d_Ntau'] = st.number_input("Ntau (Delay padding)", value=int(st.session_state['fft2d_Ntau']), step=64)
            compute_plot_btn = st.button("Compute FFTs", type="primary", width="stretch")
            
            st.divider()
            st.subheader("Plotting Mode")
            value_to_plot = st.selectbox("Plot Value", options=['Amplitude', 'Real', 'Imaginary', 'Phase'], key="tab5_vtoplot")
            c_pfx, c_pfy = st.columns(2)
            max_p_freq = c_pfx.number_input("Max Probe Freq (THz)", value=float(st.session_state['t5_x_max']), step=0.5, key="t5_x_max_input")
            max_e_freq = c_pfy.number_input("Max Excitation Freq (THz)", value=float(st.session_state['t5_y_max']), step=0.5, key="t5_y_max_input")
            st.session_state['t5_x_max'] = max_p_freq
            st.session_state['t5_y_max'] = max_e_freq
            
            cmap_list =['jet', 'magma', 'viridis', 'cividis', 'inferno', 'blackbody', 'bwr', 'icefire']
            if value_to_plot in['Real', 'Imaginary']: default_cmap = 'bwr'
            elif value_to_plot == 'Phase': default_cmap = 'icefire'
            else: default_cmap = 'jet'
            
            default_idx = cmap_list.index(default_cmap)
            cmap_2d = st.selectbox("Colormap", options=cmap_list, index=default_idx, key="tab5_cmap")
            log_scale = st.checkbox("Log Scale", value=False, key="tab5_log")
            norm_method_t5 = st.selectbox("Normalization", options=['None', 'B-pulse FFT', 'B-pulse Power', 'A-pulse FFT', 'A-pulse Power'], key="tab5_norm")

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("💾 Save Parameters to Config", width="stretch"):
                base_dir = os.path.dirname(st.session_state.base_name)
                config_path = os.path.join(base_dir, "analysis_config.json")
                config_data = get_formatted_config_dict(st.session_state)
                try:
                    with open(config_path, 'w') as f:
                        json.dump(config_data, f, indent=4)
                    st.success(f"Saved successfully to `{os.path.basename(config_path)}`!")
                except Exception as e:
                    st.error(f"Failed to save config: {e}")
            
        with col_plot:
            scan = st.session_state.scan
            
            if compute_plot_btn:
                with st.spinner("Computing 2D FFT & 1D Time-Freq Map..."):
                    scan.do_2dfft(data=scan.windowed, window=None, 
                                  Nt=st.session_state['fft2d_Nt'], 
                                  Ntau=st.session_state['fft2d_Ntau'])
                    
                    pad_p2 = int(max(1, np.log2(st.session_state['fft2d_Nt'])))
                    fft_1d_df, _ = do_fft_all_taus(scan.windowed, window=None, min_time=-np.inf, max_time=np.inf, pad_power2=pad_p2)
                    scan.ft_1d_df = fft_1d_df
                    # --- AVERAGE LINEAR A & B-PULSE FFT FOR NORMALIZATION ---
                    w_type = st.session_state['win_w_type']
                    t_win = (w_type, st.session_state['win_tukey_alpha']) if w_type == 'tukey' else w_type
                    
                    fft_B_win_df, _ = do_fft_all_taus(
                        scan.B, window=t_win, 
                        min_time=st.session_state['win_min_time'], 
                        max_time=st.session_state['win_max_time'], 
                        pad_power2=pad_p2
                    )
                    scan.fft_B_avg = fft_B_win_df.drop(columns='freq').values.mean(axis=1) # 1D complex array
                    
                    fft_A_win_df, _ = do_fft_all_taus(
                        scan.A, window=t_win, 
                        min_time=st.session_state['win_min_time'], 
                        max_time=st.session_state['win_max_time'], 
                        pad_power2=pad_p2
                    )
                    scan.fft_A_avg = fft_A_win_df.drop(columns='freq').values.mean(axis=1)

                    st.session_state.scan = scan
            
            if hasattr(scan, 'ft_data') and scan.ft_data is not None:
                z_comp = scan.ft_data
                
                norm_ch = 'A' if 'A-pulse' in norm_method_t5 else 'B' if 'B-pulse' in norm_method_t5 else None
                if norm_ch and 'FFT' in norm_method_t5:
                    avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                    if avg_fft is not None:
                        mapped = get_mapped_1d_fft(scan, avg_fft)
                        conj = np.conj(mapped)[np.newaxis, :]
                        mag_sq = (np.abs(mapped)**2)[np.newaxis, :]
                        z_comp = 2 * (z_comp * conj) / mag_sq
                elif norm_ch and 'Power' in norm_method_t5:
                    avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                    if avg_fft is not None:
                        scalar_norm = np.sum(np.abs(avg_fft))
                        z_comp = z_comp / scalar_norm

                if value_to_plot == 'Amplitude': z_2d = np.abs(z_comp)
                elif value_to_plot == 'Real': z_2d = np.real(z_comp)
                elif value_to_plot == 'Imaginary': z_2d = np.imag(z_comp)
                elif value_to_plot == 'Phase': z_2d = np.angle(z_comp)
                
                if log_scale and value_to_plot != 'Phase':
                    z_2d = np.log10(np.where(np.abs(z_2d) > 0, np.abs(z_2d), 1e-10))
                
                max_2d = float(np.nanmax(np.abs(z_2d))) if not np.isnan(np.nanmax(z_2d)) else 1.0
                min_2d_def = -max_2d if (value_to_plot in['Real', 'Imaginary', 'Phase'] and not log_scale) else float(np.nanmin(z_2d))
                max_exc_freq_val = st.session_state['t5_y_max']

                c_p1, c_s1 = st.columns([8.5, 1.5])
                with c_s1:
                    vmax_2d = st.number_input("vmax", value=max_2d, step=0.1, key=f"t5_vmax1_{value_to_plot}_{log_scale}")
                    vmin_2d = st.number_input("vmin", value=min_2d_def, step=0.1, key=f"t5_vmin1_{value_to_plot}_{log_scale}")
                with c_p1:
                    fig_2d = plotly_2d_fft(z_comp, scan.freq_t, scan.freq_tau, title='', 
                                        vmin=vmin_2d, vmax=vmax_2d, cmap=cmap_2d, 
                                        log_scale=log_scale, value_to_plot=value_to_plot, plot_guidelines=True,
                                        x_max=max_p_freq, y_max=max_exc_freq_val)
                    st.plotly_chart(fig_2d, width="stretch")                
                if hasattr(scan, 'ft_1d_df') and scan.ft_1d_df is not None:
                    temp_df = scan.ft_1d_df.copy()
                    
                    norm_ch = 'A' if 'A-pulse' in norm_method_t5 else 'B' if 'B-pulse' in norm_method_t5 else None
                    if norm_ch and 'FFT' in norm_method_t5:
                        avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                        if avg_fft is not None:
                            conj = np.conj(avg_fft)[:, np.newaxis]
                            mag_sq = (np.abs(avg_fft)**2)[:, np.newaxis]
                            cols = temp_df.columns.drop('freq')
                            temp_df[cols] = (temp_df[cols].values * conj) / mag_sq
                    elif norm_ch and 'Power' in norm_method_t5:
                        avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                        if avg_fft is not None:
                            scalar_norm = np.sum(np.abs(avg_fft))
                            cols = temp_df.columns.drop('freq')
                            temp_df[cols] = temp_df[cols].values / scalar_norm

                    z_comp_1d = temp_df.drop(columns='freq').values.T

                    if value_to_plot == 'Amplitude': z_1d = np.abs(z_comp_1d)
                    elif value_to_plot == 'Real': z_1d = np.real(z_comp_1d)
                    elif value_to_plot == 'Imaginary': z_1d = np.imag(z_comp_1d)
                    elif value_to_plot == 'Phase': z_1d = np.angle(z_comp_1d)
                    
                    if log_scale and value_to_plot != 'Phase':
                        z_1d = np.log10(np.where(np.abs(z_1d) > 0, np.abs(z_1d), 1e-10))
                        
                    max_1d = float(np.nanmax(np.abs(z_1d))) if not np.isnan(np.nanmax(z_1d)) else 1.0
                    min_1d_def = -max_1d if (value_to_plot in ['Real', 'Imaginary', 'Phase'] and not log_scale) else float(np.nanmin(z_1d))

                    c_p2, c_s2 = st.columns([8.5, 1.5])
                    with c_s2:
                        vmax_tf = st.number_input("vmax", value=max_1d, step=0.1, key=f"t5_vmax2_{value_to_plot}_{log_scale}")
                        vmin_tf = st.number_input("vmin", value=min_1d_def, step=0.1, key=f"t5_vmin2_{value_to_plot}_{log_scale}")
                    with c_p2:
                        fig_tf = plotly_time_freq_map(temp_df, title='', 
                                                    cmap=cmap_2d, vmin=vmin_tf, vmax=vmax_tf, log_scale=log_scale, value_to_plot=value_to_plot,
                                                    x_max=max_p_freq)
                        st.plotly_chart(fig_tf, width="stretch")

                
                # Calculation logic for 2D FFT Projections
                st.divider()
                st.markdown("**2D FFT Projections**")
                
                # norm_B_t5 = st.session_state.get('tab5_norm', False)
                freq_t_pos, proj_probe, proj_exc = get_2d_projections(scan, value_to_plot, norm_method=norm_method_t5)
                
                if log_scale and value_to_plot != 'Phase':
                    proj_probe = np.log10(np.where(np.abs(proj_probe) > 0, np.abs(proj_probe), 1e-10))
                    proj_exc = np.log10(np.where(np.abs(proj_exc) > 0, np.abs(proj_exc), 1e-10))
                    
                fig_proj = make_subplots(rows=1, cols=2, subplot_titles=["Probe Freq Projection", "Excitation Freq Projection"])
                
                fig_proj.add_trace(go.Scatter(x=freq_t_pos, y=proj_probe, name='Probe Proj', line=dict(color='purple')), row=1, col=1)
                fig_proj.add_trace(go.Scatter(x=scan.freq_tau, y=proj_exc, name='Excitation Proj', line=dict(color='green')), row=1, col=2)
                
                fig_proj.update_xaxes(title_text="Probe Frequency ν_t (THz)", range=[0, max_p_freq], row=1, col=1)
                fig_proj.update_xaxes(title_text="Excitation Frequency ν_τ (THz)", range=[-max_exc_freq_val, max_exc_freq_val], row=1, col=2)
                
                y_lbl_proj = f"Summed {value_to_plot}" + (" (log)" if log_scale else "")
                fig_proj.update_yaxes(title_text=y_lbl_proj, row=1, col=1)
                fig_proj.update_yaxes(title_text=y_lbl_proj, row=1, col=2)
                
                fig_proj.update_layout(height=400, hovermode="x unified", template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
                st.plotly_chart(fig_proj, width="stretch")

# ==========================================
# TAB 6: Cross Sections
# ==========================================
with tab6:
    st.header("6. 2D FFT Cross Sections")
    if st.session_state.scan is None or getattr(st.session_state.scan, 'ft_data', None) is None:
        st.info("Please compute the 2D FFT in Tab 5 first.")
    else:
        col_ctrl_cs, col_plot_cs = st.columns([1, 4])
        
        with col_ctrl_cs:
            # --- NEW: Add the Color Picker widget ---
            st.subheader("Line Appearance")
            chosen_color = st.color_picker("Line Color", value="#00FFFF")

            st.subheader("Add Standard Lines")
            b1, b2, b3, b4, b5 = st.columns(5)
            if b1.button("y=0"): add_cs_line(0, 0, "y=0", chosen_color)
            if b2.button("y=x"): add_cs_line(1, 0, "y=x", chosen_color)
            if b3.button("y=-x"): add_cs_line(-1, 0, "y=-x", chosen_color)
            if b4.button("y=2x"): add_cs_line(2, 0, "y=2x", chosen_color)
            if b5.button("x=0"): add_cs_line(0, 0, "x=0", chosen_color, is_vertical=True, x_val=0.0)
            
            st.subheader("Add Custom Line")
            is_vert_custom = st.checkbox("Vertical Line (x = c)", value=False)
            if not is_vert_custom:
                st.markdown(r"*Equation: ν_τ = m · ν_t + b*")
                line_m = st.number_input("Slope (m)", value=1.0, step=0.1)
                line_b = st.number_input("Intercept (b) [THz]", value=0.0, step=0.1)
            else:
                st.markdown(r"*Equation: ν_t = c*")
                line_x = st.number_input("x-intercept (c)[THz]", value=0.0, step=0.1)
                
            if st.button("➕ Add Line", width="stretch"):
                if is_vert_custom:
                    add_cs_line(0, 0, f"x={line_x}", chosen_color, is_vertical=True, x_val=line_x)
                else:
                    add_cs_line(line_m, line_b, f"y={line_m}x+{line_b}", chosen_color)

            st.divider()
            st.subheader("Current Lines")
            if not st.session_state.cs_lines:
                st.write("No lines added yet.")
            else:
                for i, line in enumerate(st.session_state.cs_lines):
                    c_name, c_btn = st.columns([3, 1])
                    c_name.markdown(f"<span style='color:{line['color']}; font-weight:bold;'>■</span> {line['name']}", unsafe_allow_html=True)
                    if c_btn.button("X", key=f"rm_line_{i}"):
                        st.session_state.cs_lines.pop(i)
                        st.rerun()

            st.divider()
            st.subheader("1D Plot Settings")
            cs_x_axis = st.selectbox("X-Axis",["Probe Frequency (ν_t)", "Excitation Frequency (ν_τ)"])
            cs_y_axis = st.selectbox("Y-Axis",["Amplitude", "Real", "Imaginary", "Phase"])

        with col_plot_cs:
            scan = st.session_state.scan
            
            z_comp_cs = scan.ft_data
            norm_method_t6 = st.session_state.get('tab6_norm', 'None')
            
            norm_ch = 'A' if 'A-pulse' in norm_method_t6 else 'B' if 'B-pulse' in norm_method_t6 else None
            if norm_ch and 'FFT' in norm_method_t6:
                avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                if avg_fft is not None:
                    mapped = get_mapped_1d_fft(scan, avg_fft)
                    conj = np.conj(mapped)[np.newaxis, :]
                    mag_sq = (np.abs(mapped)**2)[np.newaxis, :]
                    z_comp_cs = 2 * (z_comp_cs * conj) / mag_sq
            elif norm_ch and 'Power' in norm_method_t6:
                avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                if avg_fft is not None:
                    scalar_norm = np.sum(np.abs(avg_fft))
                    z_comp_cs = z_comp_cs / scalar_norm

            if cs_y_axis == 'Amplitude': z_cs = np.abs(z_comp_cs)
            elif cs_y_axis == 'Real': z_cs = np.real(z_comp_cs)
            elif cs_y_axis == 'Imaginary': z_cs = np.imag(z_comp_cs)
            elif cs_y_axis == 'Phase': z_cs = np.angle(z_comp_cs)
            
            max_cs = float(np.nanmax(np.abs(z_cs))) if not np.isnan(np.nanmax(z_cs)) else 1.0
            min_cs_def = -max_cs if cs_y_axis in['Real', 'Imaginary', 'Phase'] else float(np.nanmin(z_cs))

            c_p_map, c_s_map = st.columns([8.5, 1.5])
            with c_s_map:
                cs_cmap = st.selectbox("Colormap", options=['jet', 'magma', 'viridis', 'cividis', 'inferno', 'blackbody', 'bwr', 'icefire'], index=0)
                norm_method_t6 = st.selectbox("Normalization", options=['None', 'B-pulse FFT', 'B-pulse Power', 'A-pulse FFT', 'A-pulse Power'], key="tab6_norm")
                cs_vmax = st.number_input("vmax", value=max_cs, step=0.1, key=f"t6_vmax_{cs_y_axis}")
                cs_vmin = st.number_input("vmin", value=min_cs_def, step=0.1, key=f"t6_vmin_{cs_y_axis}")
            with c_p_map:
                fig_2d_cs = plotly_2d_fft(scan.ft_data, scan.freq_t, scan.freq_tau, title='', 
                                        vmin=cs_vmin, vmax=cs_vmax, cmap=cs_cmap, 
                                        log_scale=False, value_to_plot=cs_y_axis, 
                                        plot_guidelines=False, cs_lines=st.session_state.cs_lines,
                                        x_max=3.0, y_max=st.session_state['t5_y_max'])
                st.plotly_chart(fig_2d_cs, width="stretch")
            
            st.divider()
            fig_1d_cs = plotly_cross_sections(scan, z_comp_cs, st.session_state.cs_lines, cs_x_axis, cs_y_axis)
            st.plotly_chart(fig_1d_cs, width="stretch")

            # --- EXPORT DATA (Cross Sections) ---
            if st.session_state.cs_lines:
                export_dict = {}
                interp_r = RegularGridInterpolator((scan.freq_tau, scan.freq_t), np.real(z_comp_cs), bounds_error=False, fill_value=np.nan)
                interp_i = RegularGridInterpolator((scan.freq_tau, scan.freq_t), np.imag(z_comp_cs), bounds_error=False, fill_value=np.nan)
                t_min, t_max = 0.0, min(3.0, scan.freq_t.max())
                tau_min, tau_max = scan.freq_tau.min(), scan.freq_tau.max()

                for i, line in enumerate(st.session_state.cs_lines):
                    is_vert = line.get('is_vertical', False)
                    if is_vert and cs_x_axis == "Probe Frequency (ν_t)": continue
                    
                    if is_vert:
                        vtau_arr = np.linspace(tau_min, tau_max, 500)
                        vt_arr = np.full_like(vtau_arr, line['x_val'])
                    else:
                        vt_full = np.linspace(t_min, t_max, 500)
                        vtau_full = line['m'] * vt_full + line['b']
                        mask = (vtau_full >= tau_min) & (vtau_full <= tau_max)
                        if not np.any(mask): continue
                        vt_arr = vt_full[mask]
                        vtau_arr = vtau_full[mask]

                    pts = np.column_stack((vtau_arr, vt_arr))
                    z_line = interp_r(pts) + 1j * interp_i(pts)
                    
                    if cs_y_axis == 'Amplitude': y_vals = np.abs(z_line)
                    elif cs_y_axis == 'Real': y_vals = np.real(z_line)
                    elif cs_y_axis == 'Imaginary': y_vals = np.imag(z_line)
                    elif cs_y_axis == 'Phase': y_vals = np.angle(z_line)

                    x_vals = vt_arr if cs_x_axis == "Probe Frequency (ν_t)" else vtau_arr
                    x_lbl = "vt (THz)" if cs_x_axis == "Probe Frequency (ν_t)" else "vtau (THz)"
                    
                    export_dict[f"{line['name']}_{x_lbl}"] = pd.Series(x_vals)
                    export_dict[f"{line['name']}_{cs_y_axis}"] = pd.Series(y_vals)
                
                if export_dict:
                    csv_cs = pd.DataFrame(export_dict).to_csv(index=False)
                    c_exp1, c_exp2, _ = st.columns([1.2, 1.2, 4])
                    c_exp1.download_button("💾 Save as CSV", csv_cs, f"CrossSections_{cs_y_axis}.csv", "text/csv", use_container_width=True)
                    with c_exp2:
                        with st.popover("📋 Copy Data"):
                            st.code(csv_cs, language="text")


# ==========================================
# TAB 7: 2D Gaussian Filter
# ==========================================
with tab7:
    st.header("7. 2D Gaussian Filter")
    if st.session_state.scan is None or getattr(st.session_state.scan, 'ft_data', None) is None:
        st.info("Please compute the 2D FFT in Tab 5 first.")
    else:
        col_controls, col_plot = st.columns([1, 4])
        
        with col_controls:
            st.subheader("Time-Freq FFT Parameters")
            t7_win_opts =['hann', 'hamming', 'tukey (alpha=0.5)', 'boxcar']
            w_idx = t7_win_opts.index(st.session_state['t7_fft_win']) if st.session_state['t7_fft_win'] in t7_win_opts else 0
            st.session_state['t7_fft_win'] = st.selectbox("Window", options=t7_win_opts, index=w_idx, key="t7_win_sel")
            
            st.session_state['t7_fft_min_t'] = st.number_input("Min Time (ps)", value=float(st.session_state['t7_fft_min_t']), step=1.0, key="t7_fft_mint_widget")
            st.session_state['t7_fft_max_t'] = st.number_input("Max Time (ps)", value=float(st.session_state['t7_fft_max_t']), step=1.0, key="t7_fft_maxt_widget")
            st.session_state['t7_fft_pad'] = st.number_input("Padding (Power of 2)", value=int(st.session_state['t7_fft_pad']), step=1, key="t7_fft_pad_widget")
            
            st.divider()
            st.subheader("Plot Settings")
            max_p_freq = st.number_input("Max Probe Freq (THz)", value=3.0, step=0.5, key="t7_x_max")
            norm_tf_method = st.selectbox("Normalization", options=['None', 'B-pulse', 'A-pulse'], key="t7_norm_method")
            t7_vtoplot = st.selectbox("TF Map Plot Value", options=['Amplitude', 'Real', 'Imaginary', 'Phase'], key="t7_vtoplot")
            
            compute_filter_btn = st.button("Apply Filter & Compute TF Map", type="primary", width="stretch")
            
            st.divider()
            st.subheader("Time-Freq Cross Sections")
            if hasattr(st.session_state.scan, 'filtered_tf_df') and st.session_state.scan.filtered_tf_df is not None:
                color_map = {
                    'Blue': '#1f77b4', 'Orange': '#ff7f0e', 'Green': '#2ca02c', 'Red': '#d62728', 
                    'Purple': '#9467bd', 'Brown': '#8c564b', 'Pink': '#e377c2', 'Gray': '#7f7f7f', 
                    'Black': 'black', 'White': 'white'
                }
                taus_t7 = st.session_state.scan.filtered_tf_df.columns[1:].astype(float)
                
                # --- HORIZONTAL SLICES (Constant Delay) ---
                st.markdown("**Add Horizontal Slice (Constant τ)**")
                tau_sel = st.select_slider("Select Delay τ (ps)", options=taus_t7, key="t7_cs_tau_sel")
                c_tau_col, c_tau_btn = st.columns([2, 1])
                tau_color_name = c_tau_col.selectbox("Color", options=list(color_map.keys()), key="t7_tau_color", label_visibility="collapsed")
                if c_tau_btn.button("➕ Add", key="add_t7_tau"):
                    if not any(isinstance(d, dict) and abs(d.get('tau', -999) - tau_sel) < 1e-5 for d in st.session_state.t7_cs_taus):
                        st.session_state.t7_cs_taus.append({'tau': tau_sel, 'color': color_map[tau_color_name]})
                        st.rerun()

                # --- VERTICAL SLICES (Constant Frequency) ---
                st.markdown("**Add Vertical Slice (Constant ν_t)**")
                vt_sel = st.number_input("Input Frequency ν_t (THz)", value=1.0, step=0.1, key="t7_cs_vt_sel")
                c_vt_col, c_vt_btn = st.columns([2, 1])
                vt_color_name = c_vt_col.selectbox("Color", options=list(color_map.keys()), key="t7_vt_color", label_visibility="collapsed")
                if c_vt_btn.button("➕ Add", key="add_t7_vt"):
                    if not any(isinstance(d, dict) and abs(d.get('vt', -999) - vt_sel) < 1e-5 for d in st.session_state.t7_cs_vts):
                        st.session_state.t7_cs_vts.append({'vt': vt_sel, 'color': color_map[vt_color_name]})
                        st.rerun()

                st.divider()
                st.markdown("**Current Slices:**")
                
                # Display Tau slices
                for i, item in enumerate(st.session_state.t7_cs_taus):
                    if not isinstance(item, dict):
                        item = {'tau': item, 'color': '#1f77b4'}
                        st.session_state.t7_cs_taus[i] = item
                        
                    c_name, c_btn = st.columns([3, 1])
                    c_name.markdown(f"<span style='color:{item['color']}; font-weight:bold;'>■</span> τ = {item['tau']} ps", unsafe_allow_html=True)
                    if c_btn.button("X", key=f"rm_t7_tau_{i}"):
                        st.session_state.t7_cs_taus.pop(i)
                        st.rerun()
                        
                # Display Vt slices
                for i, item in enumerate(st.session_state.t7_cs_vts):
                    c_name, c_btn = st.columns([3, 1])
                    c_name.markdown(f"<span style='color:{item['color']}; font-weight:bold;'>■</span> ν_t = {item['vt']:.3f} THz", unsafe_allow_html=True)
                    if c_btn.button("X", key=f"rm_t7_vt_{i}"):
                        st.session_state.t7_cs_vts.pop(i)
                        st.rerun()
            else:
                st.info("Apply the filter to enable slicing.")

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("💾 Save Parameters to Config", width="stretch", key="t7_save"):
                base_dir = os.path.dirname(st.session_state.base_name)
                config_path = os.path.join(base_dir, "analysis_config.json")
                config_data = get_formatted_config_dict(st.session_state)
                try:
                    with open(config_path, 'w') as f:
                        json.dump(config_data, f, indent=4)
                    st.success(f"Saved successfully to `{os.path.basename(config_path)}`!")
                except Exception as e:
                    st.error(f"Failed to save config: {e}")
        
        with col_plot:
            scan = st.session_state.scan
            st.markdown("**2D Gaussian Filter Parameters**")
            c_f1, c_f2, c_f3, c_f4 = st.columns(4)
            st.session_state['gauss_center_t'] = c_f1.number_input("Center Probe Freq (THz)", value=float(st.session_state['gauss_center_t']), step=0.1)
            st.session_state['gauss_center_tau'] = c_f2.number_input("Center Excitation Freq (THz)", value=float(st.session_state['gauss_center_tau']), step=0.1)
            st.session_state['gauss_fwhm_t'] = c_f3.number_input("FWHM Probe Freq (THz)", value=float(st.session_state['gauss_fwhm_t']), step=0.1)
            st.session_state['gauss_fwhm_tau'] = c_f4.number_input("FWHM Excitation Freq (THz)", value=float(st.session_state['gauss_fwhm_tau']), step=0.1)
            st.divider()
            
            if compute_filter_btn:
                with st.spinner("Applying Gaussian Filter and Computing TF Map..."):
                    filtered_df = apply_2d_gaussian_filter(scan, st.session_state['gauss_center_t'], st.session_state['gauss_center_tau'], st.session_state['gauss_fwhm_t'], st.session_state['gauss_fwhm_tau'])
                    st.session_state.scan.filtered_df = filtered_df
                    w_type_backend = ('tukey', 0.5) if st.session_state['t7_fft_win'] == 'tukey (alpha=0.5)' else st.session_state['t7_fft_win']
                    pad_p2 = int(st.session_state['t7_fft_pad'])
                    t7_1d_amp_df, t7_1d_phase_df = do_fft_all_taus(filtered_df, window=w_type_backend, min_time=st.session_state['t7_fft_min_t'], max_time=st.session_state['t7_fft_max_t'], pad_power2=pad_p2)
                    t7_1d_df = pd.concat([t7_1d_amp_df.iloc[:,0], t7_1d_amp_df.iloc[:,1:] * np.exp(-1J*t7_1d_phase_df.iloc[:,1:])], axis=1)
                    st.session_state.scan.filtered_tf_df = t7_1d_df
                    
                    fft_B_win_amp_df_t7, fft_B_win_phase_df_t7 = do_fft_all_taus(scan.B, window=w_type_backend, min_time=st.session_state['t7_fft_min_t'], max_time=st.session_state['t7_fft_max_t'], pad_power2=pad_p2)
                    scan.fft_B_avg_t7 = pd.concat([fft_B_win_amp_df_t7.iloc[:,0], fft_B_win_amp_df_t7.iloc[:,1:] * np.exp(-1J*fft_B_win_phase_df_t7.iloc[:,1:])], axis=1).drop(columns='freq').values.mean(axis=1)
                    fft_A_win_amp_df_t7, fft_A_win_phase_df_t7 = do_fft_all_taus(scan.A, window=w_type_backend, min_time=st.session_state['t7_fft_min_t'], max_time=st.session_state['t7_fft_max_t'], pad_power2=pad_p2)
                    scan.fft_A_avg_t7 = pd.concat([fft_A_win_amp_df_t7.iloc[:,0], fft_A_win_amp_df_t7.iloc[:,1:] * np.exp(-1J*fft_A_win_phase_df_t7.iloc[:,1:])], axis=1).drop(columns='freq').values.mean(axis=1) # Remove average here

            if hasattr(scan, 'filtered_df') and scan.filtered_df is not None:
                # --- MAPS ---
                c_top_left, c_top_right = st.columns(2)
                with c_top_left:
                    ct, ctau, fwhm_t, fwhm_tau = st.session_state['gauss_center_t'], st.session_state['gauss_center_tau'], st.session_state['gauss_fwhm_t'], st.session_state['gauss_fwhm_tau']
                    fig_2d = plotly_2d_fft(scan.ft_data, scan.freq_t, scan.freq_tau, title='2D FFT Reference', vmin=0, vmax=float(np.nanmax(np.abs(scan.ft_data))), cmap='jet', log_scale=False, value_to_plot='Amplitude', plot_guidelines=False, x_max=max_p_freq, y_max=st.session_state['t5_y_max'])
                    fig_2d.add_shape(type="circle", x0=ct - fwhm_t/2.0, y0=ctau - fwhm_tau/2.0, x1=ct + fwhm_t/2.0, y1=ctau + fwhm_tau/2.0, line=dict(color="white", width=2, dash="dash"))
                    st.plotly_chart(fig_2d, width="stretch")
                
                with c_top_right:
                    # Apply filter to 2D FFT for visualization
                    Freq_t, Freq_tau = np.meshgrid(scan.freq_t, scan.freq_tau)
                    sigma_t = fwhm_t / 2.3548200450309493 if fwhm_t > 0 else 1e-10
                    sigma_tau = fwhm_tau / 2.3548200450309493 if fwhm_tau > 0 else 1e-10
                    G = np.exp(-0.5 * ((Freq_t - ct)**2 / sigma_t**2 + (Freq_tau - ctau)**2 / sigma_tau**2))
                    G += np.exp(-0.5 * ((Freq_t + ct)**2 / sigma_t**2 + (Freq_tau + ctau)**2 / sigma_tau**2))
                    filtered_ft_data = scan.ft_data * G
                    
                    fig_2d_filt = plotly_2d_fft(filtered_ft_data, scan.freq_t, scan.freq_tau, title='Filtered 2D FFT', vmin=0, vmax=float(np.nanmax(np.abs(scan.ft_data))), cmap='jet', log_scale=False, value_to_plot='Amplitude', plot_guidelines=False, x_max=max_p_freq, y_max=st.session_state['t5_y_max'])
                    st.plotly_chart(fig_2d_filt, width="stretch")

                st.divider()
                
                # --- BOTTOM LEFT: Filtered Time-Time Map ---
                c_bot_left, c_bot_right = st.columns(2)
                with c_bot_left:
                    tt_data = scan.filtered_df; tt_max = float(np.max(np.abs(tt_data.drop(columns='time').values)))
                    fig_tt = plotly_2d_map_simple(tt_data, "Filtered Time-Time Map", vmin=-tt_max, vmax=tt_max)
                    st.plotly_chart(fig_tt, width="stretch")

                # --- BOTTOM RIGHT: Filtered Time-Freq Map ---
                with c_bot_right:
                    if hasattr(scan, 'filtered_tf_df') and scan.filtered_tf_df is not None:
                        z_comp_t7 = scan.filtered_tf_df.drop(columns='freq').values.T
                        freqs_t7 = scan.filtered_tf_df['freq'].values
                        taus_t7 = scan.filtered_tf_df.columns[1:].astype(float)
                        
                        norm_ch = 'A' if norm_tf_method == 'A-pulse' else 'B' if norm_tf_method == 'B-pulse' else None
                        if norm_ch:
                            avg_fft_t7 = getattr(scan, f'fft_{norm_ch}_avg_t7', None)
                            if avg_fft_t7 is not None:
                                conj = np.conj(avg_fft_t7)[np.newaxis, :]
                                mag_sq = (np.abs(avg_fft_t7)**2)[np.newaxis, :]
                                z_complex = 2 * (z_comp_t7 * conj) / mag_sq
                                tf_title = f'Filtered Time-Freq Map (Normalized {t7_vtoplot})'
                            else:
                                z_complex = z_comp_t7
                                tf_title = f'Filtered Time-Freq Map ({t7_vtoplot})'
                        else:
                            z_complex = z_comp_t7
                            tf_title = f'Filtered Time-Freq Map ({t7_vtoplot})'
                            
                        if t7_vtoplot == 'Amplitude': z_final = np.abs(z_complex)
                        elif t7_vtoplot == 'Real': z_final = np.real(z_complex)
                        elif t7_vtoplot == 'Imaginary': z_final = np.imag(z_complex)
                        elif t7_vtoplot == 'Phase': z_final = np.angle(z_complex)

                        c_tf_plot, c_tf_ctrl = st.columns([8.5, 1.5])
                        with c_tf_ctrl:
                            st.markdown("<br><br>", unsafe_allow_html=True)
                            v_mx = st.number_input("vmax", value=float(np.nanmax(np.abs(z_final))), step=0.1, key="t7_tf_vmax")
                            v_mn = st.number_input("vmin", value=-v_mx if t7_vtoplot in ['Real', 'Imaginary'] else 0.0, step=0.1, key="t7_tf_vmin")
                        with c_tf_plot:
                            fig_tf = go.Figure(data=go.Heatmap(
                                z=z_final, x=freqs_t7, y=taus_t7, 
                                colorscale=get_plotly_cmap('bwr' if t7_vtoplot in ['Real', 'Imaginary'] else 'jet'), zmin=v_mn, zmax=v_mx,
                                hovertemplate="ν_t: %{x:.2f} THz<br>τ: %{y:.2f} ps<br>Value: %{z:.4f}<extra></extra>"
                            ))
                            
                            # Draw slice lines on the map
                            for item in st.session_state.t7_cs_taus:
                                fig_tf.add_hline(y=item['tau'], line_dash="dash", line_color=item['color'], line_width=2)
                            for item in st.session_state.t7_cs_vts:
                                fig_tf.add_vline(x=item['vt'], line_dash="dash", line_color=item['color'], line_width=2)
                                
                            fig_tf.update_layout(title=tf_title, xaxis_title="Probe frequency ν_t (THz)", yaxis_title="Excitation delay τ (ps)", height=450, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
                            fig_tf.update_xaxes(range=[0, max_p_freq])
                            st.plotly_chart(fig_tf, width="stretch")

                # --- 1D TIME-FREQ CROSS SECTIONS ---
                if hasattr(scan, 'filtered_tf_df') and scan.filtered_tf_df is not None:
                    if st.session_state.t7_cs_taus or st.session_state.t7_cs_vts:
                        st.divider()
                        st.markdown("**1D Cross Sections**")
                        
                        y_axis_lbl = f"Normalized {t7_vtoplot} (a.u.)" if norm_tf_method != 'None' else f"{t7_vtoplot} (a.u.)"
                        
                        # Plot Tau (Horizontal) Slices
                        if st.session_state.t7_cs_taus:
                            fig_t7_tau = go.Figure()
                            export_dict_tau = {'Frequency (THz)': freqs_t7}
                            
                            for item in st.session_state.t7_cs_taus:
                                t_val = item['tau']
                                idx_m = np.argmin(np.abs(taus_t7 - t_val))
                                y_slice = z_final[idx_m, :]
                                fig_t7_tau.add_trace(go.Scatter(
                                    x=freqs_t7, y=y_slice, mode='lines', name=f"τ = {t_val} ps", line=dict(color=item['color'], width=2)
                                ))
                                export_dict_tau[f"tau_{t_val}ps"] = y_slice
                                
                            fig_t7_tau.update_layout(title="Spectra (Constant Delay τ)", xaxis_title="Probe frequency ν_t (THz)", yaxis_title=y_axis_lbl, height=350, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified")
                            fig_t7_tau.update_xaxes(range=[0, max_p_freq])
                            st.plotly_chart(fig_t7_tau, width="stretch")

                            # Export Tau
                            csv_tau = pd.DataFrame(export_dict_tau).to_csv(index=False)
                            c_eta1, c_eta2, _ = st.columns([1.2, 1.2, 4])
                            c_eta1.download_button("💾 Save Spectra", csv_tau, f"TF_Spectra_{t7_vtoplot}.csv", "text/csv", key="btn_t7_save_tau")
                            with c_eta2: 
                                with st.popover("📋 Copy Spectra"): st.code(csv_tau, language="text")

                        # Plot Vt (Vertical) Slices
                        if st.session_state.t7_cs_vts:
                            st.markdown("<br>", unsafe_allow_html=True)
                            fig_t7_vt = go.Figure()
                            export_dict_vt = {'Delay (ps)': taus_t7}
                            
                            for item in st.session_state.t7_cs_vts:
                                v_val = item['vt']
                                idx_m = np.argmin(np.abs(freqs_t7 - v_val))
                                x_slice = z_final[:, idx_m]
                                fig_t7_vt.add_trace(go.Scatter(
                                    x=taus_t7, y=x_slice, mode='lines', name=f"ν_t = {v_val:.3f} THz", line=dict(color=item['color'], width=2)
                                ))
                                export_dict_vt[f"vt_{v_val:.3f}THz"] = x_slice
                                
                            fig_t7_vt.update_layout(title="Kinetics (Constant Frequency ν_t)", xaxis_title="Excitation delay τ (ps)", yaxis_title=y_axis_lbl, height=350, template="plotly_white", margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified")
                            st.plotly_chart(fig_t7_vt, width="stretch")

                            # Export Vt
                            csv_vt = pd.DataFrame(export_dict_vt).to_csv(index=False)
                            c_evt1, c_evt2, _ = st.columns([1.2, 1.2, 4])
                            c_evt1.download_button("💾 Save Kinetics", csv_vt, f"TF_Kinetics_{t7_vtoplot}.csv", "text/csv", key="btn_t7_save_vt")
                            with c_evt2: 
                                with st.popover("📋 Copy Kinetics"): st.code(csv_vt, language="text")
                    else:
                        st.info("Add a slice from the left panel to display 1D cross sections here.")

# ==========================================
# TAB 8: FFT Explorer
# ==========================================
with tab8:
    st.header("8. FFT Explorer")
    if st.session_state.scan is None or getattr(st.session_state.scan, 'ft_data', None) is None:
        st.info("Please compute the 2D FFT in Tab 5 first.")
    else:
        # --- DYNAMIC DEFAULTS FOR nuA, nuB ---
        scan = st.session_state.scan
        
        # We calculate this once and reuse it for peaks and for the plot at the bottom
        # Use a composite key to detect if we need to recompute (scan + window params)
        current_config_id = (id(scan), 
                             st.session_state.get('fft_window_type'), 
                             st.session_state.get('fft_min_time'), 
                             st.session_state.get('fft_max_time'), 
                             st.session_state.get('fft_pad_p2'))
        
        if st.session_state.get('tab8_config_id') != current_config_id:
            taus = scan.A.columns[1:].astype(float)
            tau0_idx = np.argmin(np.abs(taus - 0.0))
            col_match = scan.A.columns[tau0_idx + 1]

            data_B_arr = np.array([scan.B['time'].values, scan.B[col_match].values])
            data_A_arr = np.array([scan.A['time'].values, scan.A[col_match].values])

            w_type = st.session_state.get('fft_window_type', 'hann')
            w_type_backend = ('tukey', 0.5) if w_type == 'tukey (alpha=0.5)' else w_type

            fft_B_arr = do_fft(data_B_arr, window=w_type_backend, 
                                min_time=st.session_state.get('fft_min_time', -6.0), 
                                max_time=st.session_state.get('fft_max_time', 6.0), 
                                pad_power2=st.session_state.get('fft_pad_p2', 1))
            fft_A_arr = do_fft(data_A_arr, window=w_type_backend, 
                                min_time=st.session_state.get('fft_min_time', -6.0), 
                                max_time=st.session_state.get('fft_max_time', 6.0), 
                                pad_power2=st.session_state.get('fft_pad_p2', 1))
            
            st.session_state['tab8_fft_A_tau0'] = fft_A_arr
            st.session_state['tab8_fft_B_tau0'] = fft_B_arr
            st.session_state['tab8_config_id'] = current_config_id
            
            # Find peak in positive frequency range
            freqs = fft_A_arr[0]
            pos_mask = freqs > 0
            
            idx_A = np.argmax(fft_A_arr[1][pos_mask])
            st.session_state['tab8_nuA_peak'] = float(freqs[pos_mask][idx_A])
            
            idx_B = np.argmax(fft_B_arr[1][pos_mask])
            st.session_state['tab8_nuB_peak'] = float(freqs[pos_mask][idx_B])
        
        fft_A_arr = st.session_state['tab8_fft_A_tau0']
        fft_B_arr = st.session_state['tab8_fft_B_tau0']

        c_freq1, c_freq2, c_inter = st.columns([1, 1, 4])
        nuA = c_freq1.number_input(r"$\nu_A$ (THz)", value=st.session_state.get('tab8_nuA_peak', 1.0), step=0.1, key="tab8_nuA")
        nuB = c_freq2.number_input(r"$\nu_B$ (THz)", value=st.session_state.get('tab8_nuB_peak', 0.5), step=0.1, key="tab8_nuB")

        with c_inter:
            st.write("**Interactions to Overlay:**")
            chi_cols = st.columns(5)
            orders = ["chi2", "chi3", "chi4", "chi5", "chi7"]
            labels = ["χ⁽²⁾", "χ(³)", "χ⁽⁴⁾", "χ⁽⁵⁾", "χ⁽⁷⁾"]
            colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"] 

            selected_orders = []
            for i, (ord_id, lbl) in enumerate(zip(orders, labels)):
                default_val = True if ord_id == "chi3" else False
                if chi_cols[i].checkbox(lbl, value=default_val, key=f"tab8_check_{ord_id}"):
                    selected_orders.append((ord_id, lbl, colors[i]))

        all_points = []
        for ord_id, lbl, col in selected_orders:
            all_points.extend(get_interactions(ord_id, nuA, nuB, lbl, col))

        st.divider()
        st.subheader("2D FFT Interaction Overlay")

        scan = st.session_state.scan
        val_type = st.selectbox("Plot Value", options=['Amplitude', 'Real', 'Imaginary', 'Phase'], key="tab8_vtoplot")
        log_s = st.checkbox("Log Scale", value=False, key="tab8_log")
        cmap8 = st.selectbox("Colormap", options=['jet', 'magma', 'viridis', 'cividis', 'inferno', 'blackbody', 'bwr', 'icefire'], index=0, key="tab8_cmap")
        xmax8 = st.number_input("Max Probe Freq (THz)", value=3.0, step=0.5, key="t8_x_max")

        z_comp = scan.ft_data
        if val_type == 'Amplitude': z_2d = np.abs(z_comp)
        elif val_type == 'Real': z_2d = np.real(z_comp)
        elif val_type == 'Imaginary': z_2d = np.imag(z_comp)
        elif val_type == 'Phase': z_2d = np.angle(z_comp)

        if log_s and val_type != 'Phase':
            z_2d = np.log10(np.where(np.abs(z_2d) > 0, np.abs(z_2d), 1e-10))

        max_2d = float(np.nanmax(np.abs(z_2d))) if not np.isnan(np.nanmax(z_2d)) else 1.0
        min_2d_def = -max_2d if (val_type in['Real', 'Imaginary', 'Phase'] and not log_s) else float(np.nanmin(z_2d))
        max_exc_freq_val = st.session_state['t5_y_max']

        c_p1, c_s1 = st.columns([8.5, 1.5])
        with c_s1:
            vmax_2d = st.number_input("vmax", value=max_2d, step=0.1, key="t8_vmax")
            vmin_2d = st.number_input("vmin", value=min_2d_def, step=0.1, key="t8_vmin")

        with c_p1:
            fig_2d = plotly_2d_fft(z_comp, scan.freq_t, scan.freq_tau, title=f"2D FFT Interaction Explorer", 
                                vmin=vmin_2d, vmax=vmax_2d, cmap=cmap8, 
                                log_scale=log_s, value_to_plot=val_type, plot_guidelines=True,
                                x_max=xmax8, y_max=max_exc_freq_val)

            # Overlay points by order to maintain colors/legend
            # Reversed to ensure smaller orders are plotted on top
            for ord_id, lbl, col in reversed(selected_orders):
                pts = [p for p in all_points if p['color'] == col]
                if pts:
                    fig_2d.add_trace(go.Scatter(
                        x=[p['x'] for p in pts], 
                        y=[p['y'] for p in pts], 
                        mode='markers',
                        marker=dict(
                            color=col, 
                            size=10, 
                            symbol=[p['symbol'] for p in pts], 
                            line=dict(color='white', width=1)
                        ),
                        text=[p['label'] for p in pts],
                        hovertemplate="<b>%{text}</b><br>ν_t: %{x:.2f} THz<br>ν_τ: %{y:.2f} THz<extra></extra>",
                        name=lbl
                    ))

            fig_2d.update_layout(
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="right",
                    x=0.99,
                    bgcolor="rgba(255, 255, 255, 0.5)"
                )
            )
            st.plotly_chart(fig_2d, width="stretch")

        st.divider()
        st.subheader("Linear FFT at τ ~ 0 ps")

        # Reuse pre-calculated FFTs from session state
        fft_A_arr = st.session_state['tab8_fft_A_tau0']
        fft_B_arr = st.session_state['tab8_fft_B_tau0']

        fig_1d = make_subplots(rows=1, cols=1)
        fig_1d.add_trace(go.Scatter(x=fft_B_arr[0], y=fft_B_arr[1], name='B-Pulse FFT', line=dict(color='blue')))
        fig_1d.add_trace(go.Scatter(x=fft_A_arr[0], y=fft_A_arr[1], name='A-Pulse FFT', line=dict(color='red')))

        fig_1d.add_vline(x=nuA, line_dash="dash", line_color="red", annotation_text=r"$\nu_A$", annotation_position="top right")
        fig_1d.add_vline(x=nuB, line_dash="dash", line_color="blue", annotation_text=r"$\nu_B$", annotation_position="top right")

        fig_1d.update_layout(xaxis_title="Frequency (THz)", yaxis_title="FFT Amplitude (a.u.)", 
                                template="plotly_white", hovermode="x unified", height=400)
        fig_1d.update_xaxes(range=[0, xmax8])

        st.plotly_chart(fig_1d, width="stretch")

# ==========================================
# TAB 9: Output Summary
# ==========================================
with tab9:
    st.header("9. Output Summary Report")
    if st.session_state.scan is None:
        st.info("Please load data in Tab 1 first.")
    else:
        st.subheader("Select Plots to Include in PDF")

        c1, c2 = st.columns(2)
        with c1:
            inc_t1_grid = st.checkbox("Tab 1: 2x2 Grid (Time-Time)", value=True)
            inc_tds_time = st.checkbox("Tab 2: Time-domain and Spectrum", value=True)
            inc_win_nl = st.checkbox("Tab 4: Windowed NL (Time-Time)", value=True)
            inc_fft_2d = st.checkbox("Tab 5: 2D FFT Map", value=True)
            inc_projections = st.checkbox("Tab 5: 2D FFT Projections", value=False)
        with c2:
            inc_tf_map = st.checkbox("Tab 5: Time-Freq Map", value=False)
            inc_cross_sections = st.checkbox("Tab 6: 2D Cross Sections", value=False)
            inc_gauss_filt = st.checkbox("Tab 7: Filtered Maps", value=False)
            inc_fft_explorer = st.checkbox("Tab 8: FFT Explorer", value=False)

        report_name = st.text_input("Report Filename", value=f"Summary_{os.path.basename(st.session_state.base_name)}.pdf")

        if st.button("🚀 Generate PDF Summary", type="primary", width="stretch"):
            with st.spinner("Generating PDF report... This may take a few seconds."):
                try:
                    pdf = FPDF()
                    pdf.set_auto_page_break(auto=True, margin=15)

                    # Title Page
                    pdf.add_page()
                    pdf.set_font("Arial", 'B', 16)
                    pdf.cell(200, 10, txt="2D THZ ANALYSIS SUMMARY REPORT", ln=True, align='C')
                    pdf.set_font("Arial", size=12)
                    pdf.cell(200, 10, txt=f"Dataset: {os.path.basename(st.session_state.base_name)}", ln=True, align='C')
                    pdf.cell(200, 10, txt=f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
                    pdf.ln(10)

                    # Metadata
                    pdf.set_font("Arial", 'B', 12)
                    pdf.cell(200, 10, txt="Experiment Metadata:", ln=True)
                    pdf.set_font("Arial", size=10)
                    for k, v in st.session_state.scan.metadata.items():
                        line = f"{k}: {v}".encode('latin-1', 'replace').decode('latin-1')
                        pdf.multi_cell(0, 6, txt=line)
                    pdf.ln(10)

                    # --- Helper to add plotly to PDF ---
                    def add_plotly_to_pdf(fig, title, pdf_obj):
                        tmp_img = f"tmp_{np.random.randint(10000)}.png"
                        fig.write_image(tmp_img, scale=2)
                        pdf_obj.add_page()
                        pdf_obj.set_font("Arial", 'B', 14)
                        pdf_obj.cell(200, 10, txt=title, ln=True, align='C')
                        pdf_obj.image(tmp_img, x=10, y=30, w=190)
                        os.remove(tmp_img)

                    scan = st.session_state.scan

                    # Tab 1: 2x2 Grid
                    if inc_t1_grid:
                        fig_t1 = plotly_2x2_grid(scan, title=f"Raw 2D Data: {os.path.basename(st.session_state.base_name)}", 
                                                 min_t=st.session_state.t1_min_t, max_t=st.session_state.t1_max_t, vmax=st.session_state.t1_vmax)
                        add_plotly_to_pdf(fig_t1, "Tab 1: 2x2 Time-Domain Grid", pdf)

                    # Tab 2: Time domain & Spectrum
                    if inc_tds_time:
                        taus = scan.A.columns[1:].astype(float)
                        selected_tau = st.session_state.get('tab2_tau', taus[0])
                        col_match =[c for c in scan.A.columns[1:] if abs(float(c) - selected_tau) < 1e-5][0]
                        data_B_arr = np.array([scan.B['time'] , scan.B[col_match]])
                        data_A_arr = np.array([scan.A['time'] , scan.A[col_match]])

                        w_type = st.session_state['fft_window_type']
                        w_type_backend = ('tukey', 0.5) if w_type == 'tukey (alpha=0.5)' else w_type

                        fft_B_arr = do_fft(data_B_arr, window=w_type_backend, 
                                            min_time=st.session_state['fft_min_time'], 
                                            max_time=st.session_state['fft_max_time'], 
                                            pad_power2=st.session_state['fft_pad_p2'])
                        fft_A_arr = do_fft(data_A_arr, window=w_type_backend, 
                                            min_time=st.session_state['fft_min_time'], 
                                            max_time=st.session_state['fft_max_time'], 
                                            pad_power2=st.session_state['fft_pad_p2'])

                        log_y = st.session_state.get('tab2_log_y', True)
                        max_f = st.session_state.get('tab2_max_f', 4.0)

                        fig_tab2 = plotly_spectrum(data_B_arr, fft_B_arr, data_A_arr, fft_A_arr, selected_tau, "report", log_y, max_f)
                        add_plotly_to_pdf(fig_tab2, f"Time-Domain & Spectrum (tau = {selected_tau} ps)", pdf)

                    # Tab 4: Windowed NL
                    if inc_win_nl and hasattr(scan, 'windowed'):
                        vmax4 = st.session_state.get('t4_vmax', 0.1)
                        fig_tab4 = plotly_2d_map_simple(scan.windowed, "Windowed Nonlinear Signal", vmin=-vmax4, vmax=vmax4)
                        add_plotly_to_pdf(fig_tab4, "Windowed Nonlinear Data (Time-Time)", pdf)

                    # Tab 5: 2D FFT Map
                    if inc_fft_2d and hasattr(scan, 'ft_data'):
                        val_type = st.session_state.get('tab5_vtoplot', 'Amplitude')
                        log_s = st.session_state.get('tab5_log', False)
                        cmap5 = st.session_state.get('tab5_cmap', 'jet')
                        xmax5 = st.session_state.get('t5_x_max', 3.0)
                        norm_meth = st.session_state.get('tab5_norm', 'None')

                        vmax_key = f"t5_vmax1_{val_type}_{log_s}"
                        vmin_key = f"t5_vmin1_{val_type}_{log_s}"
                        vmax5 = st.session_state.get(vmax_key, 1.0)
                        vmin5 = st.session_state.get(vmin_key, 0.0)

                        z_comp = scan.ft_data
                        norm_ch = 'A' if 'A-pulse' in norm_meth else 'B' if 'B-pulse' in norm_meth else None
                        if norm_ch and 'FFT' in norm_meth:
                            avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                            if avg_fft is not None:
                                mapped = get_mapped_1d_fft(scan, avg_fft)
                                conj = np.conj(mapped)[np.newaxis, :]
                                mag_sq = (np.abs(mapped)**2)[np.newaxis, :]
                                z_comp = 2 * (z_comp * conj) / mag_sq
                        elif norm_ch and 'Power' in norm_meth:
                            avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                            if avg_fft is not None:
                                scalar_norm = np.sum(np.abs(avg_fft))
                                z_comp = z_comp / scalar_norm

                        fig_tab5_2d = plotly_2d_fft(z_comp, scan.freq_t, scan.freq_tau, f"2D FFT ({val_type})", 
                                                    vmin=vmin5, vmax=vmax5, 
                                                    cmap=cmap5, log_scale=log_s, value_to_plot=val_type, 
                                                    plot_guidelines=True, x_max=xmax5, y_max=st.session_state.get('t5_y_max'))
                        add_plotly_to_pdf(fig_tab5_2d, f"2D FFT Magnitude ({val_type})", pdf)

                    # Tab 5: Projections
                    if inc_projections and hasattr(scan, 'ft_data'):
                        val_type = st.session_state.get('tab5_vtoplot', 'Amplitude')
                        log_s = st.session_state.get('tab5_log', False)
                        xmax5 = st.session_state.get('t5_x_max', 3.0)
                        norm_meth = st.session_state.get('tab5_norm', 'None')

                        freq_t_pos, proj_probe, proj_exc = get_2d_projections(scan, val_type, norm_method=norm_meth)

                        if log_s and val_type != 'Phase':
                            proj_probe = np.log10(np.where(np.abs(proj_probe) > 0, np.abs(proj_probe), 1e-10))
                            proj_exc = np.log10(np.where(np.abs(proj_exc) > 0, np.abs(proj_exc), 1e-10))

                        fig_proj = make_subplots(rows=1, cols=2, subplot_titles=["Probe Freq Projection", "Excitation Freq Projection"])
                        fig_proj.add_trace(go.Scatter(x=freq_t_pos, y=proj_probe, name='Probe Proj', line=dict(color='purple')), row=1, col=1)
                        fig_proj.add_trace(go.Scatter(x=scan.freq_tau, y=proj_exc, name='Excitation Proj', line=dict(color='green')), row=1, col=2)

                        y_lbl = f"Summed {val_type}" + (" (log)" if log_s else "")
                        fig_proj.update_xaxes(title_text="Probe Frequency (THz)", range=[0, xmax5], row=1, col=1)
                        fig_proj.update_yaxes(title_text=y_lbl, row=1, col=1)
                        fig_proj.update_yaxes(title_text=y_lbl, row=1, col=2)
                        fig_proj.update_layout(template="plotly_white")
                        add_plotly_to_pdf(fig_proj, "2D FFT Projections", pdf)

                    # Tab 5: Time-Freq Map
                    if inc_tf_map and hasattr(scan, 'ft_1d_df'):
                        val_type = st.session_state.get('tab5_vtoplot', 'Amplitude')
                        log_s = st.session_state.get('tab5_log', False)
                        cmap5 = st.session_state.get('tab5_cmap', 'jet')
                        xmax5 = st.session_state.get('t5_x_max', 3.0)
                        norm_meth = st.session_state.get('tab5_norm', 'None')

                        vmax_key = f"t5_vmax2_{val_type}_{log_s}"
                        vmin_key = f"t5_vmin2_{val_type}_{log_s}"
                        vmax5_tf = st.session_state.get(vmax_key, 1.0)
                        vmin5_tf = st.session_state.get(vmin_key, 0.0)

                        temp_df = scan.ft_1d_df.copy()
                        norm_ch = 'A' if 'A-pulse' in norm_meth else 'B' if 'B-pulse' in norm_meth else None
                        if norm_ch and 'FFT' in norm_meth:
                            avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                            if avg_fft is not None:
                                conj = np.conj(avg_fft)[:, np.newaxis]
                                mag_sq = (np.abs(avg_fft)**2)[:, np.newaxis]
                                cols = temp_df.columns.drop('freq')
                                temp_df[cols] = (temp_df[cols].values * conj) / mag_sq
                        elif norm_ch and 'Power' in norm_meth:
                            avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                            if avg_fft is not None:
                                scalar_norm = np.sum(np.abs(avg_fft))
                                cols = temp_df.columns.drop('freq')
                                temp_df[cols] = temp_df[cols].values / scalar_norm

                        fig_tf = plotly_time_freq_map(temp_df, "Time-Frequency Map", cmap=cmap5, 
                                                    vmin=vmin5_tf, vmax=vmax5_tf, log_scale=log_s, 
                                                    value_to_plot=val_type, x_max=xmax5)
                        add_plotly_to_pdf(fig_tf, "Time-Frequency Map", pdf)

                    # Tab 6: Cross Sections
                    if inc_cross_sections and st.session_state.cs_lines:
                        x_axis6 = st.session_state.get('tab6_x_axis', "Probe Frequency (ν_t)")
                        y_axis6 = st.session_state.get('tab6_y_axis', "Amplitude")
                        norm_meth6 = st.session_state.get('tab6_norm', 'None')

                        z_comp_cs = scan.ft_data
                        norm_ch = 'A' if 'A-pulse' in norm_meth6 else 'B' if 'B-pulse' in norm_meth6 else None
                        if norm_ch and 'FFT' in norm_meth6:
                            avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                            if avg_fft is not None:
                                mapped = get_mapped_1d_fft(scan, avg_fft)
                                conj = np.conj(mapped)[np.newaxis, :]
                                mag_sq = (np.abs(mapped)**2)[np.newaxis, :]
                                z_comp_cs = 2 * (z_comp_cs * conj) / mag_sq
                        elif norm_ch and 'Power' in norm_meth6:
                            avg_fft = getattr(scan, f'fft_{norm_ch}_avg', None)
                            if avg_fft is not None:
                                scalar_norm = np.sum(np.abs(avg_fft))
                                z_comp_cs = z_comp_cs / scalar_norm

                        fig_cs = plotly_cross_sections(scan, z_comp_cs, st.session_state.cs_lines, x_axis6, y_axis6)
                        add_plotly_to_pdf(fig_cs, f"2D FFT Cross Sections ({y_axis6})", pdf)

                    # Tab 7: Gaussian Filtered
                    if inc_gauss_filt:
                        if hasattr(scan, 'filtered_df'):
                            vmax7 = st.session_state.get('t7_vmax2', 0.1)
                            fig_filt = plotly_2d_map_simple(scan.filtered_df, "Filtered Nonlinear Signal", vmin=-vmax7, vmax=vmax7)
                            add_plotly_to_pdf(fig_filt, "Gaussian Filtered Data (Time-Time)", pdf)

                        if hasattr(scan, 'filtered_tf_df') and scan.filtered_tf_df is not None:
                            val_type = st.session_state.get('t7_vtoplot', 'Amplitude')
                            norm_meth = st.session_state.get('t7_norm_method', 'None')
                            xmax7 = st.session_state.get('t7_x_max', 3.0)

                            vmax_key = f"t7_vmax3_{norm_meth}_{val_type}"
                            vmin_key = f"t7_vmin3_{norm_meth}_{val_type}"
                            vmax7_tf = st.session_state.get(vmax_key, 1.0)
                            vmin7_tf = st.session_state.get(vmin_key, 0.0)

                            z_comp_1d = scan.filtered_tf_df.drop(columns='freq').values.T
                            norm_ch = 'A' if norm_meth == 'A-pulse' else 'B' if norm_meth == 'B-pulse' else None
                            if norm_ch:
                                avg_fft_t7 = getattr(scan, f'fft_{norm_ch}_avg_t7', None)
                                if avg_fft_t7 is not None:
                                    conj = np.conj(avg_fft_t7)[np.newaxis, :]
                                    mag_sq = (np.abs(avg_fft_t7)**2)[np.newaxis, :]
                                    z_complex = 2 * (z_comp_1d * conj) / mag_sq
                                else: z_complex = z_comp_1d
                            else: z_complex = z_comp_1d

                            if val_type == 'Amplitude': z_1d = np.abs(z_complex)
                            elif val_type == 'Real': z_1d = np.real(z_complex)
                            elif val_type == 'Imaginary': z_1d = np.imag(z_complex)
                            elif val_type == 'Phase': z_1d = np.angle(z_complex)

                            tf_cmap = 'bwr' if val_type in ['Real', 'Imaginary'] else 'icefire' if val_type == 'Phase' else 'jet'

                            temp_tf_df = scan.filtered_tf_df.copy()
                            fig_tf = go.Figure(data=go.Heatmap(
                                z=z_1d, x=temp_tf_df['freq'].values, y=temp_tf_df.columns[1:].astype(float),
                                colorscale=get_plotly_cmap(tf_cmap), zmin=vmin7_tf, zmax=vmax7_tf
                            ))
                            for item in st.session_state.t7_cs_taus:
                                if isinstance(item, dict):
                                    fig_tf.add_hline(y=item['tau'], line_dash="dash", line_color=item['color'], line_width=2)

                            fig_tf.update_layout(title="Filtered Time-Freq Map", xaxis_title="Probe frequency ν_t (THz)", yaxis_title="Excitation delay τ (ps)", template="plotly_white")
                            fig_tf.update_xaxes(range=[0, xmax7])
                            add_plotly_to_pdf(fig_tf, f"Filtered Time-Frequency Map ({val_type})", pdf)

                            # --- NEW: Filtered 2D FFT Map ---
                            ct = st.session_state.get('gauss_center_t', 0.0)
                            ctau = st.session_state.get('gauss_center_tau', 0.0)
                            fwhm_t = st.session_state.get('gauss_fwhm_t', 1.0)
                            fwhm_tau = st.session_state.get('gauss_fwhm_tau', 1.0)

                            Freq_t, Freq_tau = np.meshgrid(scan.freq_t, scan.freq_tau)
                            sigma_t = fwhm_t / 2.3548200450309493 if fwhm_t > 0 else 1e-10
                            sigma_tau = fwhm_tau / 2.3548200450309493 if fwhm_tau > 0 else 1e-10
                            G = np.exp(-0.5 * ((Freq_t - ct)**2 / sigma_t**2 + (Freq_tau - ctau)**2 / sigma_tau**2))
                            G += np.exp(-0.5 * ((Freq_t + ct)**2 / sigma_t**2 + (Freq_tau + ctau)**2 / sigma_tau**2))

                            filtered_ft_data = scan.ft_data * G
                            vmax_2d_filt = st.session_state.get('t7_vmax1', 1.0)
                            vmin_2d_filt = st.session_state.get('t7_vmin1', 0.0)

                            fig_2d_filt = plotly_2d_fft(filtered_ft_data, scan.freq_t, scan.freq_tau, title='Filtered 2D FFT', 
                                                vmin=vmin_2d_filt, vmax=vmax_2d_filt, cmap='jet', 
                                                log_scale=False, value_to_plot='Amplitude', plot_guidelines=False,
                                                x_max=xmax7, y_max=st.session_state.get('t5_y_max'))
                            add_plotly_to_pdf(fig_2d_filt, "Filtered 2D FFT Map", pdf)

                            if st.session_state.t7_cs_taus:
                                fig_t7_cs = go.Figure()
                                freqs = temp_tf_df['freq'].values
                                for item in st.session_state.t7_cs_taus:
                                    t_val = item['tau']
                                    col_match = [c for c in temp_tf_df.columns[1:] if abs(float(c) - t_val) < 1e-5][0]
                                    col_idx = list(temp_tf_df.columns[1:]).index(col_match)
                                    fig_t7_cs.add_trace(go.Scatter(x=freqs, y=z_1d[col_idx, :], mode='lines', name=f"tau = {t_val} ps", line=dict(color=item['color'], width=2)))

                                y_lbl = f"Normalized {val_type}" if norm_meth != 'None' else val_type
                                fig_t7_cs.update_layout(xaxis_title="Probe frequency ν_t (THz)", yaxis_title=y_lbl, template="plotly_white")
                                fig_t7_cs.update_xaxes(range=[0, xmax7])
                                add_plotly_to_pdf(fig_t7_cs, "Filtered Time-Freq Cross Sections", pdf)

                    # Tab 8: FFT Explorer
                    if inc_fft_explorer:
                        val_type = st.session_state.get('tab8_vtoplot', 'Amplitude')
                        log_s = st.session_state.get('tab8_log', False)
                        cmap8 = st.session_state.get('tab8_cmap', 'jet')
                        xmax8 = st.session_state.get('t8_x_max', 3.0)
                        nuA = st.session_state.get('tab8_nuA', 1.0)
                        nuB = st.session_state.get('tab8_nuB', 0.5)

                        vmax_2d = st.session_state.get('t8_vmax', 1.0)
                        vmin_2d = st.session_state.get('t8_vmin', 0.0)

                        z_comp = scan.ft_data
                        fig_2d = plotly_2d_fft(z_comp, scan.freq_t, scan.freq_tau, title="2D FFT Interaction Explorer", 
                                            vmin=vmin_2d, vmax=vmax_2d, cmap=cmap8, 
                                            log_scale=log_s, value_to_plot=val_type, plot_guidelines=True,
                                            x_max=xmax8, y_max=st.session_state.get('t5_y_max'))

                        # Interaction points
                        orders = ["chi2", "chi3", "chi4", "chi5", "chi7"]
                        labels = ["chi(2)", "chi(3)", "chi(4)", "chi(5)", "chi(7)"] # ASCII-safe labels for PDF
                        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"] 
                        
                        all_pts = []
                        for i, (ord_id, lbl) in enumerate(zip(orders, labels)):
                            if st.session_state.get(f"tab8_check_{ord_id}", ord_id == "chi3"):
                                # Use original symbols for points as they render into images
                                pts = get_interactions(ord_id, nuA, nuB, lbl, colors[i])
                                if pts:
                                    fig_2d.add_trace(go.Scatter(
                                        x=[p['x'] for p in pts], y=[p['y'] for p in pts], 
                                        mode='markers', name=lbl,
                                        marker=dict(color=colors[i], size=8, symbol=[p['symbol'] for p in pts])
                                    ))
                        add_plotly_to_pdf(fig_2d, "FFT Explorer: Interaction Overlay", pdf)

                        # Linear FFT at tau=0
                        fft_A_t0 = st.session_state.get('tab8_fft_A_tau0')
                        fft_B_t0 = st.session_state.get('tab8_fft_B_tau0')
                        if fft_A_t0 is not None and fft_B_t0 is not None:
                            fig_1d = make_subplots(rows=1, cols=1)
                            fig_1d.add_trace(go.Scatter(x=fft_B_t0[0], y=fft_B_t0[1], name='B-Pulse FFT', line=dict(color='blue')))
                            fig_1d.add_trace(go.Scatter(x=fft_A_t0[0], y=fft_A_t0[1], name='A-Pulse FFT', line=dict(color='red')))
                            fig_1d.add_vline(x=nuA, line_dash="dash", line_color="red")
                            fig_1d.add_vline(x=nuB, line_dash="dash", line_color="blue")
                            fig_1d.update_layout(xaxis_title="Frequency (THz)", yaxis_title="FFT Amplitude", template="plotly_white")
                            fig_1d.update_xaxes(range=[0, xmax8])
                            add_plotly_to_pdf(fig_1d, "Linear FFT at tau ~ 0 ps", pdf)

                    # Output PDF
                    output_path = os.path.join(os.path.dirname(st.session_state.base_name), report_name)
                    pdf.output(output_path)
                    st.success(f"Report generated successfully! Saved to: `{output_path}`")

                    with open(output_path, "rb") as f:
                        st.download_button(label="📥 Download PDF Report", data=f, file_name=report_name, mime="application/pdf")

                except Exception as e:
                    st.error(f"Failed to generate report: {e}")
                    import traceback
                    st.code(traceback.format_exc())
