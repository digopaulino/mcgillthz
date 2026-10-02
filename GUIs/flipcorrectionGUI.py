import streamlit as st
import pandas as pd
import numpy as np
import os
import subprocess
import sys
import shutil
import re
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
except ImportError as e:
    st.error(f"Import Error: {e}\nEnsure your folder structure matches: parent/mcgillthz/ and parent/GUIs/")
    st.stop()

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Phase Flip Correction (Single File)", layout="wide")
st.title("Phase Flip Correction Tool")

# --- CUSTOM CSS FOR REFINED COMPACTNESS ---
st.markdown("""
    <style>
    /* 1. Sidebar Squeezing */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {
        margin-top: -0.6rem;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        gap: 0.4rem !important;
    }
    [data-testid="stSidebar"] .stButton button {
        height: 1.6rem; padding-top: 0px; padding-bottom: 0px;
        line-height: 1.2; font-size: 0.85rem;
    }
    [data-testid="stSidebar"] .stCheckbox {
        margin-bottom: -1rem;
    }
    .sidebar-header {
        font-size: 0.75rem; font-weight: bold; color: #666; margin-bottom: 2px;
    }

    /* 2. Main Area Squeezing (specifically for the flip list) */
    [data-testid="stExpander"] [data-testid="stHorizontalBlock"] {
        margin-top: -0.5rem !important;
        margin-bottom: -0.2rem !important;
        gap: 0.5rem !important;
        align-items: center;
    }
    [data-testid="stExpander"] p {
        margin-bottom: 0px !important;
        font-size: 1.05rem;
    }
    .flip-header {
        margin-bottom: 10px !important;
        display: block;
        font-weight: bold;
    }
    /* Increase height of selectboxes in these sections */
    [data-testid="stExpander"] .stSelectbox div[data-baseweb="select"] > div {
        height: 2.4rem;
        min-height: 2.4rem;
        padding-top: 2px;
        padding-bottom: 2px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- STATE MANAGEMENT ---
if 'datasets' not in st.session_state:
    st.session_state.datasets = {}
if 'dataset_list' not in st.session_state:
    st.session_state.dataset_list = []
if 'current_base_path' not in st.session_state:
    st.session_state.current_base_path = None

# --- HELPER FUNCTIONS ---
def select_single_file():
    """Opens a native OS file dialog allowing single file selection."""
    script = """
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.attributes('-topmost', True)
root.withdraw()
file_path = filedialog.askopenfilename(
    title="Select a 2D Data File",
    filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
)
print(file_path)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    output = result.stdout.strip()
    return output if output else None

def extract_basename(p):
    """Extracts unique base path from a channel CSV file."""
    return p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')

def get_display_name_simple(p):
    """Label for sidebar display."""
    if 'datasets' not in st.session_state or p not in st.session_state.datasets: 
        return os.path.basename(p)
    data = st.session_state.datasets[p]
    b_name = os.path.basename(p)
    if len(data.get('flips', [])) > 0:
        return f"🔄 {b_name} ({len(data['flips'])} f)"
    return f"✅ {b_name}"

def update_dataset_flags(base_path):
    """Syncs widget state back to the dataset dictionary."""
    if base_path in st.session_state.datasets:
        st.session_state.datasets[base_path]['noisy'] = st.session_state[f"cb_noisy_{base_path}"]
        st.session_state.datasets[base_path]['cleared'] = st.session_state[f"cb_cleared_{base_path}"]

def auto_correct_dataset(base_path, threshold_corr, amp_tolerance=0.5, N=50, scan_orig=None, check_sign_flip=False):
    """Runs the correction pipeline on a single dataset automatically."""
    if scan_orig is None:
        scan_orig = THzExp(base_path, shift_times=True, verbose=False) 
    flip_indices, flip_types = scan_orig.detect_flips(threshold_corr=threshold_corr, amp_tolerance=amp_tolerance, N=N, check_sign_flip=check_sign_flip)
    scan_corrected = THzExp(base_path, shift_times=True, verbose=False)
    taus = scan_orig.A.columns[1:].astype(float)
    
    if len(flip_indices) == 0:
        return {
            'scan_original': scan_orig, 'scan_corrected': scan_corrected,
            'flips': [], 'pending_flips': [],
            'status': f'✅ No flips detected (Corr > {threshold_corr}, Amp < {amp_tolerance}).',
            'is_saved': False, 'noisy': False, 'cleared': False
        }
    else:
        flips_info = []
        pending_flips = []
        for i, t in zip(flip_indices, flip_types):
            if t == 'A':
                # Apply only Method 2 (Analytical Flip) for Type A flips
                scan_corrected.NL, scan_corrected.AB, scan_corrected.A, scan_corrected.B = scan_corrected.correct_flip(i, t, how=2)
                method_used = 2
                def_meth = "Method 2: Analytical Flip"
            else:
                # Use standard check_flip_and_correct for Type B and both
                method_used = scan_corrected.check_flip_and_correct(i, t)
                if method_used == 1:
                    def_meth = "Method 1: Averaging"
                elif method_used == 2:
                    def_meth = "Method 2: Analytical Flip"
                else:
                    def_meth = "Automatic"
            
            flips_info.append({'tau_idx': i, 'type': t, 'how': method_used})
            pending_flips.append({
                'idx': i, 'type': t, 'tau': taus[i], 'selected': True, 'method': def_meth
            })
        return {
            'scan_original': scan_orig, 'scan_corrected': scan_corrected,
            'flips': flips_info, 'pending_flips': pending_flips,
            'status': f'🛠️ Detected {len(flips_info)} potential flips.',
            'is_saved': False, 'noisy': False, 'cleared': False
        }

def plotly_2x2_grid(scan, title):
    """Renders a 2x2 interactive grid using Plotly."""
    fig = make_subplots(rows=2, cols=2, subplot_titles=['AB', 'Nonlinear', 'A', 'B'], 
                        shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.1)
    dfs = [scan.AB, scan.NL, scan.A, scan.B]
    positions = [(1,1), (1,2), (2,1), (2,2)]
    t = dfs[0]['time'].values
    tau = dfs[0].columns[1:].astype(float)
    for i, df in enumerate(dfs):
        data = df.drop(columns='time').values.T
        vmax_abs = np.max(np.abs(data))
        fig.add_trace(go.Heatmap(
            z=data, x=t, y=tau, colorscale='RdBu_r', zmin=-vmax_abs, zmax=vmax_abs,
            coloraxis="coloraxis" if i != 1 else "coloraxis2",
            hovertemplate="Time: %{x:.2f} ps<br>Delay: %{y:.2f} ps<br>Field: %{z:.4f}<extra></extra>"
        ), row=positions[i][0], col=positions[i][1])
    fig.update_layout(
        title_text=title, height=550, template="plotly_white",
        coloraxis=dict(colorscale='RdBu_r', colorbar_x=0.45, colorbar_title="A/B/AB"),
        coloraxis2=dict(colorscale='RdBu_r', colorbar_x=1.0, colorbar_title="NL")
    )
    fig.update_xaxes(title_text="THz time t (ps)", row=2)
    fig.update_yaxes(title_text="Excitation delay τ (ps)", col=1)
    return fig

# --- SIDEBAR: DATA LOADING & GLOBAL NAVIGATION ---
st.sidebar.header("1. Data Loading")
if st.sidebar.button("📁 Browse and Load Data", type="primary", width="stretch"):
    path = select_single_file()
    if path:
        base = extract_basename(path)
        st.session_state.datasets = {} 
        try:
            scan_orig = THzExp(base, shift_times=True, verbose=False)
            scan_corr = THzExp(base, shift_times=True, verbose=False)
            st.session_state.datasets[base] = {
                'scan_original': scan_orig, 'scan_corrected': scan_corr,
                'flips': [], 'pending_flips': [],
                'status': 'Loaded.', 'is_saved': False, 'noisy': False, 'cleared': False
            }
            st.session_state[f"cb_noisy_{base}"] = False
            st.session_state[f"cb_cleared_{base}"] = False
            st.session_state.dataset_list = [base]
            st.session_state.current_base_path = base
            st.session_state.sidebar_selector = base
        except Exception as e:
            st.sidebar.error(f"Failed to load file: {e}")
        st.rerun()

if st.session_state.dataset_list:
    st.sidebar.divider()
    st.sidebar.header("2. Dataset Selection")
    
    h1, h2, h3 = st.sidebar.columns([12, 1, 1], gap="small")
    h2.markdown('<p class="sidebar-header">⚠️</p>', unsafe_allow_html=True)
    h3.markdown('<p class="sidebar-header">🔒</p>', unsafe_allow_html=True)
    
    for base in st.session_state.dataset_list:
        c1, c2, c3 = st.sidebar.columns([12, 1, 1], gap="small")
        is_active = (st.session_state.current_base_path == base)
        if c1.button(get_display_name_simple(base), key=f"btn_sel_{base}", width="stretch", type="primary" if is_active else "secondary"):
            st.session_state.current_base_path = base
            st.rerun()
        c2.checkbox("N", key=f"cb_noisy_{base}", label_visibility="collapsed", on_change=update_dataset_flags, args=(base,))
        c3.checkbox("L", key=f"cb_cleared_{base}", label_visibility="collapsed", on_change=update_dataset_flags, args=(base,))

    st.sidebar.divider()
    st.sidebar.header("3. Export")
    if st.sidebar.button("💾 Overwrite & Backup A,B,AB", width="stretch"):
        base = st.session_state.current_base_path
        data = st.session_state.datasets[base]
        raw_dir = os.path.join(os.path.dirname(base), 'raw_files')
        os.makedirs(raw_dir, exist_ok=True)
        scan_c = data['scan_corrected']
        try:
            for ch in ['A', 'B', 'AB']:
                orig_file = f"{base}_{ch}.csv"
                if os.path.exists(orig_file):
                    raw_file = os.path.join(raw_dir, os.path.basename(orig_file))
                    if not os.path.exists(raw_file): shutil.copy(orig_file, raw_file)
                    with open(orig_file, 'r') as f: header = f.readline().strip()
                    df = getattr(scan_c, ch)
                    np.savetxt(orig_file, df.drop(columns='time').values.T, delimiter=',', header=header, comments='')
            st.sidebar.success("Saved successfully!")
            st.balloons()
        except Exception as e: st.sidebar.error(f"Save failed: {e}")

# --- MAIN ANALYSIS ---
if not st.session_state.current_base_path:
    st.info("👈 Use the sidebar to load a 2D data file.")
else:
    selected_base_path = st.session_state.current_base_path
    data = st.session_state.datasets[selected_base_path]
    is_cleared = st.session_state.get(f"cb_cleared_{selected_base_path}", False)
    
    st.subheader(f"Analyzing: {os.path.basename(selected_base_path)}")
    
    if "No flips" in data['status']: st.success(data['status'])
    elif "🛠️" in data['status']: st.info(data['status'])
    else: st.warning(data['status'])
        
    if data['flips']:
        taus = data['scan_original'].A.columns[1:].astype(float)
        flip_desc = ", ".join([f"τ={taus[f['tau_idx']]}ps ({f['type']})" for f in data['flips']])
        st.write(f"**Current Corrections:** {flip_desc}")
    
    if is_cleared:
        st.warning("🔒 This scan is cleared and locked. Uncheck the lock (🔒) in the sidebar to edit.")

    with st.expander("⚙️ Re-evaluate Flip Detection", expanded=not is_cleared):
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1.2, 1])
        new_thresh = c1.number_input("Min Correlation", value=0.5, step=0.01, min_value=0.0, max_value=1.0, key=f"thresh_{selected_base_path}", disabled=is_cleared)
        new_amp = c2.number_input("Amp Tolerance", value=0.5, step=0.1, key=f"amp_{selected_base_path}", disabled=is_cleared)
        new_N = c3.number_input("Window (N)", value=50, step=5, key=f"N_{selected_base_path}", disabled=is_cleared)
        new_sign = c4.checkbox("Check Sign Flip", value=True, key=f"sign_{selected_base_path}", disabled=is_cleared)
        
        if c5.button("Re-detect", width="stretch", disabled=is_cleared, key=f"redetect_{selected_base_path}"):
            indices, types = data['scan_original'].detect_flips(threshold_corr=new_thresh, amp_tolerance=new_amp, N=new_N, check_sign_flip=new_sign)
            taus = data['scan_original'].A.columns[1:].astype(float)
            pending = []
            for i, t in zip(indices, types):
                def_meth = "Method 2: Analytical Flip" if t == 'A' else "Automatic"
                pending.append({'idx': i, 'type': t, 'tau': taus[i], 'selected': True, 'method': def_meth})
            data['pending_flips'] = pending
            data['status'] = f"Found {len(indices)} potential flips. Select method below."
            st.session_state.datasets[selected_base_path] = data
            st.rerun()
        
        if data.get('pending_flips'):
            st.markdown("<p class='flip-header'>Potential Flips Found:</p>", unsafe_allow_html=True)
            meth_opts = ["Automatic", "Method 1: Averaging", "Method 2: Analytical Flip"]
            for pf in data['pending_flips']:
                r1, r2, r3, r4 = st.columns([1.2, 1, 2.2, 0.6])
                r1.markdown(f"**τ** = `{pf['tau']:.2f}` ps")
                r2.markdown(f"Type: `{pf['type']}`")
                pf['method'] = r3.selectbox("Method", options=meth_opts, index=meth_opts.index(pf.get('method','Automatic')), key=f"meth_{pf['idx']}_{selected_base_path}", label_visibility="collapsed")
                pf['selected'] = r4.checkbox("OK", value=pf.get('selected', True), key=f"pend_{pf['idx']}_{selected_base_path}", label_visibility="collapsed")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🚀 Correct Scan", type="primary", width="stretch"):
                scan_corr = THzExp(selected_base_path, shift_times=True, verbose=False)
                final_flips = []
                for pf in data['pending_flips']:
                    if pf['selected']:
                        if pf['method'] == "Method 1: Averaging":
                            scan_corr.NL, scan_corr.AB, scan_corr.A, scan_corr.B = scan_corr.correct_flip(pf['idx'], pf['type'], how=1)
                            method_used = 1
                        elif pf['method'] == "Method 2: Analytical Flip":
                            scan_corr.NL, scan_corr.AB, scan_corr.A, scan_corr.B = scan_corr.correct_flip(pf['idx'], pf['type'], how=2)
                            method_used = 2
                        else: # Automatic
                            method_used = scan_corr.check_flip_and_correct(pf['idx'], pf['type'])
                        final_flips.append({'tau_idx': pf['idx'], 'type': pf['type'], 'how': method_used})
                data['scan_corrected'] = scan_corr
                data['flips'] = final_flips
                data['pending_flips'] = [] 
                data['status'] = f"🛠️ Manually approved correction applied."
                st.session_state.datasets[selected_base_path] = data
                st.rerun()

    with st.expander("➕ Force Manual Correction", expanded=False):
        c_man1, c_man2, c_man3, c_man4 = st.columns([1.5, 2, 1.5, 1])
        taus_list = data['scan_original'].A.columns[1:].astype(float)
        manual_tau = c_man1.selectbox("Delay τ (ps):", options=taus_list, key=f"manual_tau_{selected_base_path}", disabled=is_cleared)
        manual_how_str = c_man2.selectbox("Method:", options=["1 - Average Adjacent", "2 - Analytical Math"], key=f"manual_how_{selected_base_path}", disabled=is_cleared)
        manual_how = int(manual_how_str.split(" -")[0])
        manual_type = c_man3.selectbox("Flip Type:", options=["both", "A", "B"], key=f"manual_type_{selected_base_path}", disabled=is_cleared)
        if c_man4.button("Apply", width="stretch", key=f"force_btn_{selected_base_path}", disabled=is_cleared):
            tau_idx = list(taus_list).index(manual_tau)
            data['scan_corrected'].NL, data['scan_corrected'].AB, data['scan_corrected'].A, data['scan_corrected'].B = data['scan_corrected'].correct_flip(tau_idx, manual_type, how=manual_how)
            data['flips'].append({'tau_idx': tau_idx, 'type': manual_type, 'how': manual_how})
            data['status'] = f"⚠️ Manual Type {manual_how} applied."
            st.session_state.datasets[selected_base_path] = data
            st.rerun()
    
    st.divider()
    col_bef, col_aft = st.columns(2)
    with col_bef:
        st.markdown("**Original Data**")
        st.plotly_chart(plotly_2x2_grid(data['scan_original'], "Raw Data"), width="stretch")
    with col_aft:
        st.markdown("**Final Data**")
        st.plotly_chart(plotly_2x2_grid(data['scan_corrected'], "Corrected Data"), width="stretch")
