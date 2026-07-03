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
from scipy.interpolate import interp1d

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

# --- CONSTANTS ---
C_LIGHT = 0.299792458 # mm/ps

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="THz 2D Averaging & Correction", layout="wide")
st.title("THz 2D Batch Correction & Averaging")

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
        font-size: 1.05rem; /* Increased font size */
    }
    .flip-header {
        margin-bottom: 10px !important;
        display: block;
        font-weight: bold;
    }
    /* Increase height of selectboxes in these sections */
    [data-testid="stExpander"] .stSelectbox div[data-baseweb="select"] > div {
        height: 2.4rem; /* Increased vertical width/height */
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
if 'averaged_scans' not in st.session_state:
    st.session_state.averaged_scans = {}

# --- HELPER FUNCTIONS ---
def select_multiple_files():
    """Opens a native OS file dialog allowing multiple file selection."""
    script = """
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.attributes('-topmost', True)
root.withdraw()
file_paths = filedialog.askopenfilenames(
    title="Select 2D Data Files to Import",
    filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
)
print("|".join(file_paths))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    output = result.stdout.strip()
    if output:
        return output.split("|")
    return []

def select_file(title="Select a 2D Data File"):
    script = f"""
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.attributes('-topmost', True)
root.withdraw()
file_path = filedialog.askopenfilename(
    title="{title}",
    filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
)
print(file_path)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    return result.stdout.strip()

def extract_basenames(file_paths):
    """Extracts unique base paths and returns them sorted."""
    basenames = set()
    for p in file_paths:
        base = p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')
        basenames.add(base)
    return sorted(list(basenames))

class AveragedScan:
    def __init__(self, a, b, ab, meta):
        self.A = a
        self.B = b
        self.AB = ab
        self.NL = ab.drop(columns='time') - a.drop(columns='time').values - b.drop(columns='time').values
        self.NL.insert(0, 'time', a['time'].values)
        self.metadata = meta

    def apply_calibration(self, calib_file):
        if not calib_file: return
        calibration = np.genfromtxt(calib_file, skip_header=1)
        # calibration[0] is time, calibration[1] is intensity
        
        def apply_to_df(df):
            new_df = df.copy()
            data_cols = new_df.columns[1:]
            new_df[data_cols] = new_df[data_cols].divide(calibration[1], axis=0)
            new_df['time'] = calibration[0]
            return new_df
            
        self.A = apply_to_df(self.A)
        self.B = apply_to_df(self.B)
        self.AB = apply_to_df(self.AB)
        self.NL = self.AB.drop(columns='time') - self.A.drop(columns='time').values - self.B.drop(columns='time').values
        self.NL.insert(0, 'time', self.A['time'].values)

def get_root_name(base_path):
    """Extracts the root name (strips trailing _1, _2)."""
    base_name = os.path.basename(base_path)
    match = re.match(r"(.*)_\d+$", base_name)
    if match:
        return os.path.join(os.path.dirname(base_path), match.group(1))
    return base_path

def get_display_name_simple(p):
    """Label for sidebar buttons."""
    if 'datasets' not in st.session_state or p not in st.session_state.datasets: 
        return os.path.basename(p)
    data = st.session_state.datasets[p]
    b_name = os.path.basename(p)
    if len(data.get('flips', [])) > 0:
        return f"🔄 {b_name} ({len(data['flips'])} f)"
    return f"✅ {b_name}"

def update_dataset_flags(base_path):
    """Callback to sync widget state back to the dataset dictionary."""
    if base_path in st.session_state.datasets:
        st.session_state.datasets[base_path]['noisy'] = st.session_state[f"cb_noisy_{base_path}"]
        st.session_state.datasets[base_path]['cleared'] = st.session_state[f"cb_cleared_{base_path}"]

def auto_correct_dataset(base_path, threshold_corr, amp_tolerance=0.5, N=50, scan_orig=None):
    """Runs the correction pipeline on a single dataset automatically."""
    if scan_orig is None:
        scan_orig = THzExp(base_path, shift_times=True, verbose=False) 
    flip_indices, flip_types = scan_orig.detect_flips(threshold_corr=threshold_corr, amp_tolerance=amp_tolerance, N=N)
    scan_corrected = THzExp(base_path, shift_times=True, verbose=False)
    
    if len(flip_indices) == 0:
        return {
            'scan_original': scan_orig, 'scan_corrected': scan_corrected,
            'flips': [], 'pending_flips': [],
            'status': f'✅ No flips detected (Corr > {threshold_corr}, Amp < {amp_tolerance}).',
            'is_saved': False, 'noisy': False, 'cleared': False
        }
    else:
        flips_info = []
        for i, t in zip(flip_indices, flip_types):
            method = scan_corrected.check_flip_and_correct(i, t)
            flips_info.append({'tau_idx': i, 'type': t, 'how': method})
        return {
            'scan_original': scan_orig, 'scan_corrected': scan_corrected,
            'flips': flips_info, 'pending_flips': [],
            'status': f'🛠️ Corrected {len(flips_info)} flips.',
            'is_saved': False, 'noisy': False, 'cleared': False
        }

def plotly_2x2_grid(scan, title, vmax_linear=None, vmax_nl=None):
    """Renders a 2x2 interactive grid using Plotly."""
    fig = make_subplots(rows=2, cols=2, subplot_titles=['AB', 'Nonlinear', 'A', 'B'], 
                        shared_xaxes=True, shared_yaxes=True, 
                        vertical_spacing=0.05, horizontal_spacing=0.03)
    dfs = [scan.AB, scan.NL, scan.A, scan.B]
    positions = [(1,1), (1,2), (2,1), (2,2)]
    t = dfs[0]['time'].values
    tau = dfs[0].columns[1:].astype(float)
    
    # Calculate fallback vmax if not provided
    if vmax_linear is None or vmax_linear <= 0:
        vmax_linear = max(np.nanmax(np.abs(scan.AB.drop(columns='time').values)),
                          np.nanmax(np.abs(scan.A.drop(columns='time').values)),
                          np.nanmax(np.abs(scan.B.drop(columns='time').values)))
    if vmax_nl is None or vmax_nl <= 0:
        vmax_nl = np.nanmax(np.abs(scan.NL.drop(columns='time').values))

    for i, df in enumerate(dfs):
        data = df.drop(columns='time').values.T
        fig.add_trace(go.Heatmap(
            z=data, x=t, y=tau, colorscale='RdBu_r',
            coloraxis="coloraxis" if i != 1 else "coloraxis2",
            hovertemplate="Time: %{x:.2f} ps<br>Delay: %{y:.2f} ps<br>Field: %{z:.4f}<extra></extra>"
        ), row=positions[i][0], col=positions[i][1])
        
    fig.update_layout(
        title_text=title, height=550, template="plotly_white",
        coloraxis=dict(colorscale='RdBu_r', showscale=False, cmin=-vmax_linear, cmax=vmax_linear),
        coloraxis2=dict(colorscale='RdBu_r', showscale=False, cmin=-vmax_nl, cmax=vmax_nl),
        margin=dict(t=40, b=10, l=10, r=10)
    )
    fig.update_xaxes(title_text="THz time t (ps)", row=2)
    fig.update_yaxes(title_text="Excitation delay τ (ps)", col=1)
    return fig

# --- SIDEBAR: DATA LOADING & GLOBAL NAVIGATION ---
st.sidebar.header("1. Data Loading")
if st.sidebar.button("📁 Browse and Load Data", type="primary", width="stretch"):
    chosen_paths = select_multiple_files()
    if chosen_paths:
        bases = extract_basenames(chosen_paths)
        st.session_state.datasets = {} 
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        for idx, base in enumerate(bases):
            try:
                base_dir = os.path.dirname(base)
                calib_path = os.path.join(base_dir, "calibration.csv")
                calib_to_use = calib_path if os.path.exists(calib_path) else None
                
                scan_orig = THzExp(base, calibration_file=calib_to_use, shift_times=True, verbose=False)
                scan_corr = THzExp(base, calibration_file=calib_to_use, shift_times=True, verbose=False)
                st.session_state.datasets[base] = {
                    'scan_original': scan_orig, 'scan_corrected': scan_corr,
                    'flips': [], 'pending_flips': [],
                    'status': 'Loaded' + (' (Calibrated)' if calib_to_use else '.'), 
                    'is_saved': False, 'noisy': False, 'cleared': False
                }
                st.session_state[f"cb_noisy_{base}"] = False
                st.session_state[f"cb_cleared_{base}"] = False
            except Exception as e:
                st.sidebar.error(f"Failed to load {os.path.basename(base)}: {e}")
            progress_bar.progress((idx + 1) / len(bases))
        status_text.text("Loading Complete!")
        st.session_state.dataset_list = bases
        st.session_state.current_base_path = bases[0] if bases else None
        st.rerun()

st.sidebar.divider()
st.sidebar.header("2. Global Plot Limits")
vmax_lin_global = st.sidebar.number_input("vmax (A, B, AB)", value=0.1, step=0.01, format="%.4f")
vmax_nl_global = st.sidebar.number_input("vmax (Nonlinear)", value=0.01, step=0.001, format="%.4f")

if st.session_state.dataset_list:
    st.sidebar.divider()
    st.sidebar.header("3. Dataset Selection")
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

# --- MAIN TABS ---
tab_correction, tab_averaging, tab_merging = st.tabs(["Phase Flip Correction", "Average Scans", "Merge Scans (Time Axis)"])

# --- TAB 1: PHASE FLIP CORRECTION ---
with tab_correction:
    if not st.session_state.dataset_list:
        st.info("👈 Use the sidebar to load files.")
    else:
        st.subheader("Batch Auto-Correction")
        bc1, bc2, bc3, bc4 = st.columns([1, 1, 1, 1])
        threshold = bc1.number_input("Global Min Correlation", value=0.5, step=0.01, min_value=0.0, max_value=1.0)
        amp_tol = bc2.number_input("Global Amp Tolerance", value=0.5, step=0.1)
        N_param = bc3.number_input("Window Size (N)", value=50, step=5)
        if bc4.button("🛠️ Auto-Correct All", width="stretch"):
            progress_bar = st.progress(0)
            for idx, base in enumerate(st.session_state.dataset_list):
                try:
                    old_noisy, old_cleared = st.session_state.datasets[base].get('noisy', False), st.session_state.datasets[base].get('cleared', False)
                    new_data = auto_correct_dataset(base, threshold, amp_tolerance=amp_tol, N=N_param)
                    new_data['noisy'], new_data['cleared'] = old_noisy, old_cleared
                    st.session_state.datasets[base] = new_data
                except Exception as e: st.error(f"Error processing {os.path.basename(base)}: {e}")
                progress_bar.progress((idx + 1) / len(st.session_state.dataset_list))
            st.rerun()

        st.divider()
        selected_base_path = st.session_state.current_base_path
        if selected_base_path and selected_base_path in st.session_state.datasets:
            data = st.session_state.datasets[selected_base_path]
            is_cleared = st.session_state.get(f"cb_cleared_{selected_base_path}", False)
            st.subheader(f"Analyzing: {os.path.basename(selected_base_path)}")
            
            if "No flips" in data['status']: st.success(data['status'])
            elif "🛠️" in data['status']: st.info(data['status'])
            else: st.warning(data['status'])

            # Re-evaluate section with Pending Flips
            with st.expander("⚙️ Re-evaluate Dataset with New Thresholds"):
                c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
                new_thresh = c1.number_input("Min Correlation", value=0.5, step=0.01, min_value=0.0, max_value=1.0, key=f"thresh_{selected_base_path}", disabled=is_cleared)
                new_amp = c2.number_input("Amp Tolerance", value=0.5, step=0.1, key=f"amp_{selected_base_path}", disabled=is_cleared)
                new_N = c3.number_input("Window (N)", value=50, step=5, key=f"N_{selected_base_path}", disabled=is_cleared)
                
                if c4.button("Re-detect", width="stretch", disabled=is_cleared, key=f"redetect_{selected_base_path}"):
                    indices, types = data['scan_original'].detect_flips(threshold_corr=new_thresh, amp_tolerance=new_amp, N=new_N)
                    taus = data['scan_original'].A.columns[1:].astype(float)
                    
                    pending = []
                    for i, t in zip(indices, types):
                        # Smart default: Type A -> Method 2, B/both -> Automatic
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
                        
                        # Use .get() to avoid KeyError if session state is stale
                        curr_meth = pf.get('method', 'Automatic')
                        pf['method'] = r3.selectbox("Method", options=meth_opts, 
                                                   index=meth_opts.index(curr_meth), 
                                                   key=f"meth_{pf['idx']}_{selected_base_path}", 
                                                   label_visibility="collapsed")
                        pf['selected'] = r4.checkbox("OK", value=pf.get('selected', True), 
                                                   key=f"pend_{pf['idx']}_{selected_base_path}", 
                                                   label_visibility="collapsed")
                    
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

            with st.expander("➕ Force Manual Correction"):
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
                st.plotly_chart(plotly_2x2_grid(data['scan_original'], "Raw Data", vmax_linear=vmax_lin_global, vmax_nl=vmax_nl_global), width="stretch")
            with col_aft:
                st.markdown("**Final Data**")
                st.plotly_chart(plotly_2x2_grid(data['scan_corrected'], "Corrected Data", vmax_linear=vmax_lin_global, vmax_nl=vmax_nl_global), width="stretch")

# --- TAB 2: AVERAGING ---
with tab_averaging:
    if not st.session_state.datasets:
        st.info("No datasets loaded. Load and correct files in Tab 1 first.")
    else:
        st.subheader("Grouped Scans for Averaging")
        groups = {}
        for base_path in st.session_state.datasets:
            root = get_root_name(base_path); groups.setdefault(root, []).append(base_path)
        group_list = sorted(list(groups.keys()))
        for root in group_list:
            scans = groups[root]; base_name = os.path.basename(root)
            with st.expander(f"📦 Group: {base_name} ({len(scans)} scans)", expanded=(len(scans) > 1)):
                selected_scans = []
                for s in scans:
                    d_s = st.session_state.datasets[s]
                    # Check the actual dictionary for the most reliable status
                    is_noisy_s = d_s.get('noisy', False)
                    n_tag = " ⚠️ [NOISY]" if is_noisy_s else ""
                    
                    # We include 'is_noisy_s' in the key so that if the noisy status changes, 
                    # the checkbox resets to its new default value (unchecked if noisy)
                    if st.checkbox(f"`{os.path.basename(s)}`: {d_s['status']}{n_tag}", 
                                   value=not is_noisy_s, 
                                   key=f"avg_check_{s}_{is_noisy_s}"):
                        selected_scans.append(s)
                if selected_scans:
                    btn_lbl = f"🚀 Average and Save {len(selected_scans)} Scans" if len(selected_scans) > 1 else "🚀 Save Corrected Scan"
                    if st.button(btn_lbl, key=f"avg_btn_{root}"):
                        with st.spinner("Processing..."):
                            try:
                                first_scan = st.session_state.datasets[selected_scans[0]]['scan_corrected']
                                time_axis = first_scan.A['time'].values; tau_cols = first_scan.A.columns[1:]
                                if len(selected_scans) > 1:
                                    sum_A = np.zeros_like(first_scan.A.drop(columns='time').values)
                                    sum_B = np.zeros_like(first_scan.B.drop(columns='time').values)
                                    sum_AB = np.zeros_like(first_scan.AB.drop(columns='time').values)
                                    for s in selected_scans:
                                        curr = st.session_state.datasets[s]['scan_corrected']
                                        sum_A += curr.A.drop(columns='time').values
                                        sum_B += curr.B.drop(columns='time').values
                                        sum_AB += curr.AB.drop(columns='time').values
                                    avg_A_data, avg_B_data, avg_AB_data = sum_A/len(selected_scans), sum_B/len(selected_scans), sum_AB/len(selected_scans)
                                else:
                                    avg_A_data = first_scan.A.drop(columns='time').values
                                    avg_B_data = first_scan.B.drop(columns='time').values
                                    avg_AB_data = first_scan.AB.drop(columns='time').values

                                def make_df(data):
                                    df = pd.DataFrame(data, columns=tau_cols)
                                    df.insert(0, 'time', time_axis); return df
                                avg_A, avg_B, avg_AB = make_df(avg_A_data), make_df(avg_B_data), make_df(avg_AB_data)
                                
                                parent_dir_root = os.path.dirname(root)
                                raw_dir = os.path.join(parent_dir_root, 'raw_files')
                                move_req = os.path.basename(parent_dir_root) != 'raw_files'
                                if move_req: os.makedirs(raw_dir, exist_ok=True)
                                output_root = os.path.join(os.path.dirname(parent_dir_root), os.path.basename(root)) if not move_req else root

                                if move_req:
                                    for s in scans:
                                        for ch in ['A', 'B', 'AB']:
                                            f_name = f"{s}_{ch}.csv"
                                            if os.path.exists(f_name): shutil.move(f_name, os.path.join(raw_dir, os.path.basename(f_name)))

                                def save_with_header(df, path, orig_p, ch):
                                    src = os.path.join(raw_dir, os.path.basename(f"{orig_p}_{ch}.csv"))
                                    h = ""
                                    if os.path.exists(src):
                                        with open(src, 'r') as f: h = f.readline().strip()
                                    
                                    data_to_write = df.drop(columns='time').values.T
                                    num_cols = data_to_write.shape[1]
                                    
                                    # Update the data points count in the header if it exists
                                    # Format: ... stage1:X, stage2:Y, # of data points:Z, ...
                                    if "points" in h:
                                        parts = h.split(',')
                                        new_parts = []
                                        for p in parts:
                                            if "points" in p.lower():
                                                label = p.split(':')[0]
                                                new_parts.append(f"{label}:{num_cols}")
                                            else:
                                                new_parts.append(p)
                                        h = ",".join(new_parts)
                                    
                                    # Pad header with commas to reach the same length as data columns
                                    current_commas = h.count(',')
                                    needed_commas = num_cols - 1
                                    if needed_commas > current_commas:
                                        h += "," * (needed_commas - current_commas)
                                    
                                    np.savetxt(path, data_to_write, delimiter=',', header=h, comments='')

                                save_with_header(avg_A, f"{output_root}_A.csv", selected_scans[0], 'A')
                                save_with_header(avg_B, f"{output_root}_B.csv", selected_scans[0], 'B')
                                save_with_header(avg_AB, f"{output_root}_AB.csv", selected_scans[0], 'AB')

                                # --- Store in Memory for Merging ---
                                avg_obj = AveragedScan(avg_A, avg_B, avg_AB, first_scan.metadata)
                                st.session_state.averaged_scans[os.path.basename(output_root)] = avg_obj

                                st.success(f"Saved and stored in memory: `{os.path.basename(output_root)}`")
                                st.balloons()
                            except Exception as e: st.error(f"Error during saving: {e}")
                else: st.warning("No scans selected.")

# --- TAB 3: MERGING ---
with tab_merging:
    if not st.session_state.averaged_scans:
        st.info("No averaged scans found in memory. Please average and save scans in Tab 2 first.")
    else:
        st.header("Merge Two Scans Along Real Time Axis")
        st.markdown("Select two scans to merge along the real time axis. The transition region will be smoothly averaged.")
        
        # --- Source Selection ---
        source_opt = st.radio("Source of Scans:", ["Averaged Scans (Memory)", "All Loaded Datasets"], horizontal=True)
        
        col_m1, col_m2 = st.columns(2)
        if source_opt == "Averaged Scans (Memory)":
            if not st.session_state.averaged_scans:
                st.warning("No averaged scans in memory. Use Tab 2 first or switch source.")
                avg_list = []
            else:
                avg_list = list(st.session_state.averaged_scans.keys())
        else:
            avg_list = list(st.session_state.dataset_list)
            
        scan1_key = col_m1.selectbox("Select Scan 1 (Earlier)", options=avg_list, format_func=os.path.basename, key="merge_scan1")
        scan2_key = col_m2.selectbox("Select Scan 2 (Later)", options=avg_list, format_func=os.path.basename, key="merge_scan2")

        st.subheader("Optional Calibration")
        c_cal1, c_cal2 = st.columns([1, 4])
        if c_cal1.button("📁 Browse Calibration", width="stretch"):
            cal_path = select_file("Select Calibration File")
            if cal_path: st.session_state.merge_calib = cal_path
        
        st.session_state.merge_calib = c_cal2.text_input("Calibration File Path", value=st.session_state.get('merge_calib', ''))

        # Clear preview if selections change
        if st.session_state.get('last_merge_pair') != (scan1_key, scan2_key, st.session_state.get('merge_calib'), source_opt):
            st.session_state.merged_output = None
            st.session_state.last_merge_pair = (scan1_key, scan2_key, st.session_state.get('merge_calib'), source_opt)

        if scan1_key and scan2_key:
            if source_opt == "Averaged Scans (Memory)":
                s1 = st.session_state.averaged_scans[scan1_key]
                s2 = st.session_state.averaged_scans[scan2_key]
            else:
                # We need to wrap or ensure THzExp has apply_calibration
                # For safety, let's create AveragedScan objects from them
                d1 = st.session_state.datasets[scan1_key]['scan_corrected']
                d2 = st.session_state.datasets[scan2_key]['scan_corrected']
                s1 = AveragedScan(d1.A, d1.B, d1.AB, d1.metadata)
                s2 = AveragedScan(d2.A, d2.B, d2.AB, d2.metadata)
            
            # Apply calibration if requested
            if st.session_state.get('merge_calib'):
                with st.spinner("Applying calibration..."):
                    s1.apply_calibration(st.session_state.merge_calib)
                    s2.apply_calibration(st.session_state.merge_calib)
            
            # Reconstruct time relative to scan start (0 to duration)
            # This is necessary because s1.A['time'] might be zeroed at peak.
            t1_rel = s1.A['time'].values - s1.A['time'].values[0]
            t2_rel = s2.A['time'].values - s2.A['time'].values[0]
            
            # Use user-defined factor: -stage (mm) / 0.1499 -> ps
            offset1 = -float(s1.metadata['stage2']) / 0.1499
            offset2 = -float(s2.metadata['stage2']) / 0.1499
            
            t1_raw = t1_rel + offset1
            t2_raw = t2_rel + offset2
            
            # Global shift so start of scan is 0
            t_min_abs = min(t1_raw.min(), t2_raw.min())
            t1_abs = t1_raw - t_min_abs
            t2_abs = t2_raw - t_min_abs
            
            st.info(f"Scan 1: {t1_abs.min():.2f} to {t1_abs.max():.2f} ps | Scan 2: {t2_abs.min():.2f} to {t2_abs.max():.2f} ps")
            
            # Transition boundaries (intersection of the two windows)
            t_start_overlap = max(t1_abs.min(), t2_abs.min())
            t_end_overlap = min(t1_abs.max(), t2_abs.max())

            if t_start_overlap >= t_end_overlap:
                st.warning("No overlap detected between the two scans.")
            else:
                st.success(f"Overlap region detected: {t_start_overlap:.2f} to {t_end_overlap:.2f} ps")
            
            if st.button("🚀 Preview Merge", type="secondary", width="stretch"):
                with st.spinner("Computing merge..."):
                    try:
                        # 1. Common time axis
                        dt = np.mean(np.diff(t1_abs))
                        t_merged = np.arange(0, max(t1_abs.max(), t2_abs.max()) + dt/2, dt)
                        
                        # 2. Smooth weighting ramp
                        def get_weight(t):
                            if t <= t_start_overlap: return 0.0
                            if t >= t_end_overlap: return 1.0
                            return (t - t_start_overlap) / (t_end_overlap - t_start_overlap)
                        
                        weights = np.array([get_weight(t) for t in t_merged])
                        tau_cols = s1.A.columns[1:]
                        merged_results = {}
                        
                        for ch_name in ['A', 'B', 'AB']:
                            f1 = interp1d(t1_abs, getattr(s1, ch_name).drop(columns='time').values, axis=0, bounds_error=False, fill_value=0)
                            f2 = interp1d(t2_abs, getattr(s2, ch_name).drop(columns='time').values, axis=0, bounds_error=False, fill_value=0)
                            
                            w_broadcast = weights[:, np.newaxis]
                            merged_data = (1 - w_broadcast) * f1(t_merged) + w_broadcast * f2(t_merged)
                            
                            df_merged = pd.DataFrame(merged_data, columns=tau_cols)
                            df_merged.insert(0, 'time', t_merged)
                            merged_results[ch_name] = df_merged
                            
                        # Store in session state for plotting and later saving
                        st.session_state.merged_output = {
                            'channels': merged_results,
                            't_axis': t_merged,
                            'weights': weights,
                            'overlap': (t_start_overlap, t_end_overlap),
                            's1_name': scan1_key,
                            's2_name': scan2_key,
                            't1_plot': t1_abs,
                            't2_plot': t2_abs
                        }
                    except Exception as e: st.error(f"Merge math failed: {e}")

            if st.session_state.get('merged_output') is not None:
                mo = st.session_state.merged_output
                st.divider()
                st.subheader("Visual Inspection (Nonlinear Channel)")
                
                # Create a 1x3 comparison of the NL channel
                fig_comp = make_subplots(rows=1, cols=3, subplot_titles=[f"Scan 1: {mo['s1_name']}", f"Scan 2: {mo['s2_name']}", "Merged Extended Scan"],
                                         shared_yaxes=True, horizontal_spacing=0.05)
                
                # Calculate NL for the original scans
                nl1 = s1.NL.drop(columns='time').values.T
                nl2 = s2.NL.drop(columns='time').values.T
                # Calculate NL for the merged scan
                nl_merged = (mo['channels']['AB'].drop(columns='time').values - mo['channels']['A'].drop(columns='time').values - mo['channels']['B'].drop(columns='time').values).T
                
                # Use global vmax if set, otherwise calculate local max
                vmax_comp = vmax_nl_global if (vmax_nl_global is not None and vmax_nl_global > 0) else max(np.nanmax(np.abs(nl1)), np.nanmax(np.abs(nl2)), np.nanmax(np.abs(nl_merged)))
                tau_axis = s1.NL.columns[1:].astype(float)

                fig_comp.add_trace(go.Heatmap(z=nl1, x=mo['t1_plot'], y=tau_axis, colorscale='RdBu_r', coloraxis="coloraxis"), row=1, col=1)
                fig_comp.add_trace(go.Heatmap(z=nl2, x=mo['t2_plot'], y=tau_axis, colorscale='RdBu_r', coloraxis="coloraxis"), row=1, col=2)
                fig_comp.add_trace(go.Heatmap(z=nl_merged, x=mo['t_axis'], y=tau_axis, colorscale='RdBu_r', coloraxis="coloraxis"), row=1, col=3)
                
                # Add vertical lines for overlap
                t_low, t_high = mo['overlap']
                for c in [1, 2, 3]:
                    fig_comp.add_vline(x=t_low, line_dash="dash", line_color="black", row=1, col=c)
                    fig_comp.add_vline(x=t_high, line_dash="dash", line_color="black", row=1, col=c)

                fig_comp.update_layout(height=400, template="plotly_white", 
                                       coloraxis=dict(colorscale='RdBu_r', colorbar_title="NL Amp", cmin=-vmax_comp, cmax=vmax_comp), 
                                       margin=dict(t=30, b=0))
                fig_comp.update_xaxes(title_text="Shifted Time t (ps)")
                fig_comp.update_yaxes(title_text="Delay τ (ps)", col=1)
                st.plotly_chart(fig_comp, width="stretch")
                
                st.divider()
                st.subheader("Final Export")
                output_name = st.text_input("Merged Output Filename", value=f"Merged_{mo['s1_name']}_{mo['s2_name']}")
                
                if st.button("💾 Save Merged Scans", type="primary", width="stretch"):
                    with st.spinner("Saving..."):
                        try:
                            # Use folder of first scan as default
                            save_dir = os.path.dirname(st.session_state.dataset_list[0])
                            for ch, df in mo['channels'].items():
                                path = os.path.join(save_dir, f"{output_name}_{ch}.csv")
                                # Try to find a header from any original file in dataset_list
                                header = ""
                                candidate = f"{st.session_state.dataset_list[0]}_{ch}.csv"
                                if os.path.exists(candidate):
                                    with open(candidate, 'r') as f: header = f.readline().strip()
                                
                                data_to_write = df.drop(columns='time').values.T
                                num_cols = data_to_write.shape[1]
                                
                                # Update header metadata
                                if header:
                                    parts = header.split(',')
                                    new_parts = []
                                    for p in parts:
                                        p_low = p.lower()
                                        if "points" in p_low:
                                            label = p.split(':')[0]
                                            new_parts.append(f"{label}:{num_cols}")
                                        elif "stage2" in p_low:
                                            label = p.split(':')[0]
                                            new_parts.append(f"{label}:0.0")
                                        else:
                                            new_parts.append(p)
                                    header = ",".join(new_parts)
                                    
                                    # Pad header with commas to match data columns
                                    current_commas = header.count(',')
                                    needed_commas = num_cols - 1
                                    if needed_commas > current_commas:
                                        header += "," * (needed_commas - current_commas)
                                
                                np.savetxt(path, data_to_write, delimiter=',', header=header, comments='')
                            st.success(f"Files saved successfully in `{save_dir}`")
                            st.balloons()
                        except Exception as e: st.error(f"Save failed: {e}")
