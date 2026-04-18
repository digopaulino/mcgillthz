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
    title="Select 2D Data Files",
    filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
)
print("|".join(file_paths))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    output = result.stdout.strip()
    if output:
        return output.split("|")
    return []

def extract_basenames(file_paths):
    """Extracts unique base paths and returns them sorted."""
    basenames = set()
    for p in file_paths:
        base = p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')
        basenames.add(base)
    return sorted(list(basenames))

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
    """Syncs widget state back to the dataset dictionary."""
    if base_path in st.session_state.datasets:
        st.session_state.datasets[base_path]['noisy'] = st.session_state[f"cb_noisy_{base_path}"]
        st.session_state.datasets[base_path]['cleared'] = st.session_state[f"cb_cleared_{base_path}"]

def auto_correct_dataset(base_path, threshold_corr, amp_tolerance=0.5, N=50, scan_orig=None):
    """Runs the correction pipeline on a single dataset automatically."""
    if scan_orig is None:
        scan_orig = THzExp(base_path, shift_times=True) 
    flip_indices, flip_types = scan_orig.detect_flips(threshold_corr=threshold_corr, amp_tolerance=amp_tolerance, N=N)
    scan_corrected = THzExp(base_path, shift_times=True)
    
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
            'status': f'🛠️ Corrected {len(flips_info)} flips (Corr < {threshold_corr} or Amp > {amp_tolerance}).',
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
    chosen_paths = select_multiple_files()
    if chosen_paths:
        bases = extract_basenames(chosen_paths)
        st.session_state.datasets = {} 
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        for idx, base in enumerate(bases):
            try:
                scan_orig = THzExp(base, shift_times=True)
                scan_corr = THzExp(base, shift_times=True)
                st.session_state.datasets[base] = {
                    'scan_original': scan_orig, 'scan_corrected': scan_corr,
                    'flips': [], 'pending_flips': [],
                    'status': 'Loaded.', 'is_saved': False, 'noisy': False, 'cleared': False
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

if st.session_state.dataset_list:
    st.sidebar.divider()
    st.sidebar.header("2. Dataset Selection")
    h1, h2, h3 = st.sidebar.columns([12, 1, 1], gap="small")
    h2.markdown('<p class="sidebar-header">⚠️</p>', unsafe_allow_html=True)
    h3.markdown('<p class="sidebar-header">🔒</p>', unsafe_allow_html=True)
    for base in st.session_state.dataset_list:
        c1, c2, c3 = st.sidebar.columns([12, 1, 1], gap="small")
        is_active = (st.session_state.current_base_path == base)
        if c1.button(get_display_name_simple(base), key=f"btn_sel_{base}", use_container_width=True, type="primary" if is_active else "secondary"):
            st.session_state.current_base_path = base
            st.rerun()
        c2.checkbox("N", key=f"cb_noisy_{base}", label_visibility="collapsed", on_change=update_dataset_flags, args=(base,))
        c3.checkbox("L", key=f"cb_cleared_{base}", label_visibility="collapsed", on_change=update_dataset_flags, args=(base,))

# --- MAIN TABS ---
tab_correction, tab_averaging = st.tabs(["Phase Flip Correction", "Average Scans"])

# --- TAB 1: PHASE FLIP CORRECTION ---
with tab_correction:
    if not st.session_state.dataset_list:
        st.info("👈 Use the sidebar to load files.")
    else:
        st.subheader("Batch Auto-Correction")
        bc1, bc2, bc3, bc4 = st.columns([1, 1, 1, 1])
        threshold = bc1.number_input("Global Min Correlation", value=0.5, step=0.01, min_value=0.0, max_value=1.0,
                                     help="Flip detected when Pearson correlation is smaller than this value. Higher values are more sensitive.")
        amp_tol = bc2.number_input("Global Amp Tolerance", value=0.5, step=0.1,
                                   help="Flip detected when amplitude change is bigger than this factor. Lower values are more senstitive.")
        N_param = bc3.number_input("Peak Window Size (N)", value=50, step=5,
                                   help="Window width around the peak electric field that will be considered in the flip detection.")
        if bc4.button("🛠️ Auto-Detect & Correct All", width="stretch"):
            progress_bar = st.progress(0)
            for idx, base in enumerate(st.session_state.dataset_list):
                try:
                    old_noisy, old_cleared = st.session_state.datasets[base].get('noisy', False), st.session_state.datasets[base].get('cleared', False)
                    new_data = auto_correct_dataset(base, threshold, amp_tolerance=amp_tol, N=N_param)
                    new_data['noisy'], new_data['cleared'] = old_noisy, old_cleared
                    st.session_state.datasets[base] = new_data
                except Exception as e: st.error(f"Error processing {base}: {e}")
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
                    if st.button("🚀 Correct Scan", type="primary", use_container_width=True):
                        scan_corr = THzExp(selected_base_path, shift_times=True)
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
                st.plotly_chart(plotly_2x2_grid(data['scan_original'], "Raw Data"), width="stretch")
            with col_aft:
                st.markdown("**Final Data**")
                st.plotly_chart(plotly_2x2_grid(data['scan_corrected'], "Corrected Data"), width="stretch")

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
                                
                                parent_of_root = os.path.dirname(root); raw_dir = os.path.join(parent_of_root, 'raw_files')
                                move_req = os.path.basename(parent_of_root) != 'raw_files'
                                if move_req: os.makedirs(raw_dir, exist_ok=True)
                                output_root = os.path.join(os.path.dirname(parent_of_root), os.path.basename(root)) if not move_req else root
                                if move_req:
                                    for s in scans:
                                        for ch in ['A', 'B', 'AB']:
                                            fn = f"{s}_{ch}.csv"; 
                                            if os.path.exists(fn): shutil.move(fn, os.path.join(raw_dir, os.path.basename(fn)))

                                def save_with_header(data_arr, path, orig_p, ch):
                                    src = os.path.join(raw_dir, os.path.basename(f"{orig_p}_{ch}.csv"))
                                    h = ""; 
                                    if os.path.exists(src):
                                        with open(src, 'r') as f: h = f.readline().strip()
                                    np.savetxt(path, data_arr.T, delimiter=',', header=h, comments='')

                                save_with_header(avg_A, f"{output_root}_A.csv", selected_scans[0], 'A')
                                save_with_header(avg_B, f"{output_root}_B.csv", selected_scans[0], 'B')
                                save_with_header(avg_AB, f"{output_root}_AB.csv", selected_scans[0], 'AB')
                                st.success("Saved successfully!"); st.balloons()
                            except Exception as e: st.error(f"Error: {e}")
                else: st.warning("No scans selected.")
