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
    """Extracts unique base paths from a list of channel CSV files."""
    basenames = set()
    for p in file_paths:
        base = p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')
        basenames.add(base)
    return list(basenames)

def get_root_name(base_path):
    """Extracts the root name by stripping trailing scan numbers (e.g., 'sample_1' -> 'sample')."""
    base_name = os.path.basename(base_path)
    match = re.match(r"(.*)_\d+$", base_name)
    if match:
        return os.path.join(os.path.dirname(base_path), match.group(1))
    return base_path

def auto_correct_dataset(base_path, threshold, scan_orig=None):
    """Runs the correction pipeline on a single dataset."""
    if scan_orig is None:
        scan_orig = THzExp(base_path, shift_times=True) 
        
    flip_indices, flip_types = scan_orig.detect_flips(threshold_sigma=threshold)
    
    if len(flip_indices) == 0:
        return {
            'scan_original': scan_orig,
            'scan_corrected': scan_orig,
            'flips': [],
            'status': f'✅ No flips detected at {threshold}σ.',
            'is_saved': False
        }
    else:
        # Attempt Type 2
        scan_t2 = THzExp(base_path, shift_times=True)
        for i, t in zip(flip_indices, flip_types):
            scan_t2.correct_flip(i, t, how=2)
            
        rem_indices, _ = scan_t2.detect_flips(threshold_sigma=threshold)
        
        if len(rem_indices) == 0:
            return {
                'scan_original': scan_orig,
                'scan_corrected': scan_t2,
                'flips': [{'tau_idx': i, 'type': t, 'how': 2} for i, t in zip(flip_indices, flip_types)],
                'status': f'🛠️ Corrected using Type 2 (Analytical Math) at {threshold}σ.',
                'is_saved': False
            }
        else:
            # Fallback to Type 1
            scan_t1 = THzExp(base_path, shift_times=True)
            for i, t in zip(flip_indices, flip_types):
                scan_t1.correct_flip(i, t, how=1)
                
            return {
                'scan_original': scan_orig,
                'scan_corrected': scan_t1,
                'flips': [{'tau_idx': i, 'type': t, 'how': 1} for i, t in zip(flip_indices, flip_types)],
                'status': f'⚠️ Corrected using Type 1 (Average Adjacent) at {threshold}σ - Type 2 verification failed.',
                'is_saved': False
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
            z=data, x=t, y=tau,
            colorscale='RdBu_r', zmin=-vmax_abs, zmax=vmax_abs,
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

def rotate_dataset_list(selected_path):
    """Rotates the dataset list so that selected_path is at the first position."""
    if selected_path in st.session_state.dataset_list:
        idx = st.session_state.dataset_list.index(selected_path)
        st.session_state.dataset_list = st.session_state.dataset_list[idx:] + st.session_state.dataset_list[:idx]

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Data Loading")
if st.sidebar.button("📁 Browse and Load Data", type="primary", width="stretch"):
    chosen_paths = select_multiple_files()
    if chosen_paths:
        bases = extract_basenames(chosen_paths)
        st.session_state.datasets = {} 
        
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        for idx, base in enumerate(bases):
            base_name_short = os.path.basename(base)
            status_text.text(f"Processing: {base_name_short}...")
            
            try:
                # Initial load without correction or with default 4.0
                scan = THzExp(base, shift_times=True)
                st.session_state.datasets[base] = {
                    'scan_original': scan,
                    'scan_corrected': scan,
                    'flips': [],
                    'status': 'Loaded. Click "Auto-Detect & Correct" to process.',
                    'is_saved': False,
                    'noisy': False,
                    'cleared': False
                }
            except Exception as e:
                st.sidebar.error(f"Failed to load {base_name_short}: {e}")
                
            progress_bar.progress((idx + 1) / len(bases))
            
        status_text.text("Loading Complete!")
        st.session_state.dataset_list = bases
        st.session_state.current_base_path = bases[0] if bases else None
        st.rerun()

# --- TABS ---
tab_correction, tab_averaging = st.tabs(["Phase Flip Correction", "Average Scans"])

# --- TAB 1: PHASE FLIP CORRECTION ---
with tab_correction:
    if not st.session_state.dataset_list:
        st.info("👈 Use the sidebar to load files.")
    else:
        st.subheader("Batch Auto-Correction")
        c1, c2 = st.columns([1, 1])
        threshold = c1.number_input("Global Detection Threshold (Sigma)", value=4.0, step=0.5)
        if c2.button("🛠️ Auto-Detect & Correct All", width="stretch"):
            progress_bar = st.progress(0)
            for idx, base in enumerate(st.session_state.dataset_list):
                try:
                    st.session_state.datasets[base] = auto_correct_dataset(base, threshold)
                except Exception as e:
                    st.error(f"Error processing {base}: {e}")
                progress_bar.progress((idx + 1) / len(st.session_state.dataset_list))
            
            # Sort so ones WITH flips appear first
            st.session_state.dataset_list.sort(key=lambda b: len(st.session_state.datasets[b]['flips']) == 0)
            st.session_state.current_base_path = st.session_state.dataset_list[0] if st.session_state.dataset_list else None
            st.rerun()

        st.divider()
        st.subheader(f"Reviewing {len(st.session_state.dataset_list)} Datasets")
        
        def get_display_name(p):
            if p not in st.session_state.datasets: return p
            data = st.session_state.datasets[p]
            b_name = os.path.basename(p)
            noisy_tag = " ⚠️" if data.get('noisy', False) else ""
            clear_tag = " 🔒" if data.get('cleared', False) else ""
            if len(data['flips']) > 0:
                return f"🔄 {b_name} ({len(data['flips'])} flips){noisy_tag}{clear_tag}"
            return f"✅ {b_name}{noisy_tag}{clear_tag}"
        
        if st.session_state.current_base_path not in st.session_state.dataset_list:
            st.session_state.current_base_path = st.session_state.dataset_list[0] if st.session_state.dataset_list else None
            
        def get_safe_index():
            try: return st.session_state.dataset_list.index(st.session_state.current_base_path)
            except ValueError: return 0

        def go_prev():
            idx = get_safe_index()
            st.session_state.current_base_path = st.session_state.dataset_list[(idx - 1) % len(st.session_state.dataset_list)]

        def go_next():
            idx = get_safe_index()
            st.session_state.current_base_path = st.session_state.dataset_list[(idx + 1) % len(st.session_state.dataset_list)]
        
        col_prev, col_sel, col_next = st.columns([1, 4, 1])
        with col_prev: st.button("⬅️ Previous", on_click=go_prev, width="stretch")
        with col_sel:
            st.selectbox("Select Dataset", options=st.session_state.dataset_list, format_func=get_display_name, key='current_base_path', label_visibility="collapsed")
        with col_next: st.button("Next ➡️", on_click=go_next, width="stretch")
            
            selected_base_path = st.session_state.current_base_path
        if selected_base_path and selected_base_path in st.session_state.datasets:
            data = st.session_state.datasets[selected_base_path]
            is_cleared = data.get('cleared', False)
            
            if "No flips detected" in data['status']: st.success(data['status'])
            elif "Type 2" in data['status']: st.info(data['status'])
            else: st.warning(data['status'])
                
            if data['flips']:
                taus = data['scan_original'].A.columns[1:].astype(float)
                flip_desc = ", ".join([f"τ={taus[f['tau_idx']]}ps ({f['type']})" for f in data['flips']])
                st.write(f"**Detected Phase Flips:** {flip_desc}")
            
            if is_cleared:
                st.warning("🔒 This scan is cleared and locked. Uncheck 'Scan cleared' below to edit.")

            with st.expander("⚙️ Re-evaluate Dataset with New Threshold"):
                col1, col2 = st.columns([2, 1])
                new_thresh = col1.number_input("New Detection Threshold (Sigma)", value=4.0, step=0.5, key="new_thresh_input", disabled=is_cleared)
                if col2.button("Re-detect & Correct", width="stretch", disabled=is_cleared):
                    try:
                        updated_data = auto_correct_dataset(selected_base_path, new_thresh, scan_orig=data['scan_original'])
                        st.session_state.datasets[selected_base_path] = updated_data
                        st.session_state.current_base_path = selected_base_path
                        rotate_dataset_list(selected_base_path)
                    except Exception as e: st.error(f"Error: {e}")
                    st.rerun()
            
            with st.expander("➕ Force Manual Correction"):
                c_man1, c_man2, c_man3, c_man4 = st.columns([1.5, 2, 1.5, 1])
                taus_list = data['scan_original'].A.columns[1:].astype(float)
                manual_tau = c_man1.selectbox("Delay τ (ps):", options=taus_list, key=f"manual_tau_{selected_base_path}", disabled=is_cleared)
                manual_how_str = c_man2.selectbox("Method:", options=["1 - Average Adjacent", "2 - Analytical Math"], key=f"manual_how_{selected_base_path}", disabled=is_cleared)
                manual_how = int(manual_how_str.split(" -")[0])
                manual_type = c_man3.selectbox("Flip Type:", options=["both", "A", "B"], key=f"manual_type_{selected_base_path}", disabled=is_cleared)
                with c_man4:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("Apply", width="stretch", key=f"force_btn_{selected_base_path}", disabled=is_cleared):
                        tau_idx = list(taus_list).index(manual_tau)
                        data['scan_corrected'].correct_flip(tau_idx, manual_type, how=manual_how)
                        data['flips'].append({'tau_idx': tau_idx, 'type': manual_type, 'how': manual_how})
                        data['status'] = f"⚠️ Manual Type {manual_how} applied at τ = {manual_tau} ps."
                        st.session_state.datasets[selected_base_path] = data
                        rotate_dataset_list(selected_base_path)
                        st.rerun()
            
            st.divider()
            col_bef, col_aft = st.columns(2)
            with col_bef:
                st.markdown(f"**Original Data**")
                st.plotly_chart(plotly_2x2_grid(data['scan_original'], "Raw Data"), width="stretch")
            with col_aft:
                st.markdown(f"**Final Data**")
                st.plotly_chart(plotly_2x2_grid(data['scan_corrected'], "Corrected Data"), width="stretch")

            st.divider()
            c_flags1, c_flags2 = st.columns(2)
            with c_flags1:
                is_noisy = st.checkbox("Flag scan as noisy", value=data.get('noisy', False), key=f"noisy_{selected_base_path}")
                if is_noisy != data.get('noisy', False):
                    st.session_state.datasets[selected_base_path]['noisy'] = is_noisy
                    st.rerun()
                if is_noisy:
                    st.warning("⚠️ This scan is flagged as noisy.")
            
            with c_flags2:
                is_cleared_check = st.checkbox("Scan cleared", value=is_cleared, key=f"cleared_{selected_base_path}")
                if is_cleared_check != is_cleared:
                    st.session_state.datasets[selected_base_path]['cleared'] = is_cleared_check
                    st.rerun()
                if is_cleared_check:
                    st.success("🔒 Scan verified and cleared.")

# --- TAB 2: AVERAGING ---
with tab_averaging:
    if not st.session_state.datasets:
        st.info("No datasets loaded. Load and correct files in Tab 1 first.")
    else:
        st.subheader("Grouped Scans for Averaging")
        
        # Grouping logic
        groups = {}
        for base_path in st.session_state.datasets:
            root = get_root_name(base_path)
            if root not in groups: groups[root] = []
            groups[root].append(base_path)
        
        # Filter groups with multiple scans or just show all?
        # User said "average the A, B and AB results from experiments that had multiple scans."
        # But maybe they want to see all groups.
        
        group_list = sorted(list(groups.keys()))
        for root in group_list:
            scans = groups[root]
            base_name = os.path.basename(root)
            
            with st.expander(f"📦 Group: {base_name} ({len(scans)} scans)", expanded=(len(scans) > 1)):
                st.write("**Select scans to include in the average:**")
                selected_scans = []
                for s in scans:
                    status = st.session_state.datasets[s]['status']
                    is_noisy = st.session_state.datasets[s].get('noisy', False)
                    noisy_tag = " ⚠️ [NOISY]" if is_noisy else ""
                    # Use a unique key for each checkbox
                    if st.checkbox(f"`{os.path.basename(s)}`: {status}{noisy_tag}", value=not is_noisy, key=f"check_{s}"):
                        selected_scans.append(s)
                
                if len(selected_scans) >= 1:
                    button_label = f"🚀 Average and Save {len(selected_scans)} Scans" if len(selected_scans) > 1 else "🚀 Save Corrected Scan"
                    if st.button(button_label, key=f"avg_{root}"):
                        with st.spinner(f"Processing {len(selected_scans)} scan(s)..."):
                            try:
                                first_scan = st.session_state.datasets[selected_scans[0]]['scan_corrected']
                                time_axis = first_scan.A['time'].values
                                tau_cols = first_scan.A.columns[1:]
                                
                                if len(selected_scans) > 1:
                                    sum_A = np.zeros_like(first_scan.A.drop(columns='time').values)
                                    sum_B = np.zeros_like(first_scan.B.drop(columns='time').values)
                                    sum_AB = np.zeros_like(first_scan.AB.drop(columns='time').values)
                                    
                                    for s in selected_scans:
                                        curr = st.session_state.datasets[s]['scan_corrected']
                                        sum_A += curr.A.drop(columns='time').values
                                        sum_B += curr.B.drop(columns='time').values
                                        sum_AB += curr.AB.drop(columns='time').values
                                    
                                    avg_A_data = sum_A / len(selected_scans)
                                    avg_B_data = sum_B / len(selected_scans)
                                    avg_AB_data = sum_AB / len(selected_scans)
                                else:
                                    # Just one scan selected
                                    avg_A_data = first_scan.A.drop(columns='time').values
                                    avg_B_data = first_scan.B.drop(columns='time').values
                                    avg_AB_data = first_scan.AB.drop(columns='time').values
                                
                                # Create DataFrames
                                def make_df(data):
                                    df = pd.DataFrame(data, columns=tau_cols)
                                    df.insert(0, 'time', time_axis)
                                    return df
                                
                                avg_A = make_df(avg_A_data)
                                avg_B = make_df(avg_B_data)
                                avg_AB = make_df(avg_AB_data)
                                
                                # SAVE LOGIC
                                parent_of_root = os.path.dirname(root)
                                if os.path.basename(parent_of_root) == 'raw_files':
                                    output_root = os.path.join(os.path.dirname(parent_of_root), os.path.basename(root))
                                    raw_dir = parent_of_root
                                    move_required = False
                                else:
                                    output_root = root
                                    raw_dir = os.path.join(parent_of_root, 'raw_files')
                                    os.makedirs(raw_dir, exist_ok=True)
                                    move_required = True
                                
                                # 1. Move ALL original files to raw_files (if not already there)
                                if move_required:
                                    for s in scans:
                                        for ch in ['A', 'B', 'AB']:
                                            orig_f = f"{s}_{ch}.csv"
                                            if os.path.exists(orig_f):
                                                shutil.move(orig_f, os.path.join(raw_dir, os.path.basename(orig_f)))
                                
                                # 2. Save result to the output_root location
                                def save_with_header(df, path, original_sample_path, ch):
                                    source_file = os.path.join(raw_dir, os.path.basename(f"{original_sample_path}_{ch}.csv"))
                                    header = ""
                                    if os.path.exists(source_file):
                                        with open(source_file, 'r') as f:
                                            header = f.readline().strip()
                                    
                                    data_to_write = df.drop(columns='time').values.T
                                    np.savetxt(path, data_to_write, delimiter=',', header=header, comments='')

                                save_with_header(avg_A, f"{output_root}_A.csv", selected_scans[0], 'A')
                                save_with_header(avg_B, f"{output_root}_B.csv", selected_scans[0], 'B')
                                save_with_header(avg_AB, f"{output_root}_AB.csv", selected_scans[0], 'AB')
                                
                                if len(selected_scans) > 1:
                                    st.success(f"Successfully averaged {len(selected_scans)} scans into `{os.path.basename(output_root)}`.")
                                else:
                                    st.success(f"Successfully saved corrected scan `{os.path.basename(output_root)}`.")
                                    
                                if move_required:
                                    st.info(f"Originals moved to `{os.path.basename(raw_dir)}/`.")
                                else:
                                    st.info(f"Result saved in parent directory: `{os.path.dirname(output_root)}/`.")
                                st.balloons()
                            except Exception as e:
                                st.error(f"Error during saving: {e}")
                else:
                    st.warning("No scans selected.")

st.sidebar.divider()
st.sidebar.info("This GUI combines Phase Flip Correction with Scan Averaging. Correct your scans in Tab 1, then use Tab 2 to average groups of scans.")
