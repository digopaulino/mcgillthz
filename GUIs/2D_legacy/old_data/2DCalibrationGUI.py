import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import subprocess
import sys

# --- DYNAMIC PATH RESOLUTION ---
# Ensure the parent directory is in sys.path to allow importing from mcgillthz
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))  # GUIs/2D_legacy/<folder>/ -> repository root
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mcgillthz.twodim_analysis import run_2d_calibration

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="2D THz Calibration", layout="wide")

st.title("2D THz Spectroscopy Calibration")
st.markdown("""
This interface generates the calibration file for the 2DTS setup.
1. Click **Browse File** to locate your calibration data.
2. Adjust the fitting parameters and the peak detection mode.
3. Click **Run Calibration** to visualize the fits.
4. If the fits look correct, click **Save Calibration**.
""")

# --- HELPER FUNCTION: ISOLATED FILE BROWSER ---
def select_file():
    """
    Opens a native OS file dialog using an isolated subprocess.
    This prevents macOS 'Tcl_WaitForEvent' threading crashes when using Tkinter inside Streamlit.
    """
    script = """
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.attributes('-topmost', True)
root.withdraw()
file_path = filedialog.askopenfilename(
    title="Select Calibration Data",
    filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
)
print(file_path)
"""
    # Run the tiny Tkinter script in a separate Python process
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    return result.stdout.strip()

def count_delay_steps(path):
    """Returns the number of data rows (delay steps) in the calibration file, or None if unreadable."""
    try:
        return len(pd.read_csv(path, header=None, skiprows=1))
    except Exception:
        return None

# --- STATE MANAGEMENT ---
# Initialize persistent variables in session_state
if 'file_path' not in st.session_state:
    st.session_state.file_path = ""
if 'calibration_data' not in st.session_state:
    st.session_state.calibration_data = None
if 'loaded_file_path' not in st.session_state:
    st.session_state.loaded_file_path = None
if 'n_delay_steps' not in st.session_state:
    st.session_state.n_delay_steps = None
if 'max_time' not in st.session_state:
    st.session_state.max_time = 18

def clear_calibration_state():
    """Clears the stored calibration data if the user changes a parameter."""
    st.session_state.calibration_data = None

# --- SIDEBAR: INPUT & OUTPUT SETTINGS ---
st.sidebar.header("1. Input/Output Files")

# Browse Button
if st.sidebar.button("📁 Browse File"):
    chosen_path = select_file()
    if chosen_path:  # Only update if the user didn't hit 'Cancel'
        st.session_state.file_path = chosen_path
        clear_calibration_state()
        st.rerun() # Refresh the UI immediately to show the path

# Text input showing the chosen path
file_path = st.sidebar.text_input(
    "Absolute Path to Calibration Data (.csv)",
    value=st.session_state.file_path,
    on_change=clear_calibration_state
)
st.session_state.file_path = file_path # Sync state

# When a new input file is loaded, set the Max Time Index to its number of delay steps
if file_path != st.session_state.loaded_file_path:
    st.session_state.loaded_file_path = file_path
    st.session_state.n_delay_steps = count_delay_steps(file_path) if os.path.isfile(file_path) else None
    if st.session_state.n_delay_steps:
        st.session_state.max_time = st.session_state.n_delay_steps
    clear_calibration_state()

# Determine the default output path based on the input path
if file_path and os.path.isfile(file_path):
    default_out_dir = os.path.dirname(file_path)
    default_out_file = os.path.join(default_out_dir, "calibration.csv")
else:
    default_out_file = "calibration.csv"

# Output file path input
out_file_path = st.sidebar.text_input(
    "Output Calibration File",
    value=default_out_file,
    help="Where to save the resulting calibration file."
)

# --- SIDEBAR: FITTING PARAMETERS ---
st.sidebar.header("2. Fitting Parameters")

order = st.sidebar.number_input(
    "Polynomial Order (Intensity Calibration)",
    min_value=1, max_value=10, value=2, step=1,
    on_change=clear_calibration_state
)

peak_height = st.sidebar.number_input(
    "Minimum Peak Height",
    min_value=0.01, max_value=1000.0, value=1.0, step=0.1,
    on_change=clear_calibration_state
)

min_time = st.sidebar.number_input(
    "Min Time Index",
    min_value=0, max_value=9999, value=0, step=1,
    on_change=clear_calibration_state
)

max_time = st.sidebar.number_input(
    "Max Time Index",
    min_value=1, max_value=st.session_state.n_delay_steps or 9999, step=1,
    key='max_time',
    help="Defaults to the number of delay steps in the loaded file.",
    on_change=clear_calibration_state
)

peak_mode_labels = {
    "Maximum Field (Positive Peaks)": 'max',
    "Minimum Field (Negative Peaks)": 'min',
    "Absolute Value Peak (Largest Amplitude)": 'abs',
}
peak_mode_label = st.sidebar.selectbox(
    "Peak Detection Mode",
    list(peak_mode_labels.keys()),
    on_change=clear_calibration_state
)
peak_mode = peak_mode_labels[peak_mode_label]

# --- MAIN WORKFLOW: RUN CALIBRATION ---
if st.button("⚡ Run Calibration", type="primary"):
    if not file_path or not os.path.isfile(file_path):
        st.error("Please provide a valid, existing input file path before running.")
    else:
        with st.spinner("Processing data and generating fits..."):
            try:
                res = run_2d_calibration(
                    file_path=file_path,
                    min_time=min_time,
                    max_time=max_time,
                    peak_height=peak_height,
                    order=order,
                    peak_mode=peak_mode
                )
                res['order'] = order
                st.session_state.calibration_data = res

                # Report delay steps that were skipped by the backend
                n_steps = st.session_state.n_delay_steps
                actual_max = min(max_time, n_steps) if n_steps else max_time
                if n_steps and actual_max != max_time:
                    st.warning(f"Max time index truncated to {actual_max} to match data columns.")
                n_skipped = max(actual_max - min_time, 0) - len(res['times'])
                if n_skipped > 0:
                    st.warning(f"No peaks found in {n_skipped} of {actual_max - min_time} delay steps. They were left out of the fits.")

                st.success("Calibration fitted successfully! Review the plots and click **Save Calibration** to write the parameters.")

            except Exception as e:
                clear_calibration_state()
                st.error(f"An error occurred during processing: {e}")
                st.exception(e)

# --- DISPLAY PLOTS AND SAVE BUTTON ---
# This block executes if data was successfully processed and stored in the session state
if st.session_state.calibration_data is not None:
    data = st.session_state.calibration_data

    st.divider()
    st.subheader("Calibration Evaluation")

    col1, col2 = st.columns(2)

    # Plot 1: Intensity Calibration
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(data['AB_peak_pixels'], data['AB_peak_heights'], 'o', color='#2563eb', label="Extracted Peaks")
    ax1.plot(data['pixels'], data['intensity_calibration'], '--', color='#2563eb', label=f"Polynomial Fit (Order {data['order']})")
    ax1.set_xlabel('Peak Pixel')
    ax1.set_ylabel('Normalized Peak E-Field')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.set_title("Intensity Calibration")

    # Twin axis with the unnormalized peak field, aligned to the normalized scale
    ax1_twin = ax1.twinx()
    ax1_twin.set_ylabel('Peak E-Field (unnorm.)')
    max_val = np.max(np.abs(data['AB_peak_heights_raw']))
    ymin, ymax = ax1.get_ylim()
    ax1_twin.set_ylim(ymin * max_val, ymax * max_val)

    fig1.tight_layout()
    col1.pyplot(fig1)
    plt.close(fig1)

    # Plot 2: Time Calibration
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    line_func = lambda x, a, b: a * x + b
    times_fit = np.linspace(min(data['times']), max(data['times']), 100)
    ax2.plot(times_fit, line_func(times_fit, *data['pars']), '-', color='#ea580c', label="Linear Fit")
    ax2.plot(data['times'], data['AB_peak_pixels'], 'o', color='#dc2626', label="Extracted Peaks")

    text_str = f"Calibration factor:\n{data['time_pixel_cal']:.5f} ps/px"
    ax2.text(0.05, 0.95, text_str, transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#cbd5e1'))

    ax2.set_xlabel('Time (ps)')
    ax2.set_ylabel('Peak Pixel')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.set_title("Time Calibration")
    fig2.tight_layout()
    col2.pyplot(fig2)
    plt.close(fig2)

    st.info("Please review the plots above. If the fit represents the data accurately, save the calibration file.")

    # ---------------------------------------------------------
    # FILE EXPORT WORKFLOW
    # ---------------------------------------------------------
    if st.button("💾 Save Calibration", type="primary"):
        if not out_file_path:
            st.error("Please provide a valid output file path.")
        else:
            try:
                header_text = '1st row is calibrated time axis (in ps), 2nd is the pixel-dependence of the peak electric field.'

                # Save using data from session state
                np.savetxt(out_file_path,
                           [data['calibrated_time'], data['normalized_intensity']],
                           header=header_text)

                st.success(f"Calibration file successfully saved to:\n`{out_file_path}`")
                st.balloons()

            except Exception as e:
                st.error(f"Failed to save file: {e}")
