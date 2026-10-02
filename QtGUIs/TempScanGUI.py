import sys
import os
os.environ["QT_API"] = "pyside6"

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout,
    QGroupBox, QFormLayout, QLabel, QLineEdit, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QMessageBox, QTabWidget, QSplitter,
    QTableWidget, QTableWidgetItem, QCheckBox, QComboBox, QRadioButton,
    QScrollArea, QFrame, QHeaderView, QSlider, QProgressDialog
)
from PySide6.QtGui import QPalette, QColor, QIcon
from PySide6.QtCore import Qt

import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from scipy.interpolate import RegularGridInterpolator

# --- DYNAMIC PATH RESOLUTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mcgillthz.twodim_analysis import THzExp, subtract_leak_NL, fit_leak_NL, subtract_still_leak_NL, window_2d, apply_2d_gaussian_filter
from mcgillthz.fft_utils import do_fft_all_taus, do_fft
from mcgillthz.tds_analysis import get_T_tds

def robust_integrate(x, y):
    sort_idx = np.argsort(x)
    xs = x[sort_idx]
    ys = y[sort_idx]
    return np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2.0)

def extract_temperature(filename):
    match = re.search(r'(\d+(?:\.\d+)?)\s*K', filename, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None

def get_mapped_B_fft(scan):
    freq_B = scan.ft_1d_df['freq'].values
    B_complex = scan.fft_B_avg
    interp_r = np.interp(np.abs(scan.freq_t), freq_B, np.real(B_complex))
    interp_i = np.interp(np.abs(scan.freq_t), freq_B, np.imag(B_complex))
    sign_f = np.sign(scan.freq_t)
    sign_f[sign_f == 0] = 1 
    return interp_r + 1j * (interp_i * sign_f)

def get_2d_plot_data(scan, value_to_plot, log_scale, norm_method='None'):
    z_comp = scan.ft_data
    if norm_method == 'B-pulse FFT':
        B_mapped = get_mapped_B_fft(scan)
        B_conj = np.conj(B_mapped)[np.newaxis, :]
        B_mag_sq = (np.abs(B_mapped)**2)[np.newaxis, :]
        z_comp = 2 * (z_comp * B_conj) / B_mag_sq
    elif norm_method == 'B-pulse Power':
        scalar_norm = np.sum(np.abs(scan.fft_B_avg))
        z_comp = z_comp / scalar_norm

    if value_to_plot == 'Amplitude': z_2d = np.abs(z_comp)
    elif value_to_plot == 'Real': z_2d = np.real(z_comp)
    elif value_to_plot == 'Imaginary': z_2d = np.imag(z_comp)
    elif value_to_plot == 'Phase': z_2d = np.angle(z_comp)
    
    if log_scale and value_to_plot != 'Phase':
        z_2d = np.log10(np.where(np.abs(z_2d) > 0, np.abs(z_2d), 1e-10))
    return z_2d

def get_tf_plot_data(scan, value_to_plot, log_scale, norm_method='None'):
    temp_df = scan.ft_1d_df.copy()
    if norm_method == 'B-pulse FFT':
        conj = np.conj(scan.fft_B_avg)[:, np.newaxis]
        mag_sq = (np.abs(scan.fft_B_avg)**2)[:, np.newaxis]
        cols = temp_df.columns.drop('freq')
        temp_df[cols] = (temp_df[cols].values * conj) / mag_sq
    elif norm_method == 'B-pulse Power':
        scalar_norm = np.sum(np.abs(scan.fft_B_avg))
        cols = temp_df.columns.drop('freq')
        temp_df[cols] = temp_df[cols].values / scalar_norm

    z_comp_1d = temp_df.drop(columns='freq').values.T
    if value_to_plot == 'Amplitude': z_1d = np.abs(z_comp_1d)
    elif value_to_plot == 'Real': z_1d = np.real(z_comp_1d)
    elif value_to_plot == 'Imaginary': z_1d = np.imag(z_comp_1d)
    elif value_to_plot == 'Phase': z_1d = np.angle(z_comp_1d)

    if log_scale and value_to_plot != 'Phase':
        z_1d = np.log10(np.where(np.abs(z_1d) > 0, np.abs(z_1d), 1e-10))
    return z_1d

def get_cross_section(scan, line_def, x_axis_type, y_axis_type, norm_method='None'):
    z_comp = scan.ft_data
    if norm_method == 'B-pulse FFT':
        B_mapped = get_mapped_B_fft(scan)
        B_conj = np.conj(B_mapped)[np.newaxis, :]
        B_mag_sq = (np.abs(B_mapped)**2)[np.newaxis, :]
        z_comp = 2 * (z_comp * B_conj) / B_mag_sq
    elif norm_method == 'B-pulse Power':
        scalar_norm = np.sum(np.abs(scan.fft_B_avg))
        z_comp = z_comp / scalar_norm

    interp_r = RegularGridInterpolator((scan.freq_tau, scan.freq_t), np.real(z_comp), bounds_error=False, fill_value=np.nan)
    interp_i = RegularGridInterpolator((scan.freq_tau, scan.freq_t), np.imag(z_comp), bounds_error=False, fill_value=np.nan)
    
    t_min, t_max = scan.freq_t.min(), scan.freq_t.max()
    tau_min, tau_max = scan.freq_tau.min(), scan.freq_tau.max()
    
    is_vert = line_def['is_vertical']
    if is_vert and x_axis_type == "Probe Frequency (ν_t)": return None, None, None
        
    if is_vert:
        vtau_arr = np.linspace(tau_min, tau_max, 500)
        vt_arr = np.full_like(vtau_arr, line_def['x_val'])
    else:
        vt_full = np.linspace(t_min, t_max, 500)
        vtau_full = line_def['m'] * vt_full + line_def['b']
        mask = (vtau_full >= tau_min) & (vtau_full <= tau_max)
        if not np.any(mask): return None, None, None
        vt_arr = vt_full[mask]
        vtau_arr = vtau_full[mask]
    
    pts = np.column_stack((vtau_arr, vt_arr))
    z_r = interp_r(pts)
    z_i = interp_i(pts)
    z_comp_cs = z_r + 1j * z_i
    
    if y_axis_type == 'Amplitude': y_vals = np.abs(z_comp_cs)
    elif y_axis_type == 'Real': y_vals = np.real(z_comp_cs)
    elif y_axis_type == 'Imaginary': y_vals = np.imag(z_comp_cs)
    elif y_axis_type == 'Phase': y_vals = np.angle(z_comp_cs)
    
    if x_axis_type == "Probe Frequency (ν_t)":
        return vt_arr, y_vals, "Probe Frequency ν_t (THz)"
    return vtau_arr, y_vals, "Excitation Frequency ν_τ (THz)"


class TempScanGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("2D THz Temperature Scan Comparison")
        self.resize(1400, 900)
        self.temp_scans = {}
        self.sorted_temps = []
        self.folder_path = ""
        self.config_loaded = {}
        self.global_fft_max = 1.0
        
        # Linear Ref & Mapping state
        self.linear_refs = {}
        self.dataset_ref_map = {}
        self.absorption_results = {}

        # Stylesheet
        QApplication.instance().setStyleSheet("""
            QMainWindow, QDialog, QMessageBox {
                background-color: #f8fafc;
                color: #0f172a;
                font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
            }
            QGroupBox {
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
                color: #0f172a;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 4px;
            }
            QLabel {
                color: #475569;
                font-weight: normal;
            }
            QLineEdit, QTableWidget {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 4px;
                color: #0f172a;
            }
            QPushButton {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 6px 12px;
                color: #0f172a;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e2e8f0;
            }
            QTabWidget::panel {
                border: 1px solid #cbd5e1;
                background-color: #ffffff;
                border-radius: 8px;
            }
            QTabBar::tab {
                background: #e2e8f0;
                color: #475569;
                padding: 8px 12px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                color: #0f172a;
                font-weight: bold;
                border-bottom: 2px solid #2563eb;
            }
        """)

        # Main Tab Widget
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.setup_tab_1()
        self.setup_tab_2()
        self.setup_tab_3()
        self.setup_tab_4()
        self.setup_tab_5()

    def create_interactive_plot(self, canvas):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        toolbar = NavigationToolbar(canvas, self)
        layout.addWidget(toolbar)
        layout.addWidget(canvas)
        return widget

    # ----------------------------------------------------
    # TAB 1: Import & Raw Data
    # ----------------------------------------------------
    def setup_tab_1(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        ctrl_content = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_content)
        ctrl_layout.setSpacing(10)
        
        grp_import = QGroupBox("Import Files")
        form_import = QFormLayout(grp_import)
        self.edit_dir = QLineEdit()
        self.edit_dir.setReadOnly(True)
        self.btn_select_files = QPushButton("📁 Select Files")
        self.btn_select_files.clicked.connect(self.select_files)
        form_import.addRow("Active Directory:", self.edit_dir)
        form_import.addRow("", self.btn_select_files)
        ctrl_layout.addWidget(grp_import)
        
        grp_params = QGroupBox("Temperature Scans")
        vbox_params = QVBoxLayout(grp_params)
        
        self.table_files = QTableWidget(0, 3)
        self.table_files.setHorizontalHeaderLabels(["Order", "File Name", "Temp (K)"])
        self.table_files.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        vbox_params.addWidget(self.table_files)
        
        self.btn_confirm_sort = QPushButton("✅ Confirm & Sort")
        self.btn_confirm_sort.clicked.connect(self.confirm_and_sort)
        self.btn_process = QPushButton("🚀 Process & Load All Data")
        self.btn_process.clicked.connect(self.process_all_data)
        vbox_params.addWidget(self.btn_confirm_sort)
        vbox_params.addWidget(self.btn_process)
        ctrl_layout.addWidget(grp_params)
        
        grp_inspect = QGroupBox("Inspect Grid Plot")
        form_inspect = QFormLayout(grp_inspect)
        self.combo_tab1_scan = QComboBox()
        self.combo_tab1_scan.currentIndexChanged.connect(self.update_tab1_plot)
        self.spin_t1_vmin_lin = QDoubleSpinBox()
        self.spin_t1_vmin_lin.setRange(-10, 10)
        self.spin_t1_vmin_lin.setValue(-0.1)
        self.spin_t1_vmin_lin.setDecimals(3)
        self.spin_t1_vmax_lin = QDoubleSpinBox()
        self.spin_t1_vmax_lin.setRange(-10, 10)
        self.spin_t1_vmax_lin.setValue(0.1)
        self.spin_t1_vmax_lin.setDecimals(3)
        self.spin_t1_vmin_nl = QDoubleSpinBox()
        self.spin_t1_vmin_nl.setRange(-10, 10)
        self.spin_t1_vmin_nl.setValue(-0.01)
        self.spin_t1_vmin_nl.setDecimals(3)
        self.spin_t1_vmax_nl = QDoubleSpinBox()
        self.spin_t1_vmax_nl.setRange(-10, 10)
        self.spin_t1_vmax_nl.setValue(0.01)
        self.spin_t1_vmax_nl.setDecimals(3)
        
        form_inspect.addRow("Dataset:", self.combo_tab1_scan)
        form_inspect.addRow("vmin (A/B/AB):", self.spin_t1_vmin_lin)
        form_inspect.addRow("vmax (A/B/AB):", self.spin_t1_vmax_lin)
        form_inspect.addRow("vmin (NL):", self.spin_t1_vmin_nl)
        form_inspect.addRow("vmax (NL):", self.spin_t1_vmax_nl)
        
        btn_update_t1 = QPushButton("Update Plot")
        btn_update_t1.clicked.connect(self.update_tab1_plot)
        form_inspect.addRow("", btn_update_t1)
        ctrl_layout.addWidget(grp_inspect)
        
        ctrl_layout.addStretch()
        scroll.setWidget(ctrl_content)
        layout.addWidget(scroll)
        
        # Right Plot
        self.fig_t1 = Figure(figsize=(8, 6))
        self.canvas_t1 = FigureCanvas(self.fig_t1)
        layout.addWidget(self.create_interactive_plot(self.canvas_t1), 1)
        
        self.tabs.addTab(tab, "1. Import & Raw Data")

    def select_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(self, "Select 2D Data Files to Import", "", "CSV Files (*.csv);;All Files (*.*)")
        if not file_paths:
            return
        
        basenames = set()
        for p in file_paths:
            base = p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')
            basenames.add(base)
        bases = sorted(list(basenames))
        if not bases:
            QMessageBox.critical(self, "Error", "No valid dataset files found.")
            return
        
        self.folder_path = os.path.dirname(bases[0])
        self.edit_dir.setText(self.folder_path)
        
        self.table_files.setRowCount(len(bases))
        for idx, b in enumerate(bases):
            item_order = QTableWidgetItem(str(idx))
            item_name = QTableWidgetItem(os.path.basename(b))
            item_name.setFlags(item_name.flags() ^ Qt.ItemIsEditable)
            
            # Automatically extract temp
            t_val = extract_temperature(os.path.basename(b))
            if t_val is None: t_val = float(idx)
            item_val = QTableWidgetItem(str(t_val))
            
            item_val.setData(Qt.UserRole, b)
            
            self.table_files.setItem(idx, 0, item_order)
            self.table_files.setItem(idx, 1, item_name)
            self.table_files.setItem(idx, 2, item_val)

    def confirm_and_sort(self):
        rows = []
        for i in range(self.table_files.rowCount()):
            try:
                order = int(self.table_files.item(i, 0).text())
                name = self.table_files.item(i, 1).text()
                val = float(self.table_files.item(i, 2).text())
                path = self.table_files.item(i, 2).data(Qt.UserRole)
                rows.append((order, name, val, path))
            except ValueError:
                QMessageBox.critical(self, "Error", "Invalid numerical values in Order or Temp fields.")
                return
        
        rows.sort(key=lambda x: x[0])
        self.table_files.setRowCount(0)
        self.table_files.setRowCount(len(rows))
        for idx, (order, name, val, path) in enumerate(rows):
            item_order = QTableWidgetItem(str(order))
            item_name = QTableWidgetItem(name)
            item_name.setFlags(item_name.flags() ^ Qt.ItemIsEditable)
            item_val = QTableWidgetItem(str(val))
            item_val.setData(Qt.UserRole, path)
            
            self.table_files.setItem(idx, 0, item_order)
            self.table_files.setItem(idx, 1, item_name)
            self.table_files.setItem(idx, 2, item_val)

    def process_all_data(self):
        if self.table_files.rowCount() == 0:
            QMessageBox.warning(self, "No Files", "Please select files first.")
            return
            
        calib_path = os.path.join(self.folder_path, "calibration.csv")
        config_path = os.path.join(self.folder_path, "analysis_config.json")
        has_calib = os.path.exists(calib_path)
        
        defaults = {
            'apply_calibration': True,
            'fft_window_type': 'hann', 'fft_min_time': -6.0, 'fft_max_time': 6.0, 'fft_pad_p2': 1,
            'apply_leak_A': True, 'leak_tau_min': 0.0, 'leak_tau_max': 5.0, 'leak_t_min': -7.0, 'leak_t_max': -1.0, 'leak_method': 'Fit',
            'apply_leak_B': False, 'leak_tau_min_B': 0.0, 'leak_tau_max_B': 1.0, 'leak_t_min_B': -1.0, 'leak_t_max_B': 2.0, 'leak_method_B': 'Average',
            'win_w_type': 'tukey', 'win_tukey_alpha': 0.5, 'win_min_time': -9.0, 'win_max_time': 10.0,
            'win_flat_tau_start': -0.5, 'win_flat_tau_end': 1.5, 'win_min_tau': -1.5, 'win_max_tau': 2.5,
            'win_sub_baseline': False, 'win_t_base_min': -2.0, 'win_t_base_max': -1.0,
            'fft2d_Nt': 1024, 'fft2d_Ntau': 128
        }
        
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    raw_cfg = json.load(f)
                cfg = {}
                for k, v in raw_cfg.items():
                    if k in ['plotting', 'active', 'active_plotting', 'plotting_settings'] and isinstance(v, dict):
                        for pk, pv in v.items():
                            cfg[pk] = pv
                    else:
                        cfg[k] = v
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load analysis_config.json: {e}")
                return
            for k, v in defaults.items():
                if k not in cfg: cfg[k] = v
            self.config_loaded = cfg
        else:
            QMessageBox.information(self, "Info", "No analysis_config.json found. Using fallback defaults.")
            self.config_loaded = defaults
            
        cfg = self.config_loaded
        use_calib = cfg.get('apply_calibration', True) and has_calib
        w_type_fft = ('tukey', 0.5) if cfg.get('fft_window_type') == 'tukey (alpha=0.5)' else cfg.get('fft_window_type', 'hann')
        
        self.temp_scans = {}
        global_max_fft = 0.0
        
        progress = QProgressDialog("Processing Temperature Scans...", "Cancel", 0, self.table_files.rowCount(), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.show()
        
        for i in range(self.table_files.rowCount()):
            if progress.wasCanceled():
                break
            val = float(self.table_files.item(i, 2).text())
            base = self.table_files.item(i, 2).data(Qt.UserRole)
            
            progress.setLabelText(f"Processing: {os.path.basename(base)} ({val} K)...")
            progress.setValue(i)
            QApplication.processEvents()
            
            try:
                scan = THzExp(base, calibration_file=calib_path if use_calib else None, shift_times=True, verbose=False)
                
                # 1. Channel Leakage Subtraction (Done first on raw scan.NL)
                current_no_bg = scan.NL.copy()
                # Subtraction Helpers
                def do_sub_A(input_bg):
                    taumin, taumax = cfg.get('leak_tau_min', 0.0), cfg.get('leak_tau_max', 5.0)
                    tmin, tmax = cfg.get('leak_t_min', -7.0), cfg.get('leak_t_max', -1.0)
                    if cfg.get('leak_method', 'Fit') == 'Average':
                        return subtract_leak_NL(input_bg, taumin, taumax, tmin, tmax, tau_step=scan.tau_step)
                    else:
                        res, _ = fit_leak_NL(input_bg, scan.A, taumin, taumax, tmin, tmax, tau_step=scan.tau_step)
                        return res
                
                def do_sub_B(input_bg):
                    from mcgillthz.twodim_analysis import subtract_still_leak_NL
                    taumin_B, taumax_B = cfg.get('leak_tau_min_B', 0.0), cfg.get('leak_tau_max_B', 1.0)
                    tmin_B, tmax_B = cfg.get('leak_t_min_B', -1.0), cfg.get('leak_t_max_B', 2.0)
                    if cfg.get('leak_method_B', 'Average') == 'Average':
                        return subtract_still_leak_NL(input_bg, taumin_B, taumax_B, tmin_B, tmax_B, tau_step=scan.tau_step)
                    else:
                        res, _ = fit_leak_NL(input_bg, scan.B, taumin_B, taumax_B, tmin_B, tmax_B, tau_step=scan.tau_step)
                        return res

                order = cfg.get('leak_sub_order', 'Channel A first')
                
                if order == "Channel A first":
                    if cfg.get('apply_leak_A', True):
                        current_no_bg = do_sub_A(current_no_bg)
                    if cfg.get('apply_leak_B', False):
                        current_no_bg = do_sub_B(current_no_bg)
                        
                elif order == "Channel B first":
                    if cfg.get('apply_leak_B', False):
                        current_no_bg = do_sub_B(current_no_bg)
                    if cfg.get('apply_leak_A', True):
                        current_no_bg = do_sub_A(current_no_bg)
                        
                elif order == "Simultaneous":
                    leak_A_data = None
                    leak_B_data = None
                    if cfg.get('apply_leak_A', True):
                        res_A = do_sub_A(scan.NL.copy())
                        leak_A_data = scan.NL.drop(columns='time').values - res_A.drop(columns='time').values
                    if cfg.get('apply_leak_B', False):
                        res_B = do_sub_B(scan.NL.copy())
                        leak_B_data = scan.NL.drop(columns='time').values - res_B.drop(columns='time').values
                        
                    current_data = scan.NL.drop(columns='time').values
                    if leak_A_data is not None:
                        current_data = current_data - leak_A_data
                    if leak_B_data is not None:
                        current_data = current_data - leak_B_data
                    current_no_bg = pd.DataFrame(current_data, columns=scan.NL.columns[1:])
                    current_no_bg.insert(0, 'time', scan.NL['time'].values)

                scan.no_bg = current_no_bg
                
                # 2. Individual FFTs (using leakage-subtracted scan.no_bg for NL)
                scan.fft_A, _ = do_fft_all_taus(scan.A, window=w_type_fft, min_time=cfg['fft_min_time'], max_time=cfg['fft_max_time'], pad_power2=cfg['fft_pad_p2'])
                scan.fft_B, _ = do_fft_all_taus(scan.B, window=w_type_fft, min_time=cfg['fft_min_time'], max_time=cfg['fft_max_time'], pad_power2=cfg['fft_pad_p2'])
                scan.fft_AB, _ = do_fft_all_taus(scan.AB, window=w_type_fft, min_time=cfg['fft_min_time'], max_time=cfg['fft_max_time'], pad_power2=cfg['fft_pad_p2'])
                scan.fft_NL, _ = do_fft_all_taus(scan.no_bg, window=w_type_fft, min_time=cfg['fft_min_time'], max_time=cfg['fft_max_time'], pad_power2=cfg['fft_pad_p2'])
                
                a_max = np.nanmax(np.abs(scan.fft_A.drop(columns='freq').values))
                b_max = np.nanmax(np.abs(scan.fft_B.drop(columns='freq').values))
                global_max_fft = max(global_max_fft, a_max, b_max)
                
                t_win = (cfg['win_w_type'], cfg['win_tukey_alpha']) if cfg['win_w_type'] == 'tukey' else cfg['win_w_type']
                scan.windowed = window_2d(scan.no_bg, t_window=t_win, 
                                          flat_tau_start=cfg['win_flat_tau_start'], flat_tau_end=cfg['win_flat_tau_end'], 
                                          min_tau=cfg['win_min_tau'], max_tau=cfg['win_max_tau'],
                                          min_time=cfg['win_min_time'], max_time=cfg['win_max_time'],
                                          subtract_baseline=cfg['win_sub_baseline'], 
                                          t_base_min=cfg['win_t_base_min'], t_base_max=cfg['win_t_base_max'])
                
                scan.do_2dfft(data=scan.windowed, window=None, Nt=cfg['fft2d_Nt'], Ntau=cfg['fft2d_Ntau'])
                pad_p2 = int(max(1, np.log2(cfg['fft2d_Nt'])))
                scan.ft_1d_df, _ = do_fft_all_taus(scan.windowed, window=None, min_time=-np.inf, max_time=np.inf, pad_power2=pad_p2)
                
                fft_B_win_amp, fft_B_win_phase = do_fft_all_taus(scan.B, window=t_win, min_time=cfg['win_min_time'], max_time=cfg['win_max_time'], pad_power2=pad_p2)
                fft_B_win_comp = fft_B_win_amp.iloc[:, 1:].values * np.exp(-1J * fft_B_win_phase.iloc[:, 1:].values)
                scan.fft_B_avg = fft_B_win_comp.mean(axis=1)
                
                if all(k in cfg for k in ['gauss_center_t', 'gauss_center_tau', 'gauss_fwhm_t', 'gauss_fwhm_tau']):
                    try:
                        filtered_df = apply_2d_gaussian_filter(scan, cfg['gauss_center_t'], cfg['gauss_center_tau'], cfg['gauss_fwhm_t'], cfg['gauss_fwhm_tau'])
                        scan.filtered_df = filtered_df
                        t7_amp_df, t7_phase_df = do_fft_all_taus(filtered_df, window=t_win, min_time=cfg['win_min_time'], max_time=cfg['win_max_time'], pad_power2=pad_p2)
                        scan.filtered_tf_df = pd.concat([t7_amp_df.iloc[:,0], t7_amp_df.iloc[:,1:] * np.exp(-1J*t7_phase_df.iloc[:,1:])], axis=1)
                        scan.fft_B_avg_t7 = scan.fft_B_avg
                    except Exception as fe:
                        print(f"Gaussian filter failed: {fe}")
                
                self.temp_scans[val] = scan
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to process {os.path.basename(base)}: {e}")
                
        progress.setValue(self.table_files.rowCount())
        self.global_fft_max = float(global_max_fft)
        self.sorted_temps = sorted(list(self.temp_scans.keys()))
        
        # Populate Comboboxes
        self.combo_tab1_scan.clear()
        self.combo_tab2_scan.clear()
        self.combo_tab4_scan.clear()
        for k in self.sorted_temps:
            self.combo_tab1_scan.addItem(f"{k} K", k)
            self.combo_tab2_scan.addItem(f"{k} K", k)
            self.combo_tab4_scan.addItem(f"{k} K", k)
            
        self.update_tab1_plot()
        self.update_tab2_selectors()
        self.update_tab3_selectors()
        self.update_tab4_selectors()
        self.update_tab5_mapping_table()
        
        QMessageBox.information(self, "Success", "All temperature scans processed successfully!")

    def update_tab1_plot(self):
        key = self.combo_tab1_scan.currentData()
        if key is None or key not in self.temp_scans:
            return
        scan = self.temp_scans[key]
        self.fig_t1.clear()
        axes = self.fig_t1.subplots(2, 2, sharex=True, sharey=True)
        dfs = [scan.AB, scan.NL, scan.A, scan.B]
        titles = ['AB Channel', 'Nonlinear (NL)', 'A Channel', 'B Channel']
        
        vmin_lin = self.spin_t1_vmin_lin.value()
        vmax_lin = self.spin_t1_vmax_lin.value()
        vmin_nl = self.spin_t1_vmin_nl.value()
        vmax_nl = self.spin_t1_vmax_nl.value()
        
        for idx, ax in enumerate(axes.flat):
            df = dfs[idx]
            t = df['time'].values
            tau = df.columns[1:].astype(float)
            z = df.drop(columns='time').values.T
            vmin = vmin_nl if idx == 1 else vmin_lin
            vmax = vmax_nl if idx == 1 else vmax_lin
            
            im = ax.imshow(z, cmap='RdBu_r', vmin=vmin, vmax=vmax,
                           extent=[t.min(), t.max(), tau.min(), tau.max()],
                           origin='lower', aspect='auto', interpolation='nearest')
            ax.set_title(titles[idx], fontsize=9)
            self.fig_t1.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
        self.fig_t1.tight_layout()
        self.canvas_t1.draw()

    # ----------------------------------------------------
    # TAB 2: Individual Temp Viewer
    # ----------------------------------------------------
    def setup_tab_2(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        ctrl_content = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_content)
        ctrl_layout.setSpacing(10)
        
        grp_controls = QGroupBox("Plot settings")
        form = QFormLayout(grp_controls)
        self.combo_tab2_scan = QComboBox()
        self.combo_tab2_scan.currentIndexChanged.connect(self.plot_tab2)
        
        self.combo_t2_plotval = QComboBox()
        self.combo_t2_plotval.addItems(['Amplitude', 'Real', 'Imaginary', 'Phase'])
        self.combo_t2_plotval.currentIndexChanged.connect(self.plot_tab2)
        
        self.combo_t2_cmap = QComboBox()
        self.combo_t2_cmap.addItems(['magma', 'jet', 'viridis', 'cividis', 'inferno', 'blackbody', 'bwr', 'icefire'])
        self.combo_t2_cmap.setCurrentText('magma')
        self.combo_t2_cmap.currentIndexChanged.connect(self.plot_tab2)
        
        self.chk_t2_log = QCheckBox("Log Scale")
        self.chk_t2_log.stateChanged.connect(self.plot_tab2)
        
        self.combo_t2_norm = QComboBox()
        self.combo_t2_norm.addItems(['None', 'B-pulse FFT', 'B-pulse Power'])
        self.combo_t2_norm.currentIndexChanged.connect(self.plot_tab2)
        
        self.spin_t2_max_p_freq = QDoubleSpinBox()
        self.spin_t2_max_p_freq.setRange(0.1, 10.0)
        self.spin_t2_max_p_freq.setValue(3.0)
        
        self.spin_t2_max_e_freq = QDoubleSpinBox()
        self.spin_t2_max_e_freq.setRange(0.1, 10.0)
        self.spin_t2_max_e_freq.setValue(2.0)
        
        self.spin_t2_vmin = QDoubleSpinBox()
        self.spin_t2_vmin.setRange(-10, 10)
        self.spin_t2_vmin.setValue(0.0)
        self.spin_t2_vmin.setDecimals(3)
        self.spin_t2_vmax = QDoubleSpinBox()
        self.spin_t2_vmax.setRange(-10, 10)
        self.spin_t2_vmax.setValue(1.0)
        self.spin_t2_vmax.setDecimals(3)
        self.chk_t2_autoscale = QCheckBox("Autoscale Color Limits")
        self.chk_t2_autoscale.setChecked(True)
        self.chk_t2_autoscale.stateChanged.connect(self.plot_tab2)
        
        form.addRow("Dataset:", self.combo_tab2_scan)
        form.addRow("Plot Value:", self.combo_t2_plotval)
        form.addRow("Colormap:", self.combo_t2_cmap)
        form.addRow("", self.chk_t2_log)
        form.addRow("Normalization:", self.combo_t2_norm)
        form.addRow("Max Probe Freq (THz):", self.spin_t2_max_p_freq)
        form.addRow("Max Excitation Freq (THz):", self.spin_t2_max_e_freq)
        form.addRow("", self.chk_t2_autoscale)
        form.addRow("vmin (2D FFT):", self.spin_t2_vmin)
        form.addRow("vmax (2D FFT):", self.spin_t2_vmax)
        ctrl_layout.addWidget(grp_controls)
        
        grp_1d = QGroupBox("1D Slice Settings")
        form_1d = QFormLayout(grp_1d)
        self.slider_t2_tau = QSlider(Qt.Horizontal)
        self.slider_t2_tau.valueChanged.connect(self.plot_tab2)
        self.lbl_t2_tau = QLabel("τ = 0.0 ps")
        
        self.spin_t2_fft_max = QDoubleSpinBox()
        self.spin_t2_fft_max.setRange(0.001, 1000.0)
        self.spin_t2_fft_max.setValue(1.0)
        
        form_1d.addRow(self.lbl_t2_tau, self.slider_t2_tau)
        form_1d.addRow("Max 1D FFT Amp:", self.spin_t2_fft_max)
        ctrl_layout.addWidget(grp_1d)
        
        btn_plot_t2 = QPushButton("Replot")
        btn_plot_t2.clicked.connect(self.plot_tab2)
        ctrl_layout.addWidget(btn_plot_t2)
        
        ctrl_layout.addStretch()
        scroll.setWidget(ctrl_content)
        layout.addWidget(scroll)
        
        # Right Plot
        self.fig_t2 = Figure(figsize=(8, 10))
        self.canvas_t2 = FigureCanvas(self.fig_t2)
        layout.addWidget(self.create_interactive_plot(self.canvas_t2), 1)
        
        self.tabs.addTab(tab, "2. Individual Temp Viewer")

    def update_tab2_selectors(self):
        key = self.combo_tab2_scan.currentData()
        if key is None or key not in self.temp_scans:
            return
        scan = self.temp_scans[key]
        taus = scan.A.columns[1:].astype(float)
        self.slider_t2_tau.setRange(0, len(taus) - 1)
        self.slider_t2_tau.setValue(0)
        self.spin_t2_fft_max.setValue(self.global_fft_max)
        self.spin_t2_max_e_freq.setValue(float(scan.freq_tau.max()))
        self.plot_tab2()

    def plot_tab2(self):
        key = self.combo_tab2_scan.currentData()
        if key is None or key not in self.temp_scans:
            return
        scan = self.temp_scans[key]
        taus = scan.A.columns[1:].astype(float)
        tau_idx = self.slider_t2_tau.value()
        if tau_idx >= len(taus): tau_idx = len(taus) - 1
        sel_tau = taus[tau_idx]
        self.lbl_t2_tau.setText(f"τ = {sel_tau:.3f} ps")
        
        val_to_plot = self.combo_t2_plotval.currentText()
        cmap = self.combo_t2_cmap.currentText()
        log_scale = self.chk_t2_log.isChecked()
        norm = self.combo_t2_norm.currentText()
        max_p_f = self.spin_t2_max_p_freq.value()
        max_e_f = self.spin_t2_max_e_freq.value()
        
        z_2d = get_2d_plot_data(scan, val_to_plot, log_scale, norm)
        z_tf = get_tf_plot_data(scan, val_to_plot, log_scale, norm)
        z_tt = scan.windowed.drop(columns='time').values.T
        
        if self.chk_t2_autoscale.isChecked():
            max_2d = float(np.nanmax(np.abs(z_2d))) if not np.isnan(np.nanmax(z_2d)) else 1.0
            min_2d = -max_2d if (val_to_plot in ['Real', 'Imaginary', 'Phase'] and not log_scale) else float(np.nanmin(z_2d))
            self.spin_t2_vmin.setValue(min_2d)
            self.spin_t2_vmax.setValue(max_2d)
        else:
            min_2d = self.spin_t2_vmin.value()
            max_2d = self.spin_t2_vmax.value()
            
        self.fig_t2.clear()
        gs = gridspec.GridSpec(3, 2, height_ratios=[2, 1.2, 1], figure=self.fig_t2)
        
        # 1. 2D FFT Map
        ax_2d = self.fig_t2.add_subplot(gs[0, :])
        im_2d = ax_2d.imshow(z_2d, cmap=cmap, vmin=min_2d, vmax=max_2d,
                             extent=[scan.freq_t.min(), scan.freq_t.max(), scan.freq_tau.min(), scan.freq_tau.max()],
                             origin='lower', aspect='auto')
        ax_2d.set_xlim(0, max_p_f)
        ax_2d.set_ylim(-max_e_f, max_e_f)
        ax_2d.set_title(f"2D Frequency-Frequency Map ({key} K)", fontsize=10)
        ax_2d.set_xlabel("ν_t (THz)")
        ax_2d.set_ylabel("ν_τ (THz)")
        
        line_kws = dict(color='white', linestyle='--', linewidth=1.2)
        ax_2d.axhline(0, **line_kws)
        ax_2d.plot([0, 10], [0, 10], **line_kws)
        ax_2d.plot([0, 10], [0, -10], **line_kws)
        self.fig_t2.colorbar(im_2d, ax=ax_2d, fraction=0.046, pad=0.04)
        
        # 2. Time-Time Map
        ax_tt = self.fig_t2.add_subplot(gs[1, 0])
        max_tt = float(np.nanmax(np.abs(z_tt))) if not np.isnan(np.nanmax(z_tt)) else 1.0
        im_tt = ax_tt.imshow(z_tt, cmap='bwr', vmin=-max_tt, vmax=max_tt,
                             extent=[scan.windowed['time'].min(), scan.windowed['time'].max(), taus.min(), taus.max()],
                             origin='lower', aspect='auto')
        ax_tt.set_title("Time-Time Map", fontsize=9)
        ax_tt.set_xlabel("t (ps)")
        ax_tt.set_ylabel("τ (ps)")
        self.fig_t2.colorbar(im_tt, ax=ax_tt, fraction=0.046, pad=0.04)
        
        # 3. Time-Frequency Map
        ax_tf = self.fig_t2.add_subplot(gs[1, 1])
        max_tf = float(np.nanmax(np.abs(z_tf))) if not np.isnan(np.nanmax(z_tf)) else 1.0
        min_tf = -max_tf if (val_to_plot in ['Real', 'Imaginary', 'Phase'] and not log_scale) else float(np.nanmin(z_tf))
        im_tf = ax_tf.imshow(z_tf, cmap=cmap, vmin=min_tf, vmax=max_tf,
                             extent=[scan.ft_1d_df['freq'].min(), scan.ft_1d_df['freq'].max(), taus.min(), taus.max()],
                             origin='lower', aspect='auto')
        ax_tf.set_xlim(0, max_p_f)
        ax_tf.set_title("Time-Frequency Map", fontsize=9)
        ax_tf.set_xlabel("ν_t (THz)")
        ax_tf.set_ylabel("τ (ps)")
        self.fig_t2.colorbar(im_tf, ax=ax_tf, fraction=0.046, pad=0.04)
        
        # 4. 1D slices Time and Freq
        ax_time_1d = self.fig_t2.add_subplot(gs[2, 0])
        ax_spec_1d = self.fig_t2.add_subplot(gs[2, 1])
        
        col_match = scan.A.columns[1 + tau_idx]
        
        ax_time_1d.plot(scan.B['time'], scan.B[col_match], 'b-', label='B')
        ax_time_1d.plot(scan.A['time'], scan.A[col_match], 'r-', label='A')
        ax_time_1d.set_title(f"Time Domain (τ = {sel_tau:.3f} ps)", fontsize=9)
        ax_time_1d.set_xlabel("Time (ps)")
        ax_time_1d.set_ylabel("Field (a.u.)")
        ax_time_1d.legend(fontsize=8)
        
        ax_spec_1d.plot(scan.fft_B['freq'], scan.fft_B[col_match], 'b-', label='B')
        ax_spec_1d.plot(scan.fft_A['freq'], scan.fft_A[col_match], 'r-', label='A')
        ax_spec_1d.set_xlim(0, max_p_f)
        
        max_1d_amp = self.spin_t2_fft_max.value()
        if log_scale:
            ax_spec_1d.set_yscale('log')
            ax_spec_1d.set_ylim(max_1d_amp * 1e-4, max_1d_amp)
        else:
            ax_spec_1d.set_ylim(0, max_1d_amp)
            
        ax_spec_1d.set_title("Spectra", fontsize=9)
        ax_spec_1d.set_xlabel("Frequency (THz)")
        ax_spec_1d.set_ylabel("FFT Amp")
        
        self.fig_t2.tight_layout()
        self.canvas_t2.draw()

    # ----------------------------------------------------
    # TAB 3: Cross section overlays & Interactive Trend
    # ----------------------------------------------------
    def setup_tab_3(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        ctrl_content = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_content)
        ctrl_layout.setSpacing(10)
        
        grp_overlay = QGroupBox("Spectra Overlay settings")
        form_ov = QFormLayout(grp_overlay)
        self.combo_t3_cmap = QComboBox()
        self.combo_t3_cmap.addItems(['magma', 'thermal', 'cividis', 'hot', 'solar', 'sunset', 'agsunset'])
        self.spin_t3_max_vt = QDoubleSpinBox()
        self.spin_t3_max_vt.setRange(0.1, 10.0)
        self.spin_t3_max_vt.setValue(4.0)
        self.spin_t3_max_vtau = QDoubleSpinBox()
        self.spin_t3_max_vtau.setRange(0.1, 10.0)
        self.spin_t3_max_vtau.setValue(2.0)
        self.combo_t3_norm = QComboBox()
        self.combo_t3_norm.addItems(['None', 'B-pulse FFT', 'B-pulse Power'])
        self.combo_t3_ch = QComboBox()
        self.combo_t3_ch.addItems(['A', 'B', 'AB', 'NL'])
        self.slider_t3_tau = QSlider(Qt.Horizontal)
        self.slider_t3_tau.valueChanged.connect(self.plot_tab3)
        self.lbl_t3_tau = QLabel("τ = 0.0 ps")
        self.chk_t3_log = QCheckBox("Log Scale Y-Axis")
        self.chk_t3_log.setChecked(True)
        
        form_ov.addRow("Colormap:", self.combo_t3_cmap)
        form_ov.addRow("Max ν_t (THz):", self.spin_t3_max_vt)
        form_ov.addRow("Max ν_τ (THz):", self.spin_t3_max_vtau)
        form_ov.addRow("Map Normalization:", self.combo_t3_norm)
        form_ov.addRow("Channel to Plot:", self.combo_t3_ch)
        form_ov.addRow(self.lbl_t3_tau, self.slider_t3_tau)
        form_ov.addRow("", self.chk_t3_log)
        ctrl_layout.addWidget(grp_overlay)
        
        grp_cs = QGroupBox("2D Cross Sections & Trend")
        form_cs = QFormLayout(grp_cs)
        self.combo_t3_cs_x = QComboBox()
        self.combo_t3_cs_x.addItems(["Probe Frequency (ν_t)", "Excitation Frequency (ν_τ)"])
        self.combo_t3_cs_y = QComboBox()
        self.combo_t3_cs_y.addItems(["Amplitude", "Real", "Imaginary", "Phase"])
        self.combo_t3_line_preset = QComboBox()
        self.combo_t3_line_preset.addItems(["y=0", "y=x", "y=-x", "y=2x", "x=0 (Vertical)", "Custom"])
        self.combo_t3_line_preset.currentIndexChanged.connect(self.on_line_preset_changed)
        
        self.spin_t3_m = QDoubleSpinBox()
        self.spin_t3_m.setRange(-10, 10)
        self.spin_t3_m.setValue(1.0)
        self.spin_t3_b = QDoubleSpinBox()
        self.spin_t3_b.setRange(-10, 10)
        self.spin_t3_b.setValue(0.0)
        self.chk_t3_is_vert = QCheckBox("Vertical line")
        self.spin_t3_x_val = QDoubleSpinBox()
        self.spin_t3_x_val.setRange(-10, 10)
        self.spin_t3_x_val.setValue(0.0)
        
        form_cs.addRow("X-Axis:", self.combo_t3_cs_x)
        form_cs.addRow("Y-Axis:", self.combo_t3_cs_y)
        form_cs.addRow("Line Preset:", self.combo_t3_line_preset)
        form_cs.addRow("Slope (m):", self.spin_t3_m)
        form_cs.addRow("Intercept (b):", self.spin_t3_b)
        form_cs.addRow("", self.chk_t3_is_vert)
        form_cs.addRow("x-intercept (c):", self.spin_t3_x_val)
        
        self.spin_t3_target_freq = QDoubleSpinBox()
        self.spin_t3_target_freq.setRange(-10, 10)
        self.spin_t3_target_freq.setValue(1.0)
        self.spin_t3_width = QDoubleSpinBox()
        self.spin_t3_width.setRange(0, 10)
        self.spin_t3_width.setValue(0.1)
        self.combo_t3_method = QComboBox()
        self.combo_t3_method.addItems(['Center Value', 'Maximum', 'Minimum', 'Integral'])
        
        form_cs.addRow("Target (THz):", self.spin_t3_target_freq)
        form_cs.addRow("Width (THz):", self.spin_t3_width)
        form_cs.addRow("Method:", self.combo_t3_method)
        ctrl_layout.addWidget(grp_cs)
        
        btn_plot_t3 = QPushButton("Update Plots")
        btn_plot_t3.clicked.connect(self.plot_tab3)
        ctrl_layout.addWidget(btn_plot_t3)
        
        ctrl_layout.addStretch()
        scroll.setWidget(ctrl_content)
        layout.addWidget(scroll)
        
        # Right Plot
        self.fig_t3 = Figure(figsize=(8, 10))
        self.canvas_t3 = FigureCanvas(self.fig_t3)
        layout.addWidget(self.create_interactive_plot(self.canvas_t3), 1)
        
        self.canvas_t3.mpl_connect('button_press_event', self.on_t3_click)
        
        self.tabs.addTab(tab, "3. Cross section overlays")

    def on_line_preset_changed(self):
        preset = self.combo_t3_line_preset.currentText()
        if preset == "y=0":
            self.spin_t3_m.setValue(0.0)
            self.spin_t3_b.setValue(0.0)
            self.chk_t3_is_vert.setChecked(False)
        elif preset == "y=x":
            self.spin_t3_m.setValue(1.0)
            self.spin_t3_b.setValue(0.0)
            self.chk_t3_is_vert.setChecked(False)
        elif preset == "y=-x":
            self.spin_t3_m.setValue(-1.0)
            self.spin_t3_b.setValue(0.0)
            self.chk_t3_is_vert.setChecked(False)
        elif preset == "y=2x":
            self.spin_t3_m.setValue(2.0)
            self.spin_t3_b.setValue(0.0)
            self.chk_t3_is_vert.setChecked(False)
        elif preset == "x=0 (Vertical)":
            self.chk_t3_is_vert.setChecked(True)
            self.spin_t3_x_val.setValue(0.0)

    def on_t3_click(self, event):
        if event.inaxes == self.ax_cs_overlay:
            x_val = event.xdata
            if x_val is not None:
                self.spin_t3_target_freq.setValue(x_val)
                self.plot_tab3()

    def update_tab3_selectors(self):
        if not self.sorted_temps:
            return
        ref_scan = self.temp_scans[self.sorted_temps[0]]
        ref_taus = ref_scan.A.columns[1:].astype(float)
        self.slider_t3_tau.setRange(0, len(ref_taus) - 1)
        self.slider_t3_tau.setValue(0)
        self.plot_tab3()

    def plot_tab3(self):
        if not self.sorted_temps:
            return
        
        self.fig_t3.clear()
        axes = self.fig_t3.subplots(3, 1)
        ax_spec_overlay = axes[0]
        self.ax_cs_overlay = axes[1]
        ax_trend = axes[2]
        
        overlay_cmap = self.combo_t3_cmap.currentText()
        max_vt = self.spin_t3_max_vt.value()
        max_vtau = self.spin_t3_max_vtau.value()
        norm_t3 = self.combo_t3_norm.currentText()
        ov_ch = self.combo_t3_ch.currentText()
        
        ref_scan = self.temp_scans[self.sorted_temps[0]]
        ref_taus = ref_scan.A.columns[1:].astype(float)
        tau_idx = self.slider_t3_tau.value()
        if tau_idx >= len(ref_taus): tau_idx = len(ref_taus) - 1
        ov_tau = ref_taus[tau_idx]
        self.lbl_t3_tau.setText(f"τ = {ov_tau:.3f} ps")
        
        cmap_func = plt.get_cmap(overlay_cmap)
        colors = cmap_func(np.linspace(0, 1, len(self.sorted_temps)))
        
        # 1. 1D Spectra Overlay Plot
        for i, T in enumerate(self.sorted_temps):
            sc = self.temp_scans[T]
            available_taus = sc.A.columns[1:].astype(float)
            idx_m = np.argmin(np.abs(available_taus - ov_tau))
            col_m = sc.A.columns[1 + idx_m]
            
            fft_df = getattr(sc, f"fft_{ov_ch}")
            ax_spec_overlay.plot(fft_df['freq'], fft_df[col_m], color=colors[i], label=f"{T} K")
            
        ax_spec_overlay.set_xlim(0, max_vt)
        if self.chk_t3_log.isChecked():
            ax_spec_overlay.set_yscale('log')
        ax_spec_overlay.set_title(f"1D Spectra Overlay ({ov_ch} Channel, τ = {ov_tau:.3f} ps)", fontsize=10)
        ax_spec_overlay.set_xlabel("Frequency (THz)")
        ax_spec_overlay.set_ylabel("FFT Amplitude")
        
        # 2. 2D Cross Sections Overlay
        cs_x_axis = self.combo_t3_cs_x.currentText()
        cs_y_axis = self.combo_t3_cs_y.currentText()
        
        line_def = {
            'm': self.spin_t3_m.value(),
            'b': self.spin_t3_b.value(),
            'is_vertical': self.chk_t3_is_vert.isChecked(),
            'x_val': self.spin_t3_x_val.value()
        }
        
        trend_x, trend_y = [], []
        f_target = self.spin_t3_target_freq.value()
        f_width = self.spin_t3_width.value()
        method = self.combo_t3_method.currentText()
        f_min, f_max = f_target - f_width / 2.0, f_target + f_width / 2.0
        
        all_y = []
        for i, T in enumerate(self.sorted_temps):
            sc = self.temp_scans[T]
            x_arr, y_arr, x_lbl = get_cross_section(sc, line_def, cs_x_axis, cs_y_axis, norm_method=norm_t3)
            
            if x_arr is not None:
                self.ax_cs_overlay.plot(x_arr, y_arr, color=colors[i])
                
                if cs_x_axis == "Probe Frequency (ν_t)":
                    vis_mask = (x_arr >= 0) & (x_arr <= max_vt)
                else:
                    vis_mask = (x_arr >= -max_vtau) & (x_arr <= max_vtau)
                y_vis = y_arr[vis_mask]
                if len(y_vis) > 0:
                    all_y.extend(y_vis[~np.isnan(y_vis)])
                    
                # Trend calculation
                mask = (x_arr >= f_min) & (x_arr <= f_max)
                if not np.any(mask) or method == 'Center Value':
                    idx = np.argmin(np.abs(x_arr - f_target))
                    extracted_val = y_arr[idx]
                else:
                    x_sub, y_sub = x_arr[mask], y_arr[mask]
                    if method == 'Maximum': extracted_val = np.max(y_sub)
                    elif method == 'Minimum': extracted_val = np.min(y_sub)
                    elif method == 'Integral': extracted_val = robust_integrate(x_sub, y_sub)
                    
                trend_x.append(T)
                trend_y.append(extracted_val)
                
        self.ax_cs_overlay.set_xlim(0 if cs_x_axis == "Probe Frequency (ν_t)" else -max_vtau, max_vt if cs_x_axis == "Probe Frequency (ν_t)" else max_vtau)
        if all_y:
            ymin, ymax = np.nanmin(all_y), np.nanmax(all_y)
            margin = (ymax - ymin) * 0.05 if ymax != ymin else 0.1
            self.ax_cs_overlay.set_ylim(ymin - margin, ymax + margin)
            
        self.ax_cs_overlay.axvspan(f_min, f_max, color='yellow', alpha=0.3)
        self.ax_cs_overlay.set_title(f"2D Cross Section Overlay ({cs_y_axis})", fontsize=10)
        self.ax_cs_overlay.set_xlabel(cs_x_axis)
        self.ax_cs_overlay.set_ylabel(f"Value (a.u.)")
        
        # 3. Trend Plot
        if trend_x:
            ax_trend.plot(trend_x, trend_y, 'o--', color='gray', markersize=8)
            for i, (tx, ty) in enumerate(zip(trend_x, trend_y)):
                ax_trend.plot(tx, ty, 'o', color=colors[i], markersize=10, markeredgecolor='black')
            ax_trend.set_title(f"Temperature Dependency ({method} at {f_target:.2f} THz)", fontsize=10)
            ax_trend.set_xlabel("Temperature (K)")
            ax_trend.set_ylabel("Extracted Value")
            
        self.fig_t3.tight_layout()
        self.canvas_t3.draw()

    # ----------------------------------------------------
    # TAB 4: Gaussian Filter Analysis
    # ----------------------------------------------------
    def setup_tab_4(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        ctrl_content = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_content)
        ctrl_layout.setSpacing(10)
        
        grp_global = QGroupBox("Filter Analysis Params")
        form = QFormLayout(grp_global)
        self.combo_tab4_scan = QComboBox()
        self.combo_tab4_scan.currentIndexChanged.connect(self.plot_tab4)
        
        self.spin_t4_max_vt = QDoubleSpinBox()
        self.spin_t4_max_vt.setRange(0.1, 10.0)
        self.spin_t4_max_vt.setValue(3.0)
        self.spin_t4_max_vtau = QDoubleSpinBox()
        self.spin_t4_max_vtau.setRange(0.1, 10.0)
        self.spin_t4_max_vtau.setValue(2.0)
        
        self.combo_t4_plotval = QComboBox()
        self.combo_t4_plotval.addItems(["Amplitude", "Real", "Imaginary", "Phase"])
        self.combo_t4_plotval.currentIndexChanged.connect(self.plot_tab4)
        
        self.combo_t4_norm = QComboBox()
        self.combo_t4_norm.addItems(["None", "B-pulse"])
        self.combo_t4_norm.currentIndexChanged.connect(self.plot_tab4)
        
        self.combo_t4_ov_type = QComboBox()
        self.combo_t4_ov_type.addItems(["Horizontal (Constant τ)", "Vertical (Constant ν_t)"])
        self.combo_t4_ov_type.currentIndexChanged.connect(self.plot_tab4)
        
        self.spin_t4_tf_vmax = QDoubleSpinBox()
        self.spin_t4_tf_vmax.setRange(0.001, 100.0)
        self.spin_t4_tf_vmax.setValue(1.0)
        
        form.addRow("Dataset:", self.combo_tab4_scan)
        form.addRow("Max ν_t (THz):", self.spin_t4_max_vt)
        form.addRow("Max ν_τ (THz):", self.spin_t4_max_vtau)
        form.addRow("Plot Value:", self.combo_t4_plotval)
        form.addRow("Normalization:", self.combo_t4_norm)
        form.addRow("Overlay Type:", self.combo_t4_ov_type)
        form.addRow("TF Map vmax:", self.spin_t4_tf_vmax)
        ctrl_layout.addWidget(grp_global)
        
        grp_slice = QGroupBox("Interactive Slice")
        form_slice = QFormLayout(grp_slice)
        self.slider_t4_tau = QSlider(Qt.Horizontal)
        self.slider_t4_tau.valueChanged.connect(self.plot_tab4)
        self.lbl_t4_tau = QLabel("τ = 0.0 ps")
        self.spin_t4_vt = QDoubleSpinBox()
        self.spin_t4_vt.setRange(0, 10)
        self.spin_t4_vt.setValue(1.0)
        self.spin_t4_vt.valueChanged.connect(self.plot_tab4)
        
        form_slice.addRow(self.lbl_t4_tau, self.slider_t4_tau)
        form_slice.addRow("ν_t slice (THz):", self.spin_t4_vt)
        ctrl_layout.addWidget(grp_slice)
        
        grp_trend = QGroupBox("Extract Filtered Trend")
        form_tr = QFormLayout(grp_trend)
        self.spin_t4_trend_freq = QDoubleSpinBox()
        self.spin_t4_trend_freq.setRange(-10, 10)
        self.spin_t4_trend_freq.setValue(1.0)
        self.spin_t4_trend_width = QDoubleSpinBox()
        self.spin_t4_trend_width.setRange(0, 10)
        self.spin_t4_trend_width.setValue(0.1)
        self.combo_t4_method = QComboBox()
        self.combo_t4_method.addItems(['Center Value', 'Maximum', 'Minimum', 'Integral'])
        
        form_tr.addRow("Target (THz/ps):", self.spin_t4_trend_freq)
        form_tr.addRow("Width:", self.spin_t4_trend_width)
        form_tr.addRow("Method:", self.combo_t4_method)
        ctrl_layout.addWidget(grp_trend)
        
        btn_plot_t4 = QPushButton("Update Plots")
        btn_plot_t4.clicked.connect(self.plot_tab4)
        ctrl_layout.addWidget(btn_plot_t4)
        
        ctrl_layout.addStretch()
        scroll.setWidget(ctrl_content)
        layout.addWidget(scroll)
        
        # Right Plot Grid
        self.fig_t4 = Figure(figsize=(10, 8))
        self.canvas_t4 = FigureCanvas(self.fig_t4)
        layout.addWidget(self.create_interactive_plot(self.canvas_t4), 1)
        
        self.tabs.addTab(tab, "4. Gaussian Filter Analysis")

    def update_tab4_selectors(self):
        key = self.combo_tab4_scan.currentData()
        if key is None or key not in self.temp_scans:
            return
        scan = self.temp_scans[key]
        if hasattr(scan, 'filtered_tf_df') and scan.filtered_tf_df is not None:
            taus = scan.filtered_tf_df.columns[1:].astype(float)
            self.slider_t4_tau.setRange(0, len(taus) - 1)
            self.slider_t4_tau.setValue(0)
        self.plot_tab4()

    def plot_tab4(self):
        key = self.combo_tab4_scan.currentData()
        if key is None or key not in self.temp_scans:
            return
        scan = self.temp_scans[key]
        cfg = self.config_loaded
        if 'gauss_center_t' not in cfg:
            return
            
        self.fig_t4.clear()
        gs = gridspec.GridSpec(2, 6, figure=self.fig_t4)
        ax_f2d = self.fig_t4.add_subplot(gs[0, 0:2])
        ax_ftt = self.fig_t4.add_subplot(gs[0, 2:4])
        ax_ftf = self.fig_t4.add_subplot(gs[0, 4:6])
        ax_ov = self.fig_t4.add_subplot(gs[1, 0:3])
        ax_trend = self.fig_t4.add_subplot(gs[1, 3:6])
        
        max_vt = self.spin_t4_max_vt.value()
        max_vtau = self.spin_t4_max_vtau.value()
        val_type = self.combo_t4_plotval.currentText()
        norm_t4 = self.combo_t4_norm.currentText()
        ov_type = self.combo_t4_ov_type.currentText()
        vmax_tf = self.spin_t4_tf_vmax.value()
        
        # 1. Filtered 2D FFT Map
        Freq_t, Freq_tau = np.meshgrid(scan.freq_t, scan.freq_tau)
        ct, ctau = cfg['gauss_center_t'], cfg['gauss_center_tau']
        ft, ftau = cfg['gauss_fwhm_t'], cfg['gauss_fwhm_tau']
        sigma_t = ft / 2.35482 if ft > 0 else 1e-10
        sigma_tau = ftau / 2.35482 if ftau > 0 else 1e-10
        G = np.exp(-0.5 * ((Freq_t - ct)**2 / sigma_t**2 + (Freq_tau - ctau)**2 / sigma_tau**2))
        G += np.exp(-0.5 * ((Freq_t + ct)**2 / sigma_t**2 + (Freq_tau + ctau)**2 / sigma_tau**2))
        filt_2d = np.abs(scan.ft_data * G)
        im_f2d = ax_f2d.imshow(filt_2d, cmap='jet', vmin=0, vmax=float(np.nanmax(filt_2d)),
                               extent=[scan.freq_t.min(), scan.freq_t.max(), scan.freq_tau.min(), scan.freq_tau.max()],
                               origin='lower', aspect='auto')
        ax_f2d.set_xlim(0, max_vt)
        ax_f2d.set_ylim(-max_vtau, max_vtau)
        ax_f2d.set_title("Filtered 2D FFT", fontsize=9)
        self.fig_t4.colorbar(im_f2d, ax=ax_f2d, fraction=0.046, pad=0.04)
        
        # 2. Filtered Time-Time Map
        if hasattr(scan, 'filtered_df') and scan.filtered_df is not None:
            z_tt = scan.filtered_df.drop(columns='time').values.T
            max_tt = float(np.nanmax(np.abs(z_tt))) if not np.isnan(np.nanmax(z_tt)) else 1.0
            im_tt = ax_ftt.imshow(z_tt, cmap='bwr', vmin=-max_tt, vmax=max_tt,
                                  extent=[scan.filtered_df['time'].min(), scan.filtered_df['time'].max(), scan.A.columns[1:].astype(float).min(), scan.A.columns[1:].astype(float).max()],
                                  origin='lower', aspect='auto')
            ax_ftt.set_title("Filtered Time-Time Map", fontsize=9)
            self.fig_t4.colorbar(im_tt, ax=ax_ftt, fraction=0.046, pad=0.04)
            
        # 3. Filtered Time-Freq Map
        if hasattr(scan, 'filtered_tf_df') and scan.filtered_tf_df is not None:
            z_raw_map = scan.filtered_tf_df.drop(columns='freq').values.T
            freqs_map = scan.filtered_tf_df['freq'].values
            taus_map = scan.filtered_tf_df.columns[1:].astype(float)
            
            if norm_t4 == "B-pulse" and hasattr(scan, 'fft_B_avg_t7'):
                B_avg = scan.fft_B_avg_t7
                z_map_complex = 2 * (z_raw_map * np.conj(B_avg)[np.newaxis, :]) / (np.abs(B_avg)**2)[np.newaxis, :]
            else:
                z_map_complex = z_raw_map

            if val_type == "Amplitude": z_final_map = np.abs(z_map_complex)
            elif val_type == "Real": z_final_map = np.real(z_map_complex)
            elif val_type == "Imaginary": z_final_map = np.imag(z_map_complex)
            else: z_final_map = np.angle(z_map_complex)
            
            vmin_val, vmax_val = (-vmax_tf, vmax_tf) if val_type in ['Real', 'Imaginary'] else (0, vmax_tf)
            im_tf = ax_ftf.imshow(z_final_map, cmap='jet' if val_type not in ['Real', 'Imaginary'] else 'bwr', vmin=vmin_val, vmax=vmax_val,
                                  extent=[freqs_map.min(), freqs_map.max(), taus_map.min(), taus_map.max()],
                                  origin='lower', aspect='auto')
            ax_ftf.set_xlim(0, max_vt)
            ax_ftf.set_title("Filtered TF Map", fontsize=9)
            self.fig_t4.colorbar(im_tf, ax=ax_ftf, fraction=0.046, pad=0.04)
            
            tau_idx = self.slider_t4_tau.value()
            if tau_idx >= len(taus_map): tau_idx = len(taus_map) - 1
            sel_tau = taus_map[tau_idx]
            self.lbl_t4_tau.setText(f"τ = {sel_tau:.3f} ps")
            sel_vt = self.spin_t4_vt.value()
            
            if "Horizontal" in ov_type:
                ax_ftf.axhline(sel_tau, color='white', linestyle='--', linewidth=1.2)
            else:
                ax_ftf.axvline(sel_vt, color='white', linestyle='--', linewidth=1.2)
                
            # 4. Filtered Batch Overlays & Trend
            overlay_cmap = self.combo_t3_cmap.currentText()
            cmap_func = plt.get_cmap(overlay_cmap)
            colors = cmap_func(np.linspace(0, 1, len(self.sorted_temps)))
            
            t4_trend_x, t4_trend_y = [], []
            f_target = self.spin_t4_trend_freq.value()
            f_width = self.spin_t4_trend_width.value()
            method = self.combo_t4_method.currentText()
            f_min, f_max = f_target - f_width / 2.0, f_target + f_width / 2.0
            
            if "Horizontal" in ov_type:
                for i, T in enumerate(self.sorted_temps):
                    sc = self.temp_scans[T]
                    if not hasattr(sc, 'filtered_tf_df') or sc.filtered_tf_df is None: continue
                    df_tf = sc.filtered_tf_df
                    freqs = df_tf['freq'].values
                    taus = df_tf.columns[1:].astype(float)
                    idx_m = np.argmin(np.abs(taus - sel_tau))
                    z_raw = df_tf.drop(columns='freq').values.T[idx_m, :]
                    if norm_t4 == "B-pulse" and hasattr(sc, 'fft_B_avg_t7'):
                        B_avg = sc.fft_B_avg_t7
                        z_raw = 2 * (z_raw * np.conj(B_avg)) / np.abs(B_avg)**2
                        
                    y_vals = np.abs(z_raw) if val_type == "Amplitude" else np.real(z_raw) if val_type == "Real" else np.imag(z_raw) if val_type == "Imaginary" else np.angle(z_raw)
                    ax_ov.plot(freqs, y_vals, color=colors[i])
                    
                    f_mask = (freqs >= f_min) & (freqs <= f_max)
                    if np.any(f_mask):
                        if method == 'Maximum': val = np.max(y_vals[f_mask])
                        elif method == 'Minimum': val = np.min(y_vals[f_mask])
                        elif method == 'Integral': val = robust_integrate(freqs[f_mask], y_vals[f_mask])
                        else: val = y_vals[np.argmin(np.abs(freqs - f_target))]
                        t4_trend_x.append(T); t4_trend_y.append(val)
                ax_ov.set_xlim(0, max_vt)
                ax_ov.set_title("Filtered Spectra Overlay", fontsize=9)
            else:
                for i, T in enumerate(self.sorted_temps):
                    sc = self.temp_scans[T]
                    if not hasattr(sc, 'filtered_tf_df') or sc.filtered_tf_df is None: continue
                    df_tf = sc.filtered_tf_df
                    freqs = df_tf['freq'].values
                    taus = df_tf.columns[1:].astype(float)
                    idx_m = np.argmin(np.abs(freqs - sel_vt))
                    z_raw = df_tf.drop(columns='freq').values.T[:, idx_m]
                    if norm_t4 == "B-pulse" and hasattr(sc, 'fft_B_avg_t7'):
                        B_val = sc.fft_B_avg_t7[idx_m]
                        z_raw = 2 * (z_raw * np.conj(B_val)) / np.abs(B_val)**2
                        
                    y_vals = np.abs(z_raw) if val_type == "Amplitude" else np.real(z_raw) if val_type == "Real" else np.imag(z_raw) if val_type == "Imaginary" else np.angle(z_raw)
                    ax_ov.plot(taus, y_vals, color=colors[i])
                    
                    t_mask = (taus >= f_min) & (taus <= f_max)
                    if np.any(t_mask):
                        if method == 'Maximum': val = np.max(y_vals[t_mask])
                        elif method == 'Minimum': val = np.min(y_vals[t_mask])
                        elif method == 'Integral': val = robust_integrate(taus[t_mask], y_vals[t_mask])
                        else: val = y_vals[np.argmin(np.abs(taus - f_target))]
                        t4_trend_x.append(T); t4_trend_y.append(val)
                ax_ov.set_title("Filtered Kinetics Overlay", fontsize=9)
                
            ax_ov.axvspan(f_min, f_max, color='yellow', alpha=0.3)
            
            if t4_trend_x:
                ax_trend.plot(t4_trend_x, t4_trend_y, 'o--', color='gray', markersize=8)
                for i, (tx, ty) in enumerate(zip(t4_trend_x, t4_trend_y)):
                    ax_trend.plot(tx, ty, 'o', color=colors[i], markersize=10, markeredgecolor='black')
                ax_trend.set_title(f"Filtered Trend ({method})", fontsize=9)
                ax_trend.set_xlabel("Temperature (K)")
                
        self.fig_t4.tight_layout()
        self.canvas_t4.draw()

    # ----------------------------------------------------
    # TAB 5: Linear Spectroscopy Analysis
    # ----------------------------------------------------
    def setup_tab_5(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        ctrl_content = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_content)
        ctrl_layout.setSpacing(10)
        
        # Load Reference Section
        grp_ref = QGroupBox("Reference Data Selection")
        vbox_ref = QVBoxLayout(grp_ref)
        self.btn_add_ref = QPushButton("📁 Add Reference(s)")
        self.btn_add_ref.clicked.connect(self.add_linear_references)
        vbox_ref.addWidget(self.btn_add_ref)
        
        # Mapping table: Temperature -> Reference
        self.table_lin_mapping = QTableWidget(0, 2)
        self.table_lin_mapping.setHorizontalHeaderLabels(["Temp (K)", "Assigned Ref"])
        self.table_lin_mapping.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        vbox_ref.addWidget(self.table_lin_mapping)
        
        # Assign all reference
        self.combo_assign_all = QComboBox()
        self.btn_assign_all = QPushButton("Apply to All")
        self.btn_assign_all.clicked.connect(self.assign_ref_to_all)
        vbox_ref.addWidget(QLabel("Assign one reference to ALL:"))
        vbox_ref.addWidget(self.combo_assign_all)
        vbox_ref.addWidget(self.btn_assign_all)
        ctrl_layout.addWidget(grp_ref)
        
        # Analysis Parameters
        grp_analysis = QGroupBox("Analysis Parameters")
        form_an = QFormLayout(grp_analysis)
        self.spin_fit_min = QDoubleSpinBox()
        self.spin_fit_min.setRange(0, 10)
        self.spin_fit_min.setValue(0.4)
        self.spin_fit_max = QDoubleSpinBox()
        self.spin_fit_max.setRange(0, 10)
        self.spin_fit_max.setValue(1.0)
        self.spin_max_f = QDoubleSpinBox()
        self.spin_max_f.setRange(0.1, 10.0)
        self.spin_max_f.setValue(4.0)
        
        self.combo_lin_cmap = QComboBox()
        self.combo_lin_cmap.addItems(['magma', 'thermal', 'cividis', 'hot', 'solar', 'sunset', 'agsunset'])
        self.chk_lin_log = QCheckBox("Log Scale Absorption")
        
        form_an.addRow("Phase Fit Min (THz):", self.spin_fit_min)
        form_an.addRow("Phase Fit Max (THz):", self.spin_fit_max)
        form_an.addRow("Max Freq to Plot (THz):", self.spin_max_f)
        form_an.addRow("Colormap:", self.combo_lin_cmap)
        form_an.addRow("", self.chk_lin_log)
        ctrl_layout.addWidget(grp_analysis)
        
        self.btn_calculate_lin = QPushButton("🚀 Calculate Absorption")
        self.btn_calculate_lin.clicked.connect(self.calculate_linear_spectroscopy)
        ctrl_layout.addWidget(self.btn_calculate_lin)
        
        self.btn_save_abs_A = QPushButton("💾 Save THz A Absorption")
        self.btn_save_abs_A.clicked.connect(self.save_abs_A)
        self.btn_save_abs_B = QPushButton("💾 Save THz B Absorption")
        self.btn_save_abs_B.clicked.connect(self.save_abs_B)
        ctrl_layout.addWidget(self.btn_save_abs_A)
        ctrl_layout.addWidget(self.btn_save_abs_B)
        
        ctrl_layout.addStretch()
        scroll.setWidget(ctrl_content)
        layout.addWidget(scroll)
        
        # Right Plot
        self.fig_t5 = Figure(figsize=(8, 6))
        self.canvas_t5 = FigureCanvas(self.fig_t5)
        layout.addWidget(self.create_interactive_plot(self.canvas_t5), 1)
        
        self.tabs.addTab(tab, "5. Linear Spectroscopy")

    def add_linear_references(self):
        file_paths, _ = QFileDialog.getOpenFileNames(self, "Select Reference 2D Data Files", "", "CSV Files (*.csv);;All Files (*.*)")
        if not file_paths:
            return
        
        ref_bases = set()
        for p in file_paths:
            base = p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')
            ref_bases.add(base)
            
        for rb in sorted(list(ref_bases)):
            name = os.path.basename(rb)
            try:
                ref_dir = os.path.dirname(rb)
                calib_ref = os.path.join(ref_dir, "calibration.csv")
                use_calib = self.config_loaded.get('apply_calibration', True) and os.path.exists(calib_ref)
                self.linear_refs[name] = THzExp(rb, calibration_file=calib_ref if use_calib else None, shift_times=True, verbose=False)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error loading reference {name}: {e}")
                
        # Update ComboBoxes
        ref_names = sorted(list(self.linear_refs.keys()))
        self.combo_assign_all.clear()
        self.combo_assign_all.addItems(["None"] + ref_names)
        self.update_tab5_mapping_table()

    def update_tab5_mapping_table(self):
        self.table_lin_mapping.setRowCount(len(self.sorted_temps))
        ref_names = sorted(list(self.linear_refs.keys()))
        
        for idx, T in enumerate(self.sorted_temps):
            item_temp = QTableWidgetItem(f"{T} K")
            item_temp.setFlags(item_temp.flags() ^ Qt.ItemIsEditable)
            self.table_lin_mapping.setItem(idx, 0, item_temp)
            
            combo = QComboBox()
            combo.addItems(ref_names)
            # Restore selection if exists
            current_ref = self.dataset_ref_map.get(T)
            if current_ref in ref_names:
                combo.setCurrentText(current_ref)
            self.table_lin_mapping.setCellWidget(idx, 1, combo)

    def assign_ref_to_all(self):
        selected = self.combo_assign_all.currentText()
        if selected == "None":
            return
        for T in self.sorted_temps:
            self.dataset_ref_map[T] = selected
        self.update_tab5_mapping_table()
        QMessageBox.information(self, "Success", f"Assigned {selected} to all temperatures.")

    def calculate_linear_spectroscopy(self):
        if not self.linear_refs:
            QMessageBox.warning(self, "No References", "Please load at least one reference scan first.")
            return
            
        # Update mapping dictionary from the table widget cell combo boxes
        for idx, T in enumerate(self.sorted_temps):
            combo = self.table_lin_mapping.cellWidget(idx, 1)
            if combo:
                self.dataset_ref_map[T] = combo.currentText()
                
        fit_min = self.spin_fit_min.value()
        fit_max = self.spin_fit_max.value()
        max_f = self.spin_max_f.value()
        overlay_cmap = self.combo_lin_cmap.currentText()
        
        cfg = self.config_loaded
        w_type = ('tukey', 0.5) if cfg.get('fft_window_type') == 'tukey (alpha=0.5)' else cfg.get('fft_window_type', 'hann')
        t_min, t_max = cfg.get('fft_min_time', -6.0), cfg.get('fft_max_time', 6.0)
        pad_p2 = cfg.get('fft_pad_p2', 1)
        
        self.absorption_results = {}
        progress = QProgressDialog("Computing Linear Spectroscopy Absorption...", "Cancel", 0, len(self.sorted_temps), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.show()
        
        for idx, T in enumerate(self.sorted_temps):
            if progress.wasCanceled():
                break
            progress.setLabelText(f"Computing for {T} K...")
            progress.setValue(idx)
            QApplication.processEvents()
            
            scan = self.temp_scans[T]
            ref_name = self.dataset_ref_map.get(T)
            if not ref_name: continue
            ref_scan = self.linear_refs[ref_name]
            
            # Use tau = 0 ps for linear spectroscopy
            taus = scan.A.columns[1:].astype(float)
            idx_0 = np.argmin(np.abs(taus - 0.0))
            col = scan.A.columns[1 + idx_0]
            
            ref_taus = ref_scan.A.columns[1:].astype(float)
            ref_idx_0 = np.argmin(np.abs(ref_taus - 0.0))
            ref_col = ref_scan.A.columns[1 + ref_idx_0]
            
            data_A = np.array([scan.A['time'], scan.A[col]])
            data_B = np.array([scan.B['time'], scan.B[col]])
            ref_data_A = np.array([ref_scan.A['time'], ref_scan.A[ref_col]])
            ref_data_B = np.array([ref_scan.B['time'], ref_scan.B[ref_col]])
            
            fft_A = do_fft(data_A, window=w_type, min_time=t_min, max_time=t_max, pad_power2=pad_p2)
            fft_B = do_fft(data_B, window=w_type, min_time=t_min, max_time=t_max, pad_power2=pad_p2)
            ref_fft_A = do_fft(ref_data_A, window=w_type, min_time=t_min, max_time=t_max, pad_power2=pad_p2)
            ref_fft_B = do_fft(ref_data_B, window=w_type, min_time=t_min, max_time=t_max, pad_power2=pad_p2)
            
            try:
                T_A = get_T_tds(ref_data_A, ref_fft_A, data_A, fft_A, freqs_for_fit=[fit_min, fit_max])
                T_B = get_T_tds(ref_data_B, ref_fft_B, data_B, fft_B, freqs_for_fit=[fit_min, fit_max])
                
                eps = 1e-10
                alpha_A = -np.log(np.clip(T_A[1], eps, None))
                alpha_B = -np.log(np.clip(T_B[1], eps, None))
                
                ref_alpha_A_raw = np.log(np.clip(ref_fft_A[1], eps, None))
                ref_alpha_B_raw = np.log(np.clip(ref_fft_B[1], eps, None))
                ref_alpha_A = np.interp(T_A[0], ref_fft_A[0], ref_alpha_A_raw)
                ref_alpha_B = np.interp(T_B[0], ref_fft_B[0], ref_alpha_B_raw)
                
                self.absorption_results[T] = {
                    'freq': T_A[0],
                    'alpha_A': alpha_A, 'alpha_B': alpha_B,
                    'ref_alpha_A': ref_alpha_A, 'ref_alpha_B': ref_alpha_B,
                    'ref_name': ref_name
                }
            except Exception as e:
                print(f"Failed to calculate for {T} K: {e}")
                
        progress.setValue(len(self.sorted_temps))
        self.plot_tab5_absorption()
        QMessageBox.information(self, "Success", "Linear spectroscopy absorption overlays computed!")

    def plot_tab5_absorption(self):
        if not self.absorption_results:
            return
            
        self.fig_t5.clear()
        axes = self.fig_t5.subplots(1, 2, sharex=True, sharey=True)
        ax_A = axes[0]
        ax_B = axes[1]
        
        max_f = self.spin_max_f.value()
        overlay_cmap = self.combo_lin_cmap.currentText()
        
        cmap_func = plt.get_cmap(overlay_cmap)
        colors = cmap_func(np.linspace(0, 1, len(self.sorted_temps)))
        
        unique_refs_plotted = set()
        for i, T in enumerate(self.sorted_temps):
            res = self.absorption_results.get(T)
            if res is None: continue
            
            # Sample Absorption (solid lines)
            ax_A.plot(res['freq'], res['alpha_A'], color=colors[i], linestyle='-', label=f"{T} K")
            ax_B.plot(res['freq'], res['alpha_B'], color=colors[i], linestyle='-')
            
            # Reference log-amplitude (dashed lines)
            ref_name = res['ref_name']
            show_leg = ref_name not in unique_refs_plotted
            ax_A.plot(res['freq'], res['ref_alpha_A'], color=colors[i], linestyle='--', alpha=0.4, label=f"Ref: {ref_name}" if show_leg else "")
            ax_B.plot(res['freq'], res['ref_alpha_B'], color=colors[i], linestyle='--', alpha=0.4)
            unique_refs_plotted.add(ref_name)
            
        ax_A.set_xlim(0, max_f)
        ax_A.set_ylim(bottom=0)
        if self.chk_lin_log.isChecked():
            ax_A.set_yscale('log')
            
        ax_A.set_title("THz A Absorption", fontsize=10)
        ax_A.set_xlabel("Frequency (THz)")
        ax_A.set_ylabel("Absorption (a.u.)")
        ax_A.legend(fontsize=8)
        
        ax_B.set_title("THz B Absorption", fontsize=10)
        ax_B.set_xlabel("Frequency (THz)")
        
        self.fig_t5.tight_layout()
        self.canvas_t5.draw()

    def save_abs_A(self):
        pass

    def save_abs_B(self):
        pass


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    light_palette = QPalette()
    light_palette.setColor(QPalette.Window, QColor('#f8fafc'))
    light_palette.setColor(QPalette.WindowText, QColor('#0f172a'))
    light_palette.setColor(QPalette.Base, QColor('#ffffff'))
    light_palette.setColor(QPalette.AlternateBase, QColor('#f1f5f9'))
    light_palette.setColor(QPalette.ToolTipBase, QColor('#ffffff'))
    light_palette.setColor(QPalette.ToolTipText, QColor('#0f172a'))
    light_palette.setColor(QPalette.Text, QColor('#0f172a'))
    light_palette.setColor(QPalette.Button, QColor('#f1f5f9'))
    light_palette.setColor(QPalette.ButtonText, QColor('#0f172a'))
    light_palette.setColor(QPalette.BrightText, QColor('#2563eb'))
    light_palette.setColor(QPalette.Link, QColor('#2563eb'))
    light_palette.setColor(QPalette.Highlight, QColor('#e2e8f0'))
    light_palette.setColor(QPalette.HighlightedText, QColor('#0f172a'))
    app.setPalette(light_palette)
    
    icon_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "QtGUIs", "app_icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
        
    window = TempScanGUI()
    window.show()
    sys.exit(app.exec())
