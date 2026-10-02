import sys
import os
os.environ["QT_API"] = "pyside6"
import json
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.signal import find_peaks
from scipy.interpolate import RegularGridInterpolator

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout,
    QGroupBox, QFormLayout, QLabel, QLineEdit, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QMessageBox, QComboBox, QCheckBox, QTabWidget,
    QListWidget, QListWidgetItem, QScrollArea, QFrame, QSplitter, QSlider
)
from PySide6.QtGui import QPalette, QColor, QIcon
from PySide6.QtCore import Qt, QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# --- DYNAMIC PATH RESOLUTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mcgillthz.twodim_analysis import THzExp, subtract_leak_NL, fit_leak_NL, subtract_still_leak_NL, window_2d, apply_2d_gaussian_filter
from mcgillthz.fft_utils import do_fft_all_taus, do_fft
from mcgillthz.tds_analysis import get_T_tds
from fpdf import FPDF

class Analysis2DGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("2D THz Spectroscopy Analysis")
        self.resize(1400, 900)
        self.scan = None
        self.base_name = ""
        self.ref_base_name = ""
        self.ref_scan = None
        self.cs_lines = [] # Cross section lines: list of dicts
        self.t7_cs_taus = [] # Horizontal slices constant tau: list of dicts
        self.t7_cs_vts = [] # Vertical slices constant vt: list of dicts

        # Initialize Default Parameter values matching Streamlit config keys
        self.params = {
            'apply_calibration': True,
            't1_min_t': -9.0, 't1_max_t': 10.0, 't1_vmax': 0.1,
            't1_vmax_linear': 1.0,
            'tab2_nl_multiplier': 100.0,
            'fft_window_type': 'hann', 'fft_min_time': -6.0, 'fft_max_time': 6.0, 'fft_pad_p2': 12,
            'apply_leak_A': True,
            'leak_tau_min': 0.0, 'leak_tau_max': 5.0, 'leak_t_min': -7.0, 'leak_t_max': -1.0, 'leak_method': 'Fit',
            'apply_leak_B': False,
            'leak_tau_min_B': 0.0, 'leak_tau_max_B': 5.0, 'leak_t_min_B': -7.0, 'leak_t_max_B': -1.0, 'leak_method_B': 'Average',
            't5_x_max': 3.0, 't5_y_max': 2.0,
            't5_vmin': 0.0, 't5_vmax': 1.0, 't5_autoscale': True,
            'win_w_type': 'tukey', 'win_tukey_alpha': 0.5, 'win_min_time': -9.0, 'win_max_time': 10.0,
            'win_flat_tau_start': -0.5, 'win_flat_tau_end': 1.5, 'win_min_tau': -1.5, 'win_max_tau': 2.5,
            'win_sub_baseline': False, 'win_t_base_min': -2.0, 'win_t_base_max': -1.0,
            'fft2d_Nt': 1024, 'fft2d_Ntau': 128,
            'gauss_center_t': 0.0, 'gauss_center_tau': 0.0, 'gauss_fwhm_t': 3.0, 'gauss_fwhm_tau': 3.0,
            't7_fft_win': 'hann', 't7_fft_min_t': -6.0, 't7_fft_max_t': 6.0, 't7_fft_pad': 1
        }

        # Apply Slate-Light stylesheet globally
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
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 5px;
                color: #0f172a;
            }
            QLineEdit:focus {
                border: 1px solid #2563eb;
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
            QPushButton:pressed {
                background-color: #cbd5e1;
            }
            QPushButton#btn_primary {
                background-color: #2563eb;
                border: 1px solid #3b82f6;
                color: #ffffff;
            }
            QPushButton#btn_primary:hover {
                background-color: #1d4ed8;
            }
            QPushButton#btn_secondary {
                background-color: #16a34a;
                border: 1px solid #22c55e;
                color: #ffffff;
            }
            QPushButton#btn_secondary:hover {
                background-color: #15803d;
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

        # Main Layout Structure: Just the QTabWidget (Full Width)
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        h_layout = QHBoxLayout(main_widget)
        h_layout.setContentsMargins(10, 10, 10, 10)
        h_layout.setSpacing(10)

        self.tabs = QTabWidget()
        h_layout.addWidget(self.tabs)

        self.setup_tab_1() # Import & 2x2 Grid
        self.setup_tab_2() # Subtract Leak NL (Previously Tab 3)
        self.setup_tab_3() # Individual FFTs (TDS) (Previously Tab 2)
        self.setup_tab_4() # Windowing
        self.setup_tab_5() # 2D FFT
        self.setup_tab_6() # Cross Sections
        self.setup_tab_7() # 2D Gaussian Filter
        self.setup_tab_8() # FFT Explorer
        self.setup_tab_9() # Output Summary

        self.sync_params_to_ui()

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
    # TAB INITIALIZERS
    # ----------------------------------------------------
    def setup_tab_1(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        # Scrollable left controls panel
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(310)
        
        ctrl_content = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_content)
        ctrl_layout.setContentsMargins(5, 5, 5, 5)
        ctrl_layout.setSpacing(10)
        
        # 1. Import Data Group
        file_group = QGroupBox("Import Data")
        file_form = QFormLayout(file_group)
        self.edit_base_path = QLineEdit()
        self.edit_base_path.setPlaceholderText("Select base files (e.g. 212K)...")
        self.edit_base_path.setReadOnly(True)
        btn_browse_base = QPushButton("📁 Browse")
        btn_browse_base.clicked.connect(self.browse_base_file)
        
        self.chk_apply_calib = QCheckBox("Apply Calibration File")
        self.chk_apply_calib.setChecked(True)
        
        file_form.addRow("Base Experiment:", self.edit_base_path)
        file_form.addRow("", btn_browse_base)
        file_form.addRow("", self.chk_apply_calib)
        ctrl_layout.addWidget(file_group)
        
        # 2. Configurations Group
        cfg_group = QGroupBox("Configurations")
        cfg_layout = QVBoxLayout(cfg_group)
        btn_load_cfg = QPushButton("📂 Load Config")
        btn_load_cfg.clicked.connect(self.load_config_manual)
        btn_save_cfg = QPushButton("💾 Save Config")
        btn_save_cfg.clicked.connect(self.save_config_manual)
        cfg_layout.addWidget(btn_load_cfg)
        cfg_layout.addWidget(btn_save_cfg)
        ctrl_layout.addWidget(cfg_group)
        
        # 3. Grid & Plot Parameters Group
        grp = QGroupBox("Grid & Plot Parameters")
        grp_layout = QFormLayout(grp)
        self.spin_t1_min = QDoubleSpinBox()
        self.spin_t1_min.setRange(-50.0, 50.0)
        self.spin_t1_max = QDoubleSpinBox()
        self.spin_t1_max.setRange(-50.0, 50.0)
        
        self.spin_t1_vmax_linear = QDoubleSpinBox()
        self.spin_t1_vmax_linear.setRange(0.001, 100.0)
        self.spin_t1_vmax_linear.setDecimals(4)
        self.spin_t1_vmax_linear.setSingleStep(0.1)
        
        self.spin_t1_vmax = QDoubleSpinBox()
        self.spin_t1_vmax.setRange(0.001, 10.0)
        self.spin_t1_vmax.setDecimals(4)
        self.spin_t1_vmax.setSingleStep(0.01)
        
        grp_layout.addRow("Min t (ps):", self.spin_t1_min)
        grp_layout.addRow("Max t (ps):", self.spin_t1_max)
        grp_layout.addRow("vmax (AB/A/B):", self.spin_t1_vmax_linear)
        grp_layout.addRow("vmax (NL Plot):", self.spin_t1_vmax)
        ctrl_layout.addWidget(grp)
        
        # Action buttons
        self.btn_t1_load = QPushButton("⚡ Load Data")
        self.btn_t1_load.setObjectName("btn_primary")
        self.btn_t1_load.clicked.connect(self.load_data)
        self.btn_t1_plot = QPushButton("📊 Plot Grid")
        self.btn_t1_plot.clicked.connect(self.plot_tab1_grid)
        ctrl_layout.addWidget(self.btn_t1_load)
        ctrl_layout.addWidget(self.btn_t1_plot)
        
        # 4. Dataset Metadata Group
        meta_group = QGroupBox("Dataset Metadata")
        meta_layout = QVBoxLayout(meta_group)
        self.txt_metadata = QLabel("No dataset loaded.")
        self.txt_metadata.setWordWrap(True)
        self.txt_metadata.setStyleSheet("font-family: 'Courier New', Courier, monospace; font-size: 11px; color: #334155;")
        meta_layout.addWidget(self.txt_metadata)
        ctrl_layout.addWidget(meta_group)
        
        ctrl_layout.addStretch()
        scroll_area.setWidget(ctrl_content)
        layout.addWidget(scroll_area)
        
        # Right canvas
        self.fig_t1 = Figure(tight_layout=True)
        self.canvas_t1 = FigureCanvas(self.fig_t1)
        self.fig_t1.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t1), stretch=1)
        
        self.tabs.addTab(tab, "1. Import & 2x2 Grid")

    def setup_tab_2(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        # Sub-tabs for Channel A and Channel B
        self.t2_subtabs = QTabWidget()
        
        # Tab A: Moving Channel A
        tab_A = QWidget()
        layout_A = QVBoxLayout(tab_A)
        layout_A.setContentsMargins(5, 5, 5, 5)
        
        self.chk_t2_apply_A = QCheckBox("Perform Subtraction of A")
        layout_A.addWidget(self.chk_t2_apply_A)
        
        grp_A = QGroupBox("A Bounds")
        grp_A_layout = QFormLayout(grp_A)
        self.combo_l_method = QComboBox()
        self.combo_l_method.addItems(["Fit", "Average"])
        self.spin_l_taumin = QDoubleSpinBox()
        self.spin_l_taumin.setRange(-50.0, 50.0)
        self.spin_l_taumax = QDoubleSpinBox()
        self.spin_l_taumax.setRange(-50.0, 50.0)
        self.spin_l_tmin = QDoubleSpinBox()
        self.spin_l_tmin.setRange(-50.0, 50.0)
        self.spin_l_tmax = QDoubleSpinBox()
        self.spin_l_tmax.setRange(-50.0, 50.0)
        
        grp_A_layout.addRow("Method:", self.combo_l_method)
        grp_A_layout.addRow("tau_min (ps):", self.spin_l_taumin)
        grp_A_layout.addRow("tau_max (ps):", self.spin_l_taumax)
        grp_A_layout.addRow("t_min (ps):", self.spin_l_tmin)
        grp_A_layout.addRow("t_max (ps):", self.spin_l_tmax)
        layout_A.addWidget(grp_A)
        
        self.t2_subtabs.addTab(tab_A, "Channel A (Moving)")
        
        # Tab B: Still Channel B
        tab_B = QWidget()
        layout_B = QVBoxLayout(tab_B)
        layout_B.setContentsMargins(5, 5, 5, 5)
        
        self.chk_t2_apply_B = QCheckBox("Perform Subtraction of B")
        layout_B.addWidget(self.chk_t2_apply_B)
        
        grp_B = QGroupBox("B Bounds")
        grp_B_layout = QFormLayout(grp_B)
        self.combo_l_method_B = QComboBox()
        self.combo_l_method_B.addItems(["Average", "Fit"])
        self.spin_l_taumin_B = QDoubleSpinBox()
        self.spin_l_taumin_B.setRange(-50.0, 50.0)
        self.spin_l_taumax_B = QDoubleSpinBox()
        self.spin_l_taumax_B.setRange(-50.0, 50.0)
        self.spin_l_tmin_B = QDoubleSpinBox()
        self.spin_l_tmin_B.setRange(-50.0, 50.0)
        self.spin_l_tmax_B = QDoubleSpinBox()
        self.spin_l_tmax_B.setRange(-50.0, 50.0)
        
        grp_B_layout.addRow("Method:", self.combo_l_method_B)
        grp_B_layout.addRow("tau_min (ps):", self.spin_l_taumin_B)
        grp_B_layout.addRow("tau_max (ps):", self.spin_l_taumax_B)
        grp_B_layout.addRow("t_min (ps):", self.spin_l_tmin_B)
        grp_B_layout.addRow("t_max (ps):", self.spin_l_tmax_B)
        layout_B.addWidget(grp_B)
        
        self.t2_subtabs.addTab(tab_B, "Channel B (Still)")
        
        ctrl_layout.addWidget(self.t2_subtabs)

        grp_order = QGroupBox("Subtraction Order")
        grp_order_layout = QVBoxLayout(grp_order)
        self.combo_l_order = QComboBox()
        self.combo_l_order.addItems(["Channel A first", "Channel B first", "Simultaneous"])
        grp_order_layout.addWidget(self.combo_l_order)
        ctrl_layout.addWidget(grp_order)
        
        # Global controls at the bottom
        grp_glob = QGroupBox("Plot Parameters")
        grp_glob_layout = QFormLayout(grp_glob)
        self.spin_t3_vmax = QDoubleSpinBox()
        self.spin_t3_vmax.setRange(0.0001, 10.0)
        self.spin_t3_vmax.setDecimals(4)
        grp_glob_layout.addRow("vmax:", self.spin_t3_vmax)
        ctrl_layout.addWidget(grp_glob)
        
        self.btn_t2_subtract = QPushButton("✂ Subtract Leak")
        self.btn_t2_subtract.setObjectName("btn_primary")
        self.btn_t2_subtract.clicked.connect(self.subtract_leak)
        ctrl_layout.addWidget(self.btn_t2_subtract)
        
        self.lbl_t2_fit = QLabel("Fit results not calculated.")
        self.lbl_t2_fit.setWordWrap(True)
        self.lbl_t2_fit.setStyleSheet("font-weight: bold; color: #2563eb;")
        ctrl_layout.addWidget(self.lbl_t2_fit)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        self.fig_t2 = Figure(tight_layout=True)
        self.canvas_t2 = FigureCanvas(self.fig_t2)
        self.fig_t2.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t2), stretch=1)
        
        self.tabs.addTab(tab, "2. Subtract Leak NL")

    def setup_tab_3(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        grp_ref = QGroupBox("TDS Reference")
        ref_layout = QFormLayout(grp_ref)
        self.edit_ref_path = QLineEdit()
        self.edit_ref_path.setReadOnly(True)
        self.edit_ref_path.setPlaceholderText("Optional reference scan...")
        btn_browse_ref = QPushButton("📁 Browse Ref")
        btn_browse_ref.clicked.connect(self.browse_ref_file)
        self.chk_plot_ref = QCheckBox("Plot Reference Scan")
        self.chk_plot_ref.setChecked(True)
        self.chk_reflection = QCheckBox("Reflection Geometry")
        
        ref_layout.addRow("Ref Path:", self.edit_ref_path)
        ref_layout.addRow("", btn_browse_ref)
        ref_layout.addRow("", self.chk_plot_ref)
        ref_layout.addRow("", self.chk_reflection)
        ctrl_layout.addWidget(grp_ref)
        
        grp_fft = QGroupBox("FFT Settings")
        fft_layout = QFormLayout(grp_fft)
        self.combo_t3_win = QComboBox()
        self.combo_t3_win.addItems(["hann", "hamming", "tukey (alpha=0.5)", "boxcar"])
        self.spin_t3_min_t = QDoubleSpinBox()
        self.spin_t3_min_t.setRange(-50.0, 50.0)
        self.spin_t3_max_t = QDoubleSpinBox()
        self.spin_t3_max_t.setRange(-50.0, 50.0)
        self.spin_t3_pad = QSpinBox()
        self.spin_t3_pad.setRange(0, 20)
        self.spin_t3_pad.setValue(12)
        
        self.spin_t3_uw_min = QDoubleSpinBox()
        self.spin_t3_uw_min.setRange(0.0, 10.0)
        self.spin_t3_uw_min.setValue(0.4)
        self.spin_t3_uw_max = QDoubleSpinBox()
        self.spin_t3_uw_max.setRange(0.0, 10.0)
        self.spin_t3_uw_max.setValue(1.0)
        
        fft_layout.addRow("Window:", self.combo_t3_win)
        fft_layout.addRow("Min t (ps):", self.spin_t3_min_t)
        fft_layout.addRow("Max t (ps):", self.spin_t3_max_t)
        fft_layout.addRow("Padding (2^N):", self.spin_t3_pad)
        fft_layout.addRow("Phase Fit Min:", self.spin_t3_uw_min)
        fft_layout.addRow("Phase Fit Max:", self.spin_t3_uw_max)
        ctrl_layout.addWidget(grp_fft)
        
        grp_plot = QGroupBox("Plot Settings")
        plot_layout = QFormLayout(grp_plot)
        self.chk_t3_log = QCheckBox("Log Scale Spectra")
        self.chk_t3_log.setChecked(True)
        self.spin_t3_max_f = QDoubleSpinBox()
        self.spin_t3_max_f.setRange(0.1, 20.0)
        self.spin_t3_max_f.setValue(3.0)
        self.spin_t3_nl_mult = QDoubleSpinBox()
        self.spin_t3_nl_mult.setRange(0.1, 10000.0)
        self.spin_t3_nl_mult.setValue(100.0)
        
        plot_layout.addRow("", self.chk_t3_log)
        plot_layout.addRow("Max Freq (THz):", self.spin_t3_max_f)
        plot_layout.addRow("NL Multiplier:", self.spin_t3_nl_mult)
        ctrl_layout.addWidget(grp_plot)
        
        self.btn_t3_compute = QPushButton("⚡ Compute FFTs")
        self.btn_t3_compute.setObjectName("btn_primary")
        self.btn_t3_compute.clicked.connect(self.compute_individual_ffts)
        ctrl_layout.addWidget(self.btn_t3_compute)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        # Right layout containing the slider and sub-tabs
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        
        slider_panel = QWidget()
        slider_layout = QHBoxLayout(slider_panel)
        slider_layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_t3_slider_tau = QLabel("Selected τ: N/A")
        self.lbl_t3_slider_tau.setStyleSheet("font-weight: bold; color: #0f172a;")
        self.slider_t3_tau = QSlider(Qt.Horizontal)
        self.slider_t3_tau.setRange(0, 0)
        self.slider_t3_tau.valueChanged.connect(self.on_t3_slider_changed)
        
        slider_layout.addWidget(self.lbl_t3_slider_tau)
        slider_layout.addWidget(self.slider_t3_tau, stretch=1)
        right_layout.addWidget(slider_panel)
        
        self.subtabs_t3 = QTabWidget()
        
        # Sub-tab 1: TDS Channels (2x2 Grid)
        self.subtab1_widget = QWidget()
        sub1_layout = QVBoxLayout(self.subtab1_widget)
        sub1_layout.setContentsMargins(0, 0, 0, 0)
        self.fig_t3_tds = Figure(tight_layout=True)
        self.canvas_t3_tds = FigureCanvas(self.fig_t3_tds)
        self.fig_t3_tds.patch.set_facecolor('#ffffff')
        sub1_layout.addWidget(self.create_interactive_plot(self.canvas_t3_tds))
        self.subtabs_t3.addTab(self.subtab1_widget, "TDS Channels (2x2 Grid)")
        
        # Sub-tab 2: Transmission/Reflection
        self.subtab2_widget = QWidget()
        sub2_layout = QVBoxLayout(self.subtab2_widget)
        sub2_layout.setContentsMargins(0, 0, 0, 0)
        self.fig_t3_trans = Figure(tight_layout=True)
        self.canvas_t3_trans = FigureCanvas(self.fig_t3_trans)
        self.fig_t3_trans.patch.set_facecolor('#ffffff')
        sub2_layout.addWidget(self.create_interactive_plot(self.canvas_t3_trans))
        self.subtabs_t3.addTab(self.subtab2_widget, "Transmission / Reflection")
        
        # Sub-tab 3: Optical Constants
        self.subtab3_widget = QWidget()
        sub3_layout = QVBoxLayout(self.subtab3_widget)
        sub3_layout.setContentsMargins(0, 0, 0, 0)
        self.fig_t3_opt = Figure(tight_layout=True)
        self.canvas_t3_opt = FigureCanvas(self.fig_t3_opt)
        self.fig_t3_opt.patch.set_facecolor('#ffffff')
        sub3_layout.addWidget(self.create_interactive_plot(self.canvas_t3_opt))
        self.subtabs_t3.addTab(self.subtab3_widget, "Optical Constants")
        
        right_layout.addWidget(self.subtabs_t3)
        layout.addWidget(right_panel, stretch=1)
        
        self.tabs.addTab(tab, "3. Individual FFTs (TDS)")

    def setup_tab_4(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        grp_time = QGroupBox("Probe Time (t) Window")
        time_layout = QFormLayout(grp_time)
        self.combo_t4_type = QComboBox()
        self.combo_t4_type.addItems(["tukey", "hann", "hamming"])
        self.spin_t4_alpha = QDoubleSpinBox()
        self.spin_t4_alpha.setRange(0.0, 1.0)
        self.spin_t4_alpha.setValue(0.5)
        self.spin_t4_tmin = QDoubleSpinBox()
        self.spin_t4_tmin.setRange(-50.0, 50.0)
        self.spin_t4_tmax = QDoubleSpinBox()
        self.spin_t4_tmax.setRange(-50.0, 50.0)
        
        time_layout.addRow("Window Type:", self.combo_t4_type)
        time_layout.addRow("Tukey Alpha:", self.spin_t4_alpha)
        time_layout.addRow("min_t (ps):", self.spin_t4_tmin)
        time_layout.addRow("max_t (ps):", self.spin_t4_tmax)
        ctrl_layout.addWidget(grp_time)
        
        grp_tau = QGroupBox("Excitation Delay (tau) Window")
        tau_layout = QFormLayout(grp_tau)
        self.spin_t4_taumin = QDoubleSpinBox()
        self.spin_t4_taumin.setRange(-50.0, 50.0)
        self.spin_t4_flatstart = QDoubleSpinBox()
        self.spin_t4_flatstart.setRange(-50.0, 50.0)
        self.spin_t4_flatend = QDoubleSpinBox()
        self.spin_t4_flatend.setRange(-50.0, 50.0)
        self.spin_t4_taumax = QDoubleSpinBox()
        self.spin_t4_taumax.setRange(-50.0, 50.0)
        
        tau_layout.addRow("Minimum tau:", self.spin_t4_taumin)
        tau_layout.addRow("Flat tau start:", self.spin_t4_flatstart)
        tau_layout.addRow("Flat tau end:", self.spin_t4_flatend)
        tau_layout.addRow("Maximum tau:", self.spin_t4_taumax)
        ctrl_layout.addWidget(grp_tau)
        
        grp_base = QGroupBox("Baseline Subtraction")
        base_layout = QFormLayout(grp_base)
        self.chk_t4_subbase = QCheckBox("Subtract Baseline")
        self.spin_t4_basemin = QDoubleSpinBox()
        self.spin_t4_basemin.setRange(-50.0, 50.0)
        self.spin_t4_basemax = QDoubleSpinBox()
        self.spin_t4_basemax.setRange(-50.0, 50.0)
        
        base_layout.addRow("", self.chk_t4_subbase)
        base_layout.addRow("t_base_min:", self.spin_t4_basemin)
        base_layout.addRow("t_base_max:", self.spin_t4_basemax)
        ctrl_layout.addWidget(grp_base)
        
        self.spin_t4_vmax = QDoubleSpinBox()
        self.spin_t4_vmax.setRange(0.0001, 10.0)
        self.spin_t4_vmax.setDecimals(4)
        ctrl_layout.addWidget(QLabel("Plot vmax:"))
        ctrl_layout.addWidget(self.spin_t4_vmax)
        
        self.btn_t4_apply = QPushButton("🛡 Apply Window")
        self.btn_t4_apply.setObjectName("btn_primary")
        self.btn_t4_apply.clicked.connect(self.apply_window)
        ctrl_layout.addWidget(self.btn_t4_apply)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        self.fig_t4 = Figure(tight_layout=True)
        self.canvas_t4 = FigureCanvas(self.fig_t4)
        self.fig_t4.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t4), stretch=1)
        
        self.tabs.addTab(tab, "4. Windowing")

    def setup_tab_5(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        grp_comp = QGroupBox("Computation")
        comp_layout = QFormLayout(grp_comp)
        self.spin_t5_nt = QSpinBox()
        self.spin_t5_nt.setRange(64, 8192)
        self.spin_t5_nt.setSingleStep(256)
        self.spin_t5_nt.setValue(1024)
        self.spin_t5_ntau = QSpinBox()
        self.spin_t5_ntau.setRange(16, 2048)
        self.spin_t5_ntau.setSingleStep(64)
        self.spin_t5_ntau.setValue(128)
        
        comp_layout.addRow("Nt (padding):", self.spin_t5_nt)
        comp_layout.addRow("Ntau (padding):", self.spin_t5_ntau)
        ctrl_layout.addWidget(grp_comp)
        
        grp_plot = QGroupBox("Plot Mode")
        plot_layout = QFormLayout(grp_plot)
        self.combo_t5_val = QComboBox()
        self.combo_t5_val.addItems(["Amplitude", "Real", "Imaginary", "Phase"])
        self.spin_t5_xmax = QDoubleSpinBox()
        self.spin_t5_xmax.setRange(0.1, 20.0)
        self.spin_t5_xmax.setValue(3.0)
        self.spin_t5_ymax = QDoubleSpinBox()
        self.spin_t5_ymax.setRange(0.1, 20.0)
        self.spin_t5_ymax.setValue(2.0)
        self.combo_t5_cmap = QComboBox()
        self.combo_t5_cmap.addItems(['jet', 'magma', 'viridis', 'cividis', 'inferno', 'blackbody', 'bwr', 'icefire'])
        self.chk_t5_log = QCheckBox("Log Scale")
        self.combo_t5_norm = QComboBox()
        self.combo_t5_norm.addItems(['None', 'B-pulse FFT', 'B-pulse Power', 'A-pulse FFT', 'A-pulse Power'])
        
        self.chk_t5_autoscale = QCheckBox("Autoscale Color Limits")
        self.chk_t5_autoscale.setChecked(True)
        self.spin_t5_vmin = QDoubleSpinBox()
        self.spin_t5_vmin.setRange(-1000.0, 1000.0)
        self.spin_t5_vmin.setValue(0.0)
        self.spin_t5_vmin.setDecimals(4)
        self.spin_t5_vmin.setEnabled(False)
        self.spin_t5_vmax = QDoubleSpinBox()
        self.spin_t5_vmax.setRange(-1000.0, 1000.0)
        self.spin_t5_vmax.setValue(1.0)
        self.spin_t5_vmax.setDecimals(4)
        self.spin_t5_vmax.setEnabled(False)
        
        self.chk_t5_autoscale.toggled.connect(lambda checked: [
            self.spin_t5_vmin.setEnabled(not checked),
            self.spin_t5_vmax.setEnabled(not checked)
        ])
        
        plot_layout.addRow("Value:", self.combo_t5_val)
        plot_layout.addRow("Max ν_t (THz):", self.spin_t5_xmax)
        plot_layout.addRow("Max ν_τ (THz):", self.spin_t5_ymax)
        plot_layout.addRow("Colormap:", self.combo_t5_cmap)
        plot_layout.addRow("", self.chk_t5_log)
        plot_layout.addRow("Normalization:", self.combo_t5_norm)
        plot_layout.addRow("", self.chk_t5_autoscale)
        plot_layout.addRow("vmin:", self.spin_t5_vmin)
        plot_layout.addRow("vmax:", self.spin_t5_vmax)
        ctrl_layout.addWidget(grp_plot)
        
        self.btn_t5_compute = QPushButton("⚡ Compute 2D FFT")
        self.btn_t5_compute.setObjectName("btn_primary")
        self.btn_t5_compute.clicked.connect(self.compute_2d_fft_tab)
        ctrl_layout.addWidget(self.btn_t5_compute)
        
        self.btn_t5_save_cfg = QPushButton("💾 Save Config")
        self.btn_t5_save_cfg.clicked.connect(self.save_config_manual)
        ctrl_layout.addWidget(self.btn_t5_save_cfg)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        self.fig_t5 = Figure(tight_layout=True)
        self.canvas_t5 = FigureCanvas(self.fig_t5)
        self.fig_t5.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t5), stretch=1)
        
        self.tabs.addTab(tab, "5. 2D FFT")

    def setup_tab_6(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        grp_color = QGroupBox("Line Settings")
        color_layout = QFormLayout(grp_color)
        self.combo_t6_color = QComboBox()
        self.combo_t6_color.addItems(["Cyan", "Red", "Blue", "Green", "Magenta", "Yellow", "Orange", "Black"])
        color_layout.addRow("Line Color:", self.combo_t6_color)
        ctrl_layout.addWidget(grp_color)
        
        grp_std = QGroupBox("Add Standard Lines")
        std_layout = QGridLayout(grp_std)
        btn_y0 = QPushButton("y=0")
        btn_y0.clicked.connect(lambda: self.add_predefined_line("y=0"))
        btn_yx = QPushButton("y=x")
        btn_yx.clicked.connect(lambda: self.add_predefined_line("y=x"))
        btn_ynx = QPushButton("y=-x")
        btn_ynx.clicked.connect(lambda: self.add_predefined_line("y=-x"))
        btn_y2x = QPushButton("y=2x")
        btn_y2x.clicked.connect(lambda: self.add_predefined_line("y=2x"))
        btn_x0 = QPushButton("x=0")
        btn_x0.clicked.connect(lambda: self.add_predefined_line("x=0"))
        
        std_layout.addWidget(btn_y0, 0, 0)
        std_layout.addWidget(btn_yx, 0, 1)
        std_layout.addWidget(btn_ynx, 1, 0)
        std_layout.addWidget(btn_y2x, 1, 1)
        std_layout.addWidget(btn_x0, 2, 0)
        ctrl_layout.addWidget(grp_std)
        
        grp_cust = QGroupBox("Add Custom Line")
        cust_layout = QFormLayout(grp_cust)
        self.chk_t6_vert = QCheckBox("Vertical Line (x = c)")
        self.spin_t6_m = QDoubleSpinBox()
        self.spin_t6_m.setRange(-10.0, 10.0)
        self.spin_t6_m.setValue(1.0)
        self.spin_t6_b = QDoubleSpinBox()
        self.spin_t6_b.setRange(-20.0, 20.0)
        self.spin_t6_c = QDoubleSpinBox()
        self.spin_t6_c.setRange(-20.0, 20.0)
        
        cust_layout.addRow("", self.chk_t6_vert)
        cust_layout.addRow("Slope (m):", self.spin_t6_m)
        cust_layout.addRow("Intercept (b):", self.spin_t6_b)
        cust_layout.addRow("x-position (c):", self.spin_t6_c)
        ctrl_layout.addWidget(grp_cust)
        
        btn_add_line = QPushButton("➕ Add Line")
        btn_add_line.clicked.connect(self.add_custom_line)
        ctrl_layout.addWidget(btn_add_line)
        
        grp_lines = QGroupBox("Active Slices")
        lines_layout = QVBoxLayout(grp_lines)
        self.lst_t6_lines = QListWidget()
        self.lst_t6_lines.setFixedHeight(120)
        btn_remove_line = QPushButton("❌ Remove Selected")
        btn_remove_line.clicked.connect(self.remove_slice_line)
        lines_layout.addWidget(self.lst_t6_lines)
        lines_layout.addWidget(btn_remove_line)
        ctrl_layout.addWidget(grp_lines)
        
        grp_1d = QGroupBox("1D Plot Settings")
        one_layout = QFormLayout(grp_1d)
        self.combo_t6_x = QComboBox()
        self.combo_t6_x.addItems(["Probe Frequency (ν_t)", "Excitation Frequency (ν_τ)"])
        self.combo_t6_y = QComboBox()
        self.combo_t6_y.addItems(["Amplitude", "Real", "Imaginary", "Phase"])
        self.combo_t6_norm = QComboBox()
        self.combo_t6_norm.addItems(['None', 'B-pulse FFT', 'B-pulse Power', 'A-pulse FFT', 'A-pulse Power'])
        
        one_layout.addRow("X-Axis:", self.combo_t6_x)
        one_layout.addRow("Y-Axis:", self.combo_t6_y)
        one_layout.addRow("Normalization:", self.combo_t6_norm)
        ctrl_layout.addWidget(grp_1d)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        self.fig_t6 = Figure(tight_layout=True)
        self.canvas_t6 = FigureCanvas(self.fig_t6)
        self.fig_t6.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t6), stretch=1)
        
        self.tabs.addTab(tab, "6. Cross Sections")

    def setup_tab_7(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        grp_gauss = QGroupBox("2D Gaussian Window")
        gauss_layout = QFormLayout(grp_gauss)
        self.spin_t7_centt = QDoubleSpinBox()
        self.spin_t7_centt.setRange(-20.0, 20.0)
        self.spin_t7_centtau = QDoubleSpinBox()
        self.spin_t7_centtau.setRange(-20.0, 20.0)
        self.spin_t7_fwhmt = QDoubleSpinBox()
        self.spin_t7_fwhmt.setRange(0.01, 20.0)
        self.spin_t7_fwhmt.setValue(3.0)
        self.spin_t7_fwhmtau = QDoubleSpinBox()
        self.spin_t7_fwhmtau.setRange(0.01, 20.0)
        self.spin_t7_fwhmtau.setValue(3.0)
        
        gauss_layout.addRow("Center ν_t (THz):", self.spin_t7_centt)
        gauss_layout.addRow("Center ν_τ (THz):", self.spin_t7_centtau)
        gauss_layout.addRow("FWHM ν_t (THz):", self.spin_t7_fwhmt)
        gauss_layout.addRow("FWHM ν_τ (THz):", self.spin_t7_fwhmtau)
        ctrl_layout.addWidget(grp_gauss)
        
        grp_win = QGroupBox("1D FFT Settings")
        win_layout = QFormLayout(grp_win)
        self.combo_t7_win = QComboBox()
        self.combo_t7_win.addItems(["hann", "hamming", "tukey (alpha=0.5)", "boxcar"])
        self.spin_t7_mint = QDoubleSpinBox()
        self.spin_t7_mint.setRange(-50.0, 50.0)
        self.spin_t7_maxt = QDoubleSpinBox()
        self.spin_t7_maxt.setRange(-50.0, 50.0)
        self.spin_t7_pad = QSpinBox()
        self.spin_t7_pad.setRange(0, 5)
        self.combo_t7_vtoplot = QComboBox()
        self.combo_t7_vtoplot.addItems(["Amplitude", "Real", "Imaginary", "Phase"])
        self.combo_t7_norm = QComboBox()
        self.combo_t7_norm.addItems(['None', 'B-pulse', 'A-pulse'])
        
        win_layout.addRow("Window:", self.combo_t7_win)
        win_layout.addRow("Min t (ps):", self.spin_t7_mint)
        win_layout.addRow("Max t (ps):", self.spin_t7_maxt)
        win_layout.addRow("Padding (2^N):", self.spin_t7_pad)
        win_layout.addRow("Value to Plot:", self.combo_t7_vtoplot)
        win_layout.addRow("Norm Channel:", self.combo_t7_norm)
        ctrl_layout.addWidget(grp_win)
        
        self.btn_t7_filter = QPushButton("⚡ Apply Filter")
        self.btn_t7_filter.setObjectName("btn_primary")
        self.btn_t7_filter.clicked.connect(self.apply_2d_gaussian_filter_tab)
        ctrl_layout.addWidget(self.btn_t7_filter)
        
        grp_slices = QGroupBox("1D Kin/Spec Slices")
        slice_layout = QFormLayout(grp_slices)
        self.combo_t7_slice_type = QComboBox()
        self.combo_t7_slice_type.addItems(["Constant tau", "Constant ν_t"])
        self.spin_t7_slice_val = QDoubleSpinBox()
        self.spin_t7_slice_val.setRange(-20.0, 20.0)
        self.combo_t7_slice_color = QComboBox()
        self.combo_t7_slice_color.addItems(["Cyan", "Red", "Blue", "Green", "Magenta", "Yellow", "Orange", "Black"])
        btn_add_slice = QPushButton("➕ Add Slice")
        btn_add_slice.clicked.connect(self.add_t7_slice)
        
        self.lst_t7_slices = QListWidget()
        self.lst_t7_slices.setFixedHeight(100)
        btn_rm_slice = QPushButton("❌ Remove Slice")
        btn_rm_slice.clicked.connect(self.remove_t7_slice)
        
        slice_layout.addRow("Type:", self.combo_t7_slice_type)
        slice_layout.addRow("Value:", self.spin_t7_slice_val)
        slice_layout.addRow("Color:", self.combo_t7_slice_color)
        slice_layout.addRow("", btn_add_slice)
        slice_layout.addRow("", self.lst_t7_slices)
        slice_layout.addRow("", btn_rm_slice)
        ctrl_layout.addWidget(grp_slices)
        
        self.btn_t7_save_cfg = QPushButton("💾 Save Config")
        self.btn_t7_save_cfg.clicked.connect(self.save_config_manual)
        ctrl_layout.addWidget(self.btn_t7_save_cfg)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        self.fig_t7 = Figure(tight_layout=True)
        self.canvas_t7 = FigureCanvas(self.fig_t7)
        self.fig_t7.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t7), stretch=1)
        
        self.tabs.addTab(tab, "7. 2D Gaussian Filter")

    def setup_tab_8(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(280)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        
        grp_explorer = QGroupBox("Explorer Options")
        exp_layout = QFormLayout(grp_explorer)
        self.combo_t8_val = QComboBox()
        self.combo_t8_val.addItems(["Amplitude", "Real", "Imaginary", "Phase"])
        self.chk_t8_log = QCheckBox("Log Scale")
        self.spin_t8_xmax = QDoubleSpinBox()
        self.spin_t8_xmax.setRange(0.1, 20.0)
        self.spin_t8_xmax.setValue(3.0)
        self.combo_t8_cmap = QComboBox()
        self.combo_t8_cmap.addItems(['jet', 'magma', 'viridis', 'cividis', 'inferno', 'blackbody', 'bwr', 'icefire'])
        
        exp_layout.addRow("Value:", self.combo_t8_val)
        exp_layout.addRow("", self.chk_t8_log)
        exp_layout.addRow("Max ν_t (THz):", self.spin_t8_xmax)
        exp_layout.addRow("Colormap:", self.combo_t8_cmap)
        ctrl_layout.addWidget(grp_explorer)
        
        grp_mix = QGroupBox("Overlay Chi Interactions")
        mix_layout = QFormLayout(grp_mix)
        self.spin_t8_nua = QDoubleSpinBox()
        self.spin_t8_nua.setRange(0.01, 10.0)
        self.spin_t8_nua.setDecimals(3)
        self.spin_t8_nua.setValue(1.0)
        self.spin_t8_nub = QDoubleSpinBox()
        self.spin_t8_nub.setRange(0.01, 10.0)
        self.spin_t8_nub.setDecimals(3)
        self.spin_t8_nub.setValue(0.5)
        
        self.chk_chi2 = QCheckBox("χ⁽²⁾ (Mix)")
        self.chk_chi3 = QCheckBox("χ⁽³⁾ (Pump-Probe)")
        self.chk_chi3.setChecked(True)
        self.chk_chi4 = QCheckBox("χ⁽⁴⁾")
        self.chk_chi5 = QCheckBox("χ⁽⁵⁾")
        self.chk_chi7 = QCheckBox("χ⁽⁷⁾")
        
        mix_layout.addRow("nu_A (THz):", self.spin_t8_nua)
        mix_layout.addRow("nu_B (THz):", self.spin_t8_nub)
        mix_layout.addRow("", self.chk_chi2)
        mix_layout.addRow("", self.chk_chi3)
        mix_layout.addRow("", self.chk_chi4)
        mix_layout.addRow("", self.chk_chi5)
        mix_layout.addRow("", self.chk_chi7)
        ctrl_layout.addWidget(grp_mix)
        
        btn_t8_plot = QPushButton("📊 Refresh Explorer View")
        btn_t8_plot.clicked.connect(self.plot_fft_explorer)
        ctrl_layout.addWidget(btn_t8_plot)
        
        ctrl_layout.addStretch()
        layout.addWidget(ctrl_panel)
        
        self.fig_t8 = Figure(tight_layout=True)
        self.canvas_t8 = FigureCanvas(self.fig_t8)
        self.fig_t8.patch.set_facecolor('#ffffff')
        layout.addWidget(self.create_interactive_plot(self.canvas_t8), stretch=1)
        
        self.tabs.addTab(tab, "8. FFT Explorer")

    def setup_tab_9(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        grp_pdf = QGroupBox("Generate PDF Summary Report")
        pdf_layout = QFormLayout(grp_pdf)
        
        self.chk_pdf_t1 = QCheckBox("Tab 1: 2x2 Grid (Time-Time)")
        self.chk_pdf_t1.setChecked(True)
        self.chk_pdf_t3 = QCheckBox("Tab 3: Time-domain and Spectra (TDS)")
        self.chk_pdf_t3.setChecked(True)
        self.chk_pdf_t4 = QCheckBox("Tab 4: Windowed NL (Time-Time)")
        self.chk_pdf_t4.setChecked(True)
        self.chk_pdf_t5_map = QCheckBox("Tab 5: 2D FFT Heatmap")
        self.chk_pdf_t5_map.setChecked(True)
        self.chk_pdf_t5_proj = QCheckBox("Tab 5: 2D FFT Projections")
        self.chk_pdf_t6 = QCheckBox("Tab 6: 2D Cross Sections")
        self.chk_pdf_t7 = QCheckBox("Tab 7: Filtered Maps")
        self.chk_pdf_t8 = QCheckBox("Tab 8: FFT Explorer")
        
        self.edit_pdf_filename = QLineEdit()
        self.edit_pdf_filename.setText("Summary_Report.pdf")
        
        pdf_layout.addRow("", self.chk_pdf_t1)
        pdf_layout.addRow("", self.chk_pdf_t3)
        pdf_layout.addRow("", self.chk_pdf_t4)
        pdf_layout.addRow("", self.chk_pdf_t5_map)
        pdf_layout.addRow("", self.chk_pdf_t5_proj)
        pdf_layout.addRow("", self.chk_pdf_t6)
        pdf_layout.addRow("", self.chk_pdf_t7)
        pdf_layout.addRow("", self.chk_pdf_t8)
        pdf_layout.addRow("Report Filename:", self.edit_pdf_filename)
        
        layout.addWidget(grp_pdf)
        
        self.btn_generate_pdf = QPushButton("🚀 Generate PDF Summary")
        self.btn_generate_pdf.setObjectName("btn_secondary")
        self.btn_generate_pdf.clicked.connect(self.generate_pdf_report)
        layout.addWidget(self.btn_generate_pdf)
        
        layout.addStretch()
        self.tabs.addTab(tab, "9. Output Summary")

    # ----------------------------------------------------
    # PARAMETER SYNCHRONIZATION
    # ----------------------------------------------------
    def sync_params_to_ui(self):
        # Tab 1
        self.chk_apply_calib.setChecked(self.params['apply_calibration'])
        self.spin_t1_min.setValue(self.params['t1_min_t'])
        self.spin_t1_max.setValue(self.params['t1_max_t'])
        self.spin_t1_vmax.setValue(self.params['t1_vmax'])
        self.spin_t1_vmax_linear.setValue(self.params.get('t1_vmax_linear', 1.0))
        
        # Tab 2 (Subtract Leak NL)
        self.chk_t2_apply_A.setChecked(self.params.get('apply_leak_A', True))
        self.spin_l_taumin.setValue(self.params['leak_tau_min'])
        self.spin_l_taumax.setValue(self.params['leak_tau_max'])
        self.spin_l_tmin.setValue(self.params['leak_t_min'])
        self.spin_l_tmax.setValue(self.params['leak_t_max'])
        idx = self.combo_l_method.findText(self.params['leak_method'])
        if idx >= 0: self.combo_l_method.setCurrentIndex(idx)
        
        self.chk_t2_apply_B.setChecked(self.params.get('apply_leak_B', False))
        self.spin_l_taumin_B.setValue(self.params.get('leak_tau_min_B', 0.0))
        self.spin_l_taumax_B.setValue(self.params.get('leak_tau_max_B', 5.0))
        self.spin_l_tmin_B.setValue(self.params.get('leak_t_min_B', -7.0))
        self.spin_l_tmax_B.setValue(self.params.get('leak_t_max_B', -1.0))
        idx_B = self.combo_l_method_B.findText(self.params.get('leak_method_B', 'Average'))
        if idx_B >= 0: self.combo_l_method_B.setCurrentIndex(idx_B)
        
        idx_order = self.combo_l_order.findText(self.params.get('leak_sub_order', 'Channel A first'))
        if idx_order >= 0: self.combo_l_order.setCurrentIndex(idx_order)
        
        self.spin_t3_vmax.setValue(self.params['t1_vmax'])
        
        # Tab 3 (Individual FFTs)
        idx_win = self.combo_t3_win.findText(self.params['fft_window_type'])
        if idx_win >= 0: self.combo_t3_win.setCurrentIndex(idx_win)
        self.spin_t3_min_t.setValue(self.params['fft_min_time'])
        self.spin_t3_max_t.setValue(self.params['fft_max_time'])
        self.spin_t3_pad.setValue(self.params['fft_pad_p2'])
        self.spin_t3_nl_mult.setValue(self.params['tab2_nl_multiplier'])
        
        # Tab 4 (Windowing)
        idx_w = self.combo_t4_type.findText(self.params['win_w_type'])
        if idx_w >= 0: self.combo_t4_type.setCurrentIndex(idx_w)
        self.spin_t4_alpha.setValue(self.params['win_tukey_alpha'])
        self.spin_t4_tmin.setValue(self.params['win_min_time'])
        self.spin_t4_tmax.setValue(self.params['win_max_time'])
        self.spin_t4_taumin.setValue(self.params['win_min_tau'])
        self.spin_t4_flatstart.setValue(self.params['win_flat_tau_start'])
        self.spin_t4_flatend.setValue(self.params['win_flat_tau_end'])
        self.spin_t4_taumax.setValue(self.params['win_max_tau'])
        self.chk_t4_subbase.setChecked(self.params['win_sub_baseline'])
        self.spin_t4_basemin.setValue(self.params['win_t_base_min'])
        self.spin_t4_basemax.setValue(self.params['win_t_base_max'])
        self.spin_t4_vmax.setValue(self.params['t1_vmax'])
        
        self.spin_t5_nt.setValue(self.params['fft2d_Nt'])
        self.spin_t5_ntau.setValue(self.params['fft2d_Ntau'])
        self.spin_t5_xmax.setValue(self.params['t5_x_max'])
        self.spin_t5_ymax.setValue(self.params['t5_y_max'])
        self.spin_t5_vmin.setValue(self.params.get('t5_vmin', 0.0))
        self.spin_t5_vmax.setValue(self.params.get('t5_vmax', 1.0))
        self.chk_t5_autoscale.setChecked(self.params.get('t5_autoscale', True))
        self.spin_t5_vmin.setEnabled(not self.chk_t5_autoscale.isChecked())
        self.spin_t5_vmax.setEnabled(not self.chk_t5_autoscale.isChecked())
        
        # Tab 7 (Gaussian Filter)
        idx_t7_win = self.combo_t7_win.findText(self.params['t7_fft_win'])
        if idx_t7_win >= 0: self.combo_t7_win.setCurrentIndex(idx_t7_win)
        self.spin_t7_mint.setValue(self.params['t7_fft_min_t'])
        self.spin_t7_maxt.setValue(self.params['t7_fft_max_t'])
        self.spin_t7_pad.setValue(self.params['t7_fft_pad'])
        self.spin_t7_centt.setValue(self.params['gauss_center_t'])
        self.spin_t7_centtau.setValue(self.params['gauss_center_tau'])
        self.spin_t7_fwhmt.setValue(self.params['gauss_fwhm_t'])
        self.spin_t7_fwhmtau.setValue(self.params['gauss_fwhm_tau'])
 
    def read_params_from_ui(self):
        # Tab 1
        self.params['apply_calibration'] = self.chk_apply_calib.isChecked()
        self.params['t1_min_t'] = self.spin_t1_min.value()
        self.params['t1_max_t'] = self.spin_t1_max.value()
        self.params['t1_vmax'] = self.spin_t1_vmax.value()
        self.params['t1_vmax_linear'] = self.spin_t1_vmax_linear.value()
        
        # Tab 2
        self.params['apply_leak_A'] = self.chk_t2_apply_A.isChecked()
        self.params['leak_tau_min'] = self.spin_l_taumin.value()
        self.params['leak_tau_max'] = self.spin_l_taumax.value()
        self.params['leak_t_min'] = self.spin_l_tmin.value()
        self.params['leak_t_max'] = self.spin_l_tmax.value()
        self.params['leak_method'] = self.combo_l_method.currentText()
        
        self.params['apply_leak_B'] = self.chk_t2_apply_B.isChecked()
        self.params['leak_tau_min_B'] = self.spin_l_taumin_B.value()
        self.params['leak_tau_max_B'] = self.spin_l_taumax_B.value()
        self.params['leak_t_min_B'] = self.spin_l_tmin_B.value()
        self.params['leak_t_min_B'] = self.spin_l_tmin_B.value()
        self.params['leak_t_max_B'] = self.spin_l_tmax_B.value()
        self.params['leak_method_B'] = self.combo_l_method_B.currentText()
        self.params['leak_sub_order'] = self.combo_l_order.currentText()
        
        # Tab 3
        self.params['fft_window_type'] = self.combo_t3_win.currentText()
        self.params['fft_min_time'] = self.spin_t3_min_t.value()
        self.params['fft_max_time'] = self.spin_t3_max_t.value()
        self.params['fft_pad_p2'] = self.spin_t3_pad.value()
        self.params['tab2_nl_multiplier'] = self.spin_t3_nl_mult.value()
        
        # Tab 4
        self.params['win_w_type'] = self.combo_t4_type.currentText()
        self.params['win_tukey_alpha'] = self.spin_t4_alpha.value()
        self.params['win_min_time'] = self.spin_t4_tmin.value()
        self.params['win_max_time'] = self.spin_t4_tmax.value()
        self.params['win_min_tau'] = self.spin_t4_taumin.value()
        self.params['win_flat_tau_start'] = self.spin_t4_flatstart.value()
        self.params['win_flat_tau_end'] = self.spin_t4_flatend.value()
        self.params['win_max_tau'] = self.spin_t4_taumax.value()
        self.params['win_sub_baseline'] = self.chk_t4_subbase.isChecked()
        self.params['win_t_base_min'] = self.spin_t4_basemin.value()
        self.params['win_t_base_max'] = self.spin_t4_basemax.value()
        
        # Tab 5
        self.params['fft2d_Nt'] = self.spin_t5_nt.value()
        self.params['fft2d_Ntau'] = self.spin_t5_ntau.value()
        self.params['t5_x_max'] = self.spin_t5_xmax.value()
        self.params['t5_y_max'] = self.spin_t5_ymax.value()
        self.params['t5_vmin'] = self.spin_t5_vmin.value()
        self.params['t5_vmax'] = self.spin_t5_vmax.value()
        self.params['t5_autoscale'] = self.chk_t5_autoscale.isChecked()
        
        # Tab 7
        self.params['t7_fft_win'] = self.combo_t7_win.currentText()
        self.params['t7_fft_min_t'] = self.spin_t7_mint.value()
        self.params['t7_fft_max_t'] = self.spin_t7_maxt.value()
        self.params['t7_fft_pad'] = self.spin_t7_pad.value()
        self.params['gauss_center_t'] = self.spin_t7_centt.value()
        self.params['gauss_center_tau'] = self.spin_t7_centtau.value()
        self.params['gauss_fwhm_t'] = self.spin_t7_fwhmt.value()
        self.params['gauss_fwhm_tau'] = self.spin_t7_fwhmtau.value()

    # ----------------------------------------------------
    # CORE INTERACTION LOGIC
    # ----------------------------------------------------
    def browse_base_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select a 2D Data File", "", "CSV Files (*_AB.csv *_A.csv *_B.csv *_NL.csv);;All Files (*)"
        )
        if file_path:
            base_dir = os.path.dirname(file_path)
            filename = os.path.basename(file_path)
            for suffix in ['_AB.csv', '_A.csv', '_B.csv', '_NL.csv']:
                if filename.endswith(suffix):
                    filename = filename.replace(suffix, "")
                    break
            self.base_name = os.path.join(base_dir, filename)
            self.edit_base_path.setText(self.base_name)
            self.edit_pdf_filename.setText(f"Summary_{filename}.pdf")
            
            # Auto load config inside base folder if it exists
            config_path = os.path.join(base_dir, "analysis_config.json")
            if os.path.exists(config_path):
                self.load_config_from_file(config_path)

    def browse_ref_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select a Reference Data File", "", "CSV Files (*_AB.csv *_A.csv *_B.csv *_NL.csv);;All Files (*)"
        )
        if file_path:
            ref_dir = os.path.dirname(file_path)
            ref_filename = os.path.basename(file_path)
            for suffix in ['_AB.csv', '_A.csv', '_B.csv', '_NL.csv']:
                if ref_filename.endswith(suffix):
                    ref_filename = ref_filename.replace(suffix, "")
                    break
            self.ref_base_name = os.path.join(ref_dir, ref_filename)
            self.edit_ref_path.setText(self.ref_base_name)

    def load_config_manual(self):
        default_dir = ""
        if self.base_name:
            default_dir = os.path.dirname(self.base_name)
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Configuration", default_dir, "JSON Files (*.json);;All Files (*)")
        if file_path:
            self.load_config_from_file(file_path)

    def load_config_from_file(self, path):
        try:
            with open(path, 'r') as f:
                cfg = json.load(f)
            for k, v in cfg.items():
                if k in ['plotting', 'active', 'active_plotting', 'plotting_settings'] and isinstance(v, dict):
                    for pk, pv in v.items():
                        if pk in self.params:
                            self.params[pk] = pv
                elif k in self.params:
                    self.params[k] = v
            self.sync_params_to_ui()
            QMessageBox.information(self, "Success", f"Loaded parameters from {os.path.basename(path)}.")
        except Exception as e:
            QMessageBox.warning(self, "Config Error", f"Failed to load config: {str(e)}")

    def save_config_manual(self):
        default_dir = "analysis_config.json"
        if self.base_name:
            default_dir = os.path.join(os.path.dirname(self.base_name), "analysis_config.json")
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Configuration", default_dir, "JSON Files (*.json);;All Files (*)")
        if file_path:
            self.read_params_from_ui()
            try:
                analysis_keys = [
                    'apply_calibration',
                    'fft_window_type', 'fft_min_time', 'fft_max_time', 'fft_pad_p2',
                    'apply_leak_A', 'leak_tau_min', 'leak_tau_max', 'leak_t_min', 'leak_t_max', 'leak_method',
                    'apply_leak_B', 'leak_tau_min_B', 'leak_tau_max_B', 'leak_t_min_B', 'leak_t_max_B', 'leak_method_B',
                    'win_w_type', 'win_tukey_alpha', 'win_min_time', 'win_max_time',
                    'win_flat_tau_start', 'win_flat_tau_end', 'win_min_tau', 'win_max_tau',
                    'win_sub_baseline', 'win_t_base_min', 'win_t_base_max',
                    'fft2d_Nt', 'fft2d_Ntau',
                    'gauss_center_t', 'gauss_center_tau', 'gauss_fwhm_t', 'gauss_fwhm_tau',
                    't7_fft_win', 't7_fft_min_t', 't7_fft_max_t', 't7_fft_pad'
                ]
                plotting_keys = [
                    't1_min_t', 't1_max_t', 't1_vmax', 't1_vmax_linear',
                    'tab2_nl_multiplier',
                    't5_x_max', 't5_y_max', 't5_vmin', 't5_vmax', 't5_autoscale'
                ]
                config_data = {k: self.params[k] for k in analysis_keys if k in self.params}
                plotting_data = {k: self.params[k] for k in plotting_keys if k in self.params}
                if plotting_data:
                    config_data['plotting'] = plotting_data

                with open(file_path, 'w') as f:
                    json.dump(config_data, f, indent=4)
                QMessageBox.information(self, "Success", f"Saved parameters config to {os.path.basename(file_path)}.")
            except Exception as e:
                QMessageBox.warning(self, "Config Error", f"Failed to save config: {str(e)}")

    def load_data(self):
        if not self.base_name:
            QMessageBox.warning(self, "Missing Path", "Please select a base data file first.")
            return

        try:
            base_dir = os.path.dirname(self.base_name)
            calib_path = os.path.join(base_dir, "calibration.csv")
            use_calib = self.chk_apply_calib.isChecked() and os.path.exists(calib_path)

            if use_calib:
                self.scan = THzExp(self.base_name, calibration_file=calib_path, shift_times=True, verbose=False)
            else:
                self.scan = THzExp(self.base_name, calibration_file=None, shift_times=True, verbose=False)

            # Pre-initialize scan.no_bg so that Tab 3 works cleanly before Tab 2 is run
            self.scan.no_bg = self.scan.NL.copy()

            # Set Metadata UI Label
            meta_str = json.dumps(self.scan.metadata, indent=4)
            self.txt_metadata.setText(meta_str)

            # Set dynamic defaults for limits
            taus = self.scan.A.columns[1:].astype(float)
            ts = self.scan.A['time'].values
            
            self.spin_t1_min.setValue(float(ts.min()))
            self.spin_t1_max.setValue(float(ts.max()))
            
            self.spin_l_taumin.setValue(0.0)
            self.spin_l_taumax.setValue(float(taus.max()))
            self.spin_l_tmin.setValue(float(ts.min() + 2.0))
            self.spin_l_tmax.setValue(-1.0)
            
            self.spin_l_taumin_B.setValue(float(taus.min()))
            self.spin_l_taumax_B.setValue(float(taus.min() + 1.0))
            self.spin_l_tmin_B.setValue(-1.0)
            self.spin_l_tmax_B.setValue(2.0)
            idx_B = self.combo_l_method_B.findText("Average")
            if idx_B >= 0: self.combo_l_method_B.setCurrentIndex(idx_B)

            self.spin_t3_min_t.setValue(float(ts.min()))
            self.spin_t3_max_t.setValue(float(ts.max()))

            self.spin_t4_tmin.setValue(float(ts.min()))
            self.spin_t4_tmax.setValue(float(ts.max()))
            self.spin_t4_taumin.setValue(float(taus.min()))
            self.spin_t4_taumax.setValue(float(taus.max()))
            self.spin_t4_flatstart.setValue(0.0)
            self.spin_t4_flatend.setValue(float(taus.max() - 1.0))
            self.spin_t4_basemin.setValue(-2.0)
            self.spin_t4_basemax.setValue(-1.0)
            
            self.spin_t7_mint.setValue(float(ts.min()))
            self.spin_t7_maxt.setValue(float(ts.max()))

            # Populate slider and index mapping for Tab 3
            self.slider_t3_tau.setRange(0, len(taus) - 1)
            closest_idx = np.argmin(np.abs(taus.values if hasattr(taus, 'values') else taus))
            self.slider_t3_tau.setValue(int(closest_idx))
            self.lbl_t3_slider_tau.setText(f"Selected τ = {taus.values[closest_idx] if hasattr(taus, 'values') else taus[closest_idx]:.3f} ps")

            QMessageBox.information(self, "Success", "2D THz Scan loaded successfully!")
            self.plot_tab1_grid()
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"An error occurred loading dataset:\n{str(e)}")

    # ----------------------------------------------------
    # PLOTTING HELPERS
    # ----------------------------------------------------
    def safe_heatmap_limits(self, tau):
        # Double padding safety check for single delay files
        if len(tau) == 1:
            return tau[0] - 0.5, tau[0] + 0.5
        return tau.min(), tau.max()

    def format_subplot(self, ax, title, xl, yl):
        ax.set_facecolor('#ffffff')
        ax.spines['bottom'].set_color('#cbd5e1')
        ax.spines['top'].set_color('#cbd5e1')
        ax.spines['left'].set_color('#cbd5e1')
        ax.spines['right'].set_color('#cbd5e1')
        ax.tick_params(colors='#475569', labelsize=9)
        ax.xaxis.label.set_color('#475569')
        ax.yaxis.label.set_color('#475569')
        ax.title.set_color('#0f172a')
        ax.title.set_weight('bold')
        ax.set_title(title, pad=6, fontsize=10)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.grid(True, color='#cbd5e1', linestyle='--', alpha=0.5)

    def draw_2d_heatmap(self, ax, df, title, vmax, xl="t (ps)", yl="τ (ps)"):
        t = df['time'].values
        tau = df.columns[1:].astype(float)
        z = df.drop(columns='time').values.T
        tau_min, tau_max = self.safe_heatmap_limits(tau)
        
        im = ax.imshow(z, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                       extent=[t.min(), t.max(), tau_min, tau_max],
                       origin='lower', aspect='auto', interpolation='nearest')
        ax.set_xlim(t.min(), t.max())
        ax.set_ylim(tau_min, tau_max)
        self.format_subplot(ax, title, xl, yl)
        return im

    # ----------------------------------------------------
    # TAB ACTIONS & PLOT ROUTINES
    # ----------------------------------------------------
    def plot_tab1_grid(self):
        if self.scan is None:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        self.read_params_from_ui()
        self.fig_t1.clear()
        
        # 2x2 Subplots layout
        axes = self.fig_t1.subplots(2, 2, sharex=True, sharey=True)
        dfs = [self.scan.AB, self.scan.NL, self.scan.A, self.scan.B]
        titles = ['AB Channel', 'Nonlinear (NL) Channel', 'A Channel', 'B Channel']
        
        tmin = self.spin_t1_min.value()
        tmax = self.spin_t1_max.value()
        vmax_nl = self.spin_t1_vmax.value()
        vmax_linear = self.spin_t1_vmax_linear.value()

        for idx, ax in enumerate(axes.flat):
            df = dfs[idx]
            # Crop in time direction for plotting if requested
            cropped_df = df[(df['time'] >= tmin) & (df['time'] <= tmax)]
            if cropped_df.empty: cropped_df = df
            
            # Select vmax based on channel
            vmax = vmax_nl if idx == 1 else vmax_linear
            
            self.draw_2d_heatmap(ax, cropped_df, titles[idx], vmax, 
                                 xl="t (ps)" if idx >= 2 else "", 
                                 yl="τ (ps)" if idx % 2 == 0 else "")

        self.canvas_t1.draw()

    def subtract_leak(self):
        if self.scan is None:
            return
        
        self.read_params_from_ui()
        
        try:
            current_no_bg = self.scan.NL.copy()
            fit_results_desc = []
            
            def do_sub_A(input_bg):
                taumin, taumax = self.params['leak_tau_min'], self.params['leak_tau_max']
                tmin, tmax = self.params['leak_t_min'], self.params['leak_t_max']
                if self.params['leak_method'] == "Average":
                    res = subtract_leak_NL(input_bg, taumin, taumax, tmin, tmax, tau_step=self.scan.tau_step)
                    return res, "A: Averaging applied."
                else: # Fit
                    res, fit_params = fit_leak_NL(input_bg, self.scan.A, taumin, taumax, tmin, tmax, tau_step=self.scan.tau_step)
                    return res, f"A Fit:\n  Amp = {fit_params[0]:.4e}\n  Phase = {fit_params[1]:.4f} rad"

            def do_sub_B(input_bg):
                taumin_B, taumax_B = self.params['leak_tau_min_B'], self.params['leak_tau_max_B']
                tmin_B, tmax_B = self.params['leak_t_min_B'], self.params['leak_t_max_B']
                if self.params['leak_method_B'] == "Average":
                    res = subtract_still_leak_NL(input_bg, taumin_B, taumax_B, tmin_B, tmax_B, tau_step=self.scan.tau_step)
                    return res, "B: Averaging applied."
                else: # Fit
                    res, fit_params_B = fit_leak_NL(input_bg, self.scan.B, taumin_B, taumax_B, tmin_B, tmax_B, tau_step=self.scan.tau_step)
                    return res, f"B Fit:\n  Amp = {fit_params_B[0]:.4e}\n  Phase = {fit_params_B[1]:.4f} rad"

            order = self.params.get('leak_sub_order', 'Channel A first')
            
            if order == "Channel A first":
                if self.params.get('apply_leak_A', True):
                    current_no_bg, msg = do_sub_A(current_no_bg)
                    fit_results_desc.append(msg)
                else:
                    fit_results_desc.append("A: Subtraction disabled.")
                    
                if self.params.get('apply_leak_B', False):
                    current_no_bg, msg = do_sub_B(current_no_bg)
                    fit_results_desc.append(msg)
                else:
                    fit_results_desc.append("B: Subtraction disabled.")
                    
            elif order == "Channel B first":
                if self.params.get('apply_leak_B', False):
                    current_no_bg, msg = do_sub_B(current_no_bg)
                    fit_results_desc.append(msg)
                else:
                    fit_results_desc.append("B: Subtraction disabled.")
                    
                if self.params.get('apply_leak_A', True):
                    current_no_bg, msg = do_sub_A(current_no_bg)
                    fit_results_desc.append(msg)
                else:
                    fit_results_desc.append("A: Subtraction disabled.")
                    
            elif order == "Simultaneous":
                leak_A_data = None
                leak_B_data = None
                
                if self.params.get('apply_leak_A', True):
                    res_A, msg_A = do_sub_A(self.scan.NL.copy())
                    leak_A_data = self.scan.NL.drop(columns='time').values - res_A.drop(columns='time').values
                    fit_results_desc.append(msg_A)
                else:
                    fit_results_desc.append("A: Subtraction disabled.")
                    
                if self.params.get('apply_leak_B', False):
                    res_B, msg_B = do_sub_B(self.scan.NL.copy())
                    leak_B_data = self.scan.NL.drop(columns='time').values - res_B.drop(columns='time').values
                    fit_results_desc.append(msg_B)
                else:
                    fit_results_desc.append("B: Subtraction disabled.")
                    
                current_data = self.scan.NL.drop(columns='time').values
                if leak_A_data is not None:
                    current_data = current_data - leak_A_data
                if leak_B_data is not None:
                    current_data = current_data - leak_B_data
                    
                current_no_bg = pd.DataFrame(current_data, columns=self.scan.NL.columns[1:])
                current_no_bg.insert(0, 'time', self.scan.NL['time'].values)
            
            self.scan.no_bg = current_no_bg
            self.lbl_t2_fit.setText("\n".join(fit_results_desc))
            
            # Render plots
            self.fig_t2.clear()
            axes = self.fig_t2.subplots(1, 2, sharex=True, sharey=True)
            vmax = self.spin_t3_vmax.value()
            
            # Plot before
            self.draw_2d_heatmap(axes[0], self.scan.NL, "Before: Raw NL", vmax, xl="t (ps)", yl="τ (ps)")
            
            # Overlay region boundaries for A if A is enabled
            if self.params.get('apply_leak_A', True):
                taumin, taumax = self.params['leak_tau_min'], self.params['leak_tau_max']
                tmin, tmax = self.params['leak_t_min'], self.params['leak_t_max']
                x_corners = [tmin, tmax, tmax, tmin, tmin]
                y_corners = [taumin, taumin, taumax, taumax, taumin]
                axes[0].plot(x_corners, y_corners, '--k', linewidth=1.5, label='A Region')
            
            # Overlay region boundaries for B if B is enabled
            if self.params.get('apply_leak_B', False):
                taumin_B, taumax_B = self.params['leak_tau_min_B'], self.params['leak_tau_max_B']
                tmin_B, tmax_B = self.params['leak_t_min_B'], self.params['leak_t_max_B']
                x_corners_B = [tmin_B, tmax_B, tmax_B, tmin_B, tmin_B]
                y_corners_B = [taumin_B, taumin_B, taumax_B, taumax_B, taumin_B]
                axes[0].plot(x_corners_B, y_corners_B, '--b', linewidth=1.5, label='B Region')
            
            if self.params.get('apply_leak_A', True) or self.params.get('apply_leak_B', False):
                axes[0].legend(fontsize=8, loc='best')
            
            # Plot after
            self.draw_2d_heatmap(axes[1], self.scan.no_bg, "After: Leak Subtracted NL", vmax, xl="t (ps)", yl="")
            self.canvas_t2.draw()
            
            QMessageBox.information(self, "Success", "Leak subtracted successfully!")
        except Exception as e:
            QMessageBox.critical(self, "Subtraction Error", f"Failed to fit/subtract leak background:\n{str(e)}")

    def compute_individual_ffts(self):
        if self.scan is None:
            return
        
        self.read_params_from_ui()
        w_type = self.combo_t3_win.currentText()
        w_type_backend = ('tukey', 0.5) if w_type == 'tukey (alpha=0.5)' else w_type
        
        try:
            # 1. Compute Sample FFTs (TDS)
            fft_A, _ = do_fft_all_taus(self.scan.A, window=w_type_backend, 
                                       min_time=self.params['fft_min_time'], 
                                       max_time=self.params['fft_max_time'], 
                                       pad_power2=self.params['fft_pad_p2'])
            fft_B, _ = do_fft_all_taus(self.scan.B, window=w_type_backend, 
                                       min_time=self.params['fft_min_time'], 
                                       max_time=self.params['fft_max_time'], 
                                       pad_power2=self.params['fft_pad_p2'])
            fft_AB, _ = do_fft_all_taus(self.scan.AB, window=w_type_backend, 
                                       min_time=self.params['fft_min_time'], 
                                       max_time=self.params['fft_max_time'], 
                                       pad_power2=self.params['fft_pad_p2'])
            fft_NL, _ = do_fft_all_taus(self.scan.no_bg, window=w_type_backend, 
                                       min_time=self.params['fft_min_time'], 
                                       max_time=self.params['fft_max_time'], 
                                       pad_power2=self.params['fft_pad_p2'])
            
            self.fft_A = fft_A
            self.fft_B = fft_B
            self.fft_AB = fft_AB
            self.fft_NL = fft_NL

            # 2. Reference Scan calculations if provided
            if self.ref_base_name:
                base_dir = os.path.dirname(self.ref_base_name)
                calib_path = os.path.join(base_dir, "calibration.csv")
                use_calib_ref = self.chk_apply_calib.isChecked() and os.path.exists(calib_path)
                
                self.ref_scan = THzExp(self.ref_base_name, calibration_file=calib_path if use_calib_ref else None, shift_times=True, verbose=False)
                
                ref_fft_A, _ = do_fft_all_taus(self.ref_scan.A, window=w_type_backend, 
                                               min_time=self.params['fft_min_time'], 
                                               max_time=self.params['fft_max_time'], 
                                               pad_power2=self.params['fft_pad_p2'])
                ref_fft_B, _ = do_fft_all_taus(self.ref_scan.B, window=w_type_backend, 
                                               min_time=self.params['fft_min_time'], 
                                               max_time=self.params['fft_max_time'], 
                                               pad_power2=self.params['fft_pad_p2'])
                self.fft_ref_A = ref_fft_A
                self.fft_ref_B = ref_fft_B
                
            self.plot_individual_ffts()
        except Exception as e:
            QMessageBox.critical(self, "FFT Error", f"Failed to compute FFTs:\n{str(e)}")

    def on_t3_slider_changed(self):
        if self.scan is None:
            return
        idx = self.slider_t3_tau.value()
        taus = self.scan.A.columns[1:].astype(float)
        if idx >= 0 and idx < len(taus):
            self.lbl_t3_slider_tau.setText(f"Selected τ = {taus[idx]:.3f} ps")
            self.plot_individual_ffts()

    def plot_individual_ffts(self):
        if not hasattr(self, 'fft_A') or self.fft_A is None:
            return
        
        # Clear all three figures
        self.fig_t3_tds.clear()
        self.fig_t3_trans.clear()
        self.fig_t3_opt.clear()
        
        # Get selected tau index value
        selected_idx = self.slider_t3_tau.value()
        taus = self.scan.A.columns[1:].astype(float)
        if selected_idx < 0 or selected_idx >= len(taus):
            return
        selected_tau = taus[selected_idx]
        selected_tau_str = f"{selected_tau:.3f}"
        col_match = self.scan.A.columns[1 + selected_idx]
        ref_col = self.ref_scan.A.columns[1] if (self.ref_base_name and self.ref_scan is not None) else None
        
        # Parameters
        nl_multiplier = self.spin_t3_nl_mult.value()
        max_freq = self.spin_t3_max_f.value()
        log_scale = self.chk_t3_log.isChecked()
        y_lbl = "log10(Amplitude) (a.u.)" if log_scale else "Amplitude (a.u.)"
        
        # Helper function for plotting spectra
        def plot_ch(ax, f, y, label, col, style='-'):
            val = np.abs(y)
            if log_scale:
                val = np.log10(np.clip(val, 1e-6, None))
            ax.plot(f, val, color=col, linestyle=style, label=label)

        # ----------------------------------------------------
        # SUB-TAB 1: TDS Channels (2x2 Grid)
        # ----------------------------------------------------
        axes_tds = self.fig_t3_tds.subplots(2, 2)
        
        # Top-Left: Time Domain AB and NL
        axes_tds[0, 0].plot(self.scan.AB['time'], self.scan.AB[col_match], 'g-', label='AB-pulse')
        axes_tds[0, 0].plot(self.scan.no_bg['time'], self.scan.no_bg[col_match] * nl_multiplier, 'm-', label=f'NL x{nl_multiplier}')
        axes_tds[0, 0].legend(fontsize=8, loc='best')
        self.format_subplot(axes_tds[0, 0], f"Time Domain: AB & NL (τ={selected_tau_str} ps)", "t (ps)", "Signal (a.u.)")
        
        # Top-Right: FFT Spectra AB and NL
        freqs = self.fft_A['freq']
        plot_ch(axes_tds[0, 1], freqs, self.fft_AB[col_match], 'AB-pulse', 'green')
        plot_ch(axes_tds[0, 1], freqs, self.fft_NL[col_match] * nl_multiplier, f'NL x{nl_multiplier}', 'magenta')
        axes_tds[0, 1].set_xlim(0, max_freq)
        axes_tds[0, 1].legend(fontsize=8, loc='best')
        self.format_subplot(axes_tds[0, 1], "FFT Magnitude: AB & NL", "Frequency (THz)", y_lbl)
        
        # Bottom-Left: Time Domain A, B, A_ref, B_ref
        axes_tds[1, 0].plot(self.scan.B['time'], self.scan.B[col_match], 'b-', label='B-pulse')
        axes_tds[1, 0].plot(self.scan.A['time'], self.scan.A[col_match], 'r-', label='A-pulse')
        if self.ref_base_name and self.chk_plot_ref.isChecked():
            axes_tds[1, 0].plot(self.ref_scan.B['time'], self.ref_scan.B[ref_col], 'b--', alpha=0.5, label='Ref B')
            axes_tds[1, 0].plot(self.ref_scan.A['time'], self.ref_scan.A[ref_col], 'r--', alpha=0.5, label='Ref A')
        axes_tds[1, 0].legend(fontsize=8, loc='best')
        self.format_subplot(axes_tds[1, 0], "Time Domain: A & B Channels", "t (ps)", "Signal (a.u.)")
        
        # Bottom-Right: FFT Spectra A, B, A_ref, B_ref
        plot_ch(axes_tds[1, 1], freqs, self.fft_B[col_match], 'B-pulse', 'blue')
        plot_ch(axes_tds[1, 1], freqs, self.fft_A[col_match], 'A-pulse', 'red')
        if self.ref_base_name and self.chk_plot_ref.isChecked():
            plot_ch(axes_tds[1, 1], self.fft_ref_B['freq'], self.fft_ref_B[ref_col], 'Ref B', 'blue', '--')
            plot_ch(axes_tds[1, 1], self.fft_ref_A['freq'], self.fft_ref_A[ref_col], 'Ref A', 'red', '--')
        axes_tds[1, 1].set_xlim(0, max_freq)
        axes_tds[1, 1].legend(fontsize=8, loc='best')
        self.format_subplot(axes_tds[1, 1], "FFT Magnitude: A & B Channels", "Frequency (THz)", y_lbl)
        
        self.canvas_t3_tds.draw()
        
        # ----------------------------------------------------
        # SUB-TAB 2: Transmission / Reflection & Phase
        # ----------------------------------------------------
        axes_trans = self.fig_t3_trans.subplots(1, 2)
        
        if self.ref_base_name:
            try:
                # TDS Transmission calculations
                data_B_arr = np.array([self.scan.B['time'].values, self.scan.B[col_match].values])
                ref_B_arr = np.array([self.ref_scan.B['time'].values, self.ref_scan.B[ref_col].values])
                data_A_arr = np.array([self.scan.A['time'].values, self.scan.A[col_match].values])
                ref_A_arr = np.array([self.ref_scan.A['time'].values, self.ref_scan.A[ref_col].values])
                
                fft_B_arr = np.array([self.fft_B['freq'].values, np.abs(self.fft_B[col_match].values), np.angle(self.fft_B[col_match].values)])
                ref_fft_B_arr = np.array([self.fft_ref_B['freq'].values, np.abs(self.fft_ref_B[ref_col].values), np.angle(self.fft_ref_B[ref_col].values)])
                fft_A_arr = np.array([self.fft_A['freq'].values, np.abs(self.fft_A[col_match].values), np.angle(self.fft_A[col_match].values)])
                ref_fft_A_arr = np.array([self.fft_ref_A['freq'].values, np.abs(self.fft_ref_A[ref_col].values), np.angle(self.fft_ref_A[ref_col].values)])
                
                fit_range = [self.spin_t3_uw_min.value(), self.spin_t3_uw_max.value()]
                
                T_B = get_T_tds(ref_B_arr, ref_fft_B_arr, data_B_arr, fft_B_arr, freqs_for_fit=fit_range)
                T_A = get_T_tds(ref_A_arr, ref_fft_A_arr, data_A_arr, fft_A_arr, freqs_for_fit=fit_range)
                
                is_refl = self.chk_reflection.isChecked()
                amp_title = "Reflection Amplitude" if is_refl else "Transmission Amplitude"
                phase_title = "Reflection Phase (rad)" if is_refl else "Transmission Phase (rad)"
                
                # Plot 1: Amplitude
                axes_trans[0].plot(T_B[0], T_B[1], 'b-', label='B Amplitude')
                axes_trans[0].plot(T_A[0], T_A[1], 'r-', label='A Amplitude')
                axes_trans[0].set_xlim(0, max_freq)
                axes_trans[0].set_ylim(-0.1, None)
                axes_trans[0].legend(fontsize=8, loc='best')
                self.format_subplot(axes_trans[0], amp_title, "Frequency (THz)", "Amplitude")
                
                # Plot 2: Phase
                axes_trans[1].plot(T_B[0], T_B[2], 'b-', label='B Phase')
                axes_trans[1].plot(T_A[0], T_A[2], 'r-', label='A Phase')
                axes_trans[1].set_xlim(0, max_freq)
                axes_trans[1].legend(fontsize=8, loc='best')
                self.format_subplot(axes_trans[1], phase_title, "Frequency (THz)", "Phase (rad)")
                
            except Exception as e:
                axes_trans[0].text(0.1, 0.5, f"TDS Calculation Failed:\n{str(e)}", color='red')
                self.format_subplot(axes_trans[0], "TDS Output Error", "Frequency (THz)", "")
        else:
            axes_trans[0].text(0.1, 0.5, "Load reference scan in left controls\nto display transmission.", color='#64748b')
            self.format_subplot(axes_trans[0], "TDS Output (Ref Scan Required)", "", "")
 
        self.canvas_t3_trans.draw()
        
        # ----------------------------------------------------
        # SUB-TAB 3: Extracted Optical Constants (n, alpha)
        # ----------------------------------------------------
        axes_opt = self.fig_t3_opt.subplots(1, 2)
        
        # Pre-calculate speed of light
        c = 29.9792458  # Speed of light in cm/ps
        if self.ref_base_name:
            try:
                # TDS Transmission calculations
                data_B_arr = np.array([self.scan.B['time'].values, self.scan.B[col_match].values])
                ref_B_arr = np.array([self.ref_scan.B['time'].values, self.ref_scan.B[ref_col].values])
                data_A_arr = np.array([self.scan.A['time'].values, self.scan.A[col_match].values])
                ref_A_arr = np.array([self.ref_scan.A['time'].values, self.ref_scan.A[ref_col].values])
                
                fft_B_arr = np.array([self.fft_B['freq'].values, np.abs(self.fft_B[col_match].values), np.angle(self.fft_B[col_match].values)])
                ref_fft_B_arr = np.array([self.fft_ref_B['freq'].values, np.abs(self.fft_ref_B[ref_col].values), np.angle(self.fft_ref_B[ref_col].values)])
                fft_A_arr = np.array([self.fft_A['freq'].values, np.abs(self.fft_A[col_match].values), np.angle(self.fft_A[col_match].values)])
                ref_fft_A_arr = np.array([self.fft_ref_A['freq'].values, np.abs(self.fft_ref_A[ref_col].values), np.angle(self.fft_ref_A[ref_col].values)])
                
                fit_range = [self.spin_t3_uw_min.value(), self.spin_t3_uw_max.value()]
                
                T_B = get_T_tds(ref_B_arr, ref_fft_B_arr, data_B_arr, fft_B_arr, freqs_for_fit=fit_range)
                T_A = get_T_tds(ref_A_arr, ref_fft_A_arr, data_A_arr, fft_A_arr, freqs_for_fit=fit_range)
                
                c = 29.9792458  # Speed of light in cm/ps
                
                # Prevent division by zero
                denom_A = 1 + T_A[1]**2 - 2 * T_A[1] * np.cos(T_A[2])
                denom_A = np.where(denom_A == 0, np.nan, denom_A)
                n_A = (1 - T_A[1]**2) / denom_A
                alpha_A = (4 * np.pi * T_A[0] / c) * (2 * T_A[1] * np.sin(T_A[2]) / denom_A)
                
                denom_B = 1 + T_B[1]**2 - 2 * T_B[1] * np.cos(T_B[2])
                denom_B = np.where(denom_B == 0, np.nan, denom_B)
                n_B = (1 - T_B[1]**2) / denom_B
                alpha_B = (4 * np.pi * T_B[0] / c) * (2 * T_B[1] * np.sin(T_B[2]) / denom_B)
                
                # Plot 1: Refractive Index n
                axes_opt[0].plot(T_B[0], n_B, 'b-', label='n_B')
                axes_opt[0].plot(T_A[0], n_A, 'r-', label='n_A')
                axes_opt[0].set_xlim(0, max_freq)
                axes_opt[0].legend(fontsize=8, loc='best')
                self.format_subplot(axes_opt[0], "Refractive Index (n)", "Frequency (THz)", "Index n")
                
                # Plot 2: Absorption alpha
                axes_opt[1].plot(T_B[0], alpha_B, 'b-', label='alpha_B')
                axes_opt[1].plot(T_A[0], alpha_A, 'r-', label='alpha_A')
                axes_opt[1].set_xlim(0, max_freq)
                axes_opt[1].legend(fontsize=8, loc='best')
                self.format_subplot(axes_opt[1], "Absorption (α)", "Frequency (THz)", "Absorption (cm⁻¹)")
                
            except Exception as e:
                axes_opt[0].text(0.1, 0.5, f"Optical Constants Failed:\n{str(e)}", color='red')
                self.format_subplot(axes_opt[0], "Error", "Frequency (THz)", "")
        else:
            axes_opt[0].text(0.1, 0.5, "Load reference scan in left controls\nto display optical constants.", color='#64748b')
            self.format_subplot(axes_opt[0], "Ref Scan Required", "", "")
            
        self.canvas_t3_opt.draw()

    def apply_window(self):
        if self.scan is None:
            return
        
        self.read_params_from_ui()
        w_type = self.combo_t4_type.currentText()
        t_window = ('tukey', self.spin_t4_alpha.value()) if w_type == 'tukey' else w_type
        
        try:
            self.scan.windowed = window_2d(
                self.scan.no_bg, t_window=t_window,
                flat_tau_start=self.params['win_flat_tau_start'],
                flat_tau_end=self.params['win_flat_tau_end'],
                min_tau=self.params['win_min_tau'],
                max_tau=self.params['win_max_tau'],
                min_time=self.params['win_min_time'],
                max_time=self.params['win_max_time'],
                subtract_baseline=self.params['win_sub_baseline'],
                t_base_min=self.params['win_t_base_min'],
                t_base_max=self.params['win_t_base_max']
            )
            
            # Plot before / after maps
            self.fig_t4.clear()
            axes = self.fig_t4.subplots(1, 2, sharex=True, sharey=True)
            vmax = self.spin_t4_vmax.value()
            
            self.draw_2d_heatmap(axes[0], self.scan.no_bg, "Before: Subtracted NL", vmax, xl="t (ps)", yl="τ (ps)")
            
            # Overlay baseline area if active
            if self.chk_t4_subbase.isChecked():
                tbm, tbM = self.params['win_t_base_min'], self.params['win_t_base_max']
                taus = self.scan.no_bg.columns[1:].astype(float)
                taum, tauM = self.safe_heatmap_limits(taus)
                axes[0].plot([tbm, tbM, tbM, tbm, tbm], [taum, taum, tauM, tauM, taum], '--k', linewidth=1.2, label='Baseline')
            
            self.draw_2d_heatmap(axes[1], self.scan.windowed, "After: Windowed NL", vmax, xl="t (ps)", yl="")
            self.canvas_t4.draw()
            
            QMessageBox.information(self, "Success", "2D Windowing and baseline corrections applied successfully!")
        except Exception as e:
            QMessageBox.critical(self, "Windowing Error", f"Failed to apply windowing parameters:\n{str(e)}")

    def compute_2d_fft_tab(self):
        if self.scan is None or not hasattr(self.scan, 'windowed'):
            QMessageBox.warning(self, "Missing Stage", "Please complete windowing in Tab 4 first.")
            return
        
        self.read_params_from_ui()
        
        try:
            self.scan.do_2dfft(data=self.scan.windowed, window=None,
                              Nt=self.params['fft2d_Nt'], Ntau=self.params['fft2d_Ntau'])
            
            # Compute average A and B spectra for normalizations
            pad_p2 = int(max(1, np.log2(self.params['fft2d_Nt'])))
            w_type = self.combo_t4_type.currentText()
            t_win = (w_type, self.spin_t4_alpha.value()) if w_type == 'tukey' else w_type
            
            # 1D FFT maps
            fft_1d_df, _ = do_fft_all_taus(self.scan.windowed, window=None, min_time=-np.inf, max_time=np.inf, pad_power2=pad_p2)
            self.scan.ft_1d_df = fft_1d_df
            
            fft_B_win_df, _ = do_fft_all_taus(self.scan.B, window=t_win, min_time=self.params['win_min_time'], max_time=self.params['win_max_time'], pad_power2=pad_p2)
            self.scan.fft_B_avg = fft_B_win_df.drop(columns='freq').values.mean(axis=1)
            
            fft_A_win_df, _ = do_fft_all_taus(self.scan.A, window=t_win, min_time=self.params['win_min_time'], max_time=self.params['win_max_time'], pad_power2=pad_p2)
            self.scan.fft_A_avg = fft_A_win_df.drop(columns='freq').values.mean(axis=1)
            
            self.plot_2d_fft_results()
        except Exception as e:
            QMessageBox.critical(self, "2D FFT Error", f"Computation failed:\n{str(e)}")

    def apply_normalization(self, raw_data, method):
        if method == 'None':
            return raw_data
        
        norm_ch = 'A' if 'A-pulse' in method else 'B'
        avg_fft = getattr(self.scan, f'fft_{norm_ch}_avg', None)
        if avg_fft is None:
            return raw_data
            
        if 'FFT' in method:
            # Map 1D average slice to 2D shape along probe frequency
            # avg_fft is 1D complex array of length Nt.
            # We align it with freq_t (which has positive and negative frequencies).
            # Let's extract frequencies and map correctly.
            # To do this safely, we match complex elements using a mapping function
            mapped_1d = np.zeros(len(self.scan.freq_t), dtype=complex)
            dt = self.scan.windowed['time'].values[1] - self.scan.windowed['time'].values[0]
            fft_size = self.params['fft2d_Nt']
            full_freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=dt))
            for i, f in enumerate(self.scan.freq_t):
                idx = np.argmin(np.abs(full_freqs - f))
                mapped_1d[i] = avg_fft[idx]
            
            conj = np.conj(mapped_1d)
            mag_sq = np.abs(mapped_1d)**2
            mag_sq[mag_sq == 0] = 1e-12
            
            # Multiply across coordinates: raw_data has shape (len(freq_tau), len(freq_t))
            return 2 * (raw_data * conj[np.newaxis, :]) / mag_sq[np.newaxis, :]
        else: # Power normalization
            scalar = np.sum(np.abs(avg_fft))
            if scalar == 0: scalar = 1.0
            return raw_data / scalar

    def plot_2d_fft_results(self):
        if self.scan is None or self.scan.ft_data is None:
            return
        
        self.fig_t5.clear()
        
        # Layout: Left column is 2D FFT heatmap, right column has 1D Time-Freq map and Projections.
        # We can construct this using gridspec.
        gs = gridspec.GridSpec(2, 2, figure=self.fig_t5, width_ratios=[1.2, 1], height_ratios=[1, 1])
        ax_fft = self.fig_t5.add_subplot(gs[:, 0])
        ax_tf = self.fig_t5.add_subplot(gs[0, 1])
        ax_proj = self.fig_t5.add_subplot(gs[1, 1])
        
        # Load plotting choices
        v_mode = self.combo_t5_val.currentText()
        norm_meth = self.combo_t5_norm.currentText()
        log_scale = self.chk_t5_log.isChecked()
        cmap = self.combo_t5_cmap.currentText()
        
        max_x = self.spin_t5_xmax.value()
        max_y = self.spin_t5_ymax.value()
        
        autoscale = self.chk_t5_autoscale.isChecked()
        vmin = None if autoscale else self.spin_t5_vmin.value()
        vmax = None if autoscale else self.spin_t5_vmax.value()
        
        # 1. 2D FFT heatmap
        z_comp = self.apply_normalization(self.scan.ft_data, norm_meth)
        
        if v_mode == 'Amplitude': z_2d = np.abs(z_comp)
        elif v_mode == 'Real': z_2d = np.real(z_comp)
        elif v_mode == 'Imaginary': z_2d = np.imag(z_comp)
        else: z_2d = np.angle(z_comp)
        
        if log_scale and v_mode != 'Phase':
            z_2d = np.log10(np.clip(z_2d, 1e-10, None))
            
        # Draw Heatmap
        im = ax_fft.imshow(z_2d, cmap=cmap, origin='lower', aspect='auto',
                           extent=[self.scan.freq_t.min(), self.scan.freq_t.max(), self.scan.freq_tau.min(), self.scan.freq_tau.max()],
                           interpolation='nearest', vmin=vmin, vmax=vmax)
        ax_fft.set_xlim(0, max_x)
        ax_fft.set_ylim(-max_y, max_y)
        
        # Plot standard reference curves (white dashed lines)
        x_vals = np.linspace(0, max_x, 200)
        ax_fft.plot(x_vals, np.zeros_like(x_vals), '--w', alpha=0.7, linewidth=1.5, label='y=0')
        ax_fft.plot(x_vals, x_vals, '--w', alpha=0.7, linewidth=1.5, label='y=x')
        ax_fft.plot(x_vals, -x_vals, '--w', alpha=0.7, linewidth=1.5, label='y=-x')
        ax_fft.plot(x_vals, 2 * x_vals, '--w', alpha=0.7, linewidth=1.5, label='y=2x')
        
        self.fig_t5.colorbar(im, ax=ax_fft, fraction=0.046, pad=0.04)
        self.format_subplot(ax_fft, f"2D FFT ({v_mode})", "Probe Frequency ν_t (THz)", "Excitation Frequency ν_τ (THz)")

        # 2. 1D Time-Freq Map
        # ft_1d_df: cols are tau, rows are freq
        temp_df = self.scan.ft_1d_df.copy()
        if norm_meth != 'None':
            # Apply 1D normalization along probe frequency axis
            norm_ch = 'A' if 'A-pulse' in norm_meth else 'B'
            avg_fft = getattr(self.scan, f'fft_{norm_ch}_avg', None)
            if avg_fft is not None:
                # Align complex arrays
                cols = temp_df.columns.drop('freq')
                conj = np.conj(avg_fft)[:, np.newaxis]
                mag_sq = (np.abs(avg_fft)**2)[:, np.newaxis]
                mag_sq[mag_sq == 0] = 1e-12
                temp_df[cols] = 2 * (temp_df[cols].values * conj) / mag_sq
                
        z_tf = temp_df.drop(columns='freq').values.T
        if v_mode == 'Amplitude': z_1d = np.abs(z_tf)
        elif v_mode == 'Real': z_1d = np.real(z_tf)
        elif v_mode == 'Imaginary': z_1d = np.imag(z_tf)
        else: z_1d = np.angle(z_tf)
        
        if log_scale and v_mode != 'Phase':
            z_1d = np.log10(np.clip(z_1d, 1e-10, None))
            
        freqs_1d = temp_df['freq'].values
        taus_1d = temp_df.columns[1:].astype(float)
        tau_min, tau_max = self.safe_heatmap_limits(taus_1d)
        
        im_tf = ax_tf.imshow(z_1d, cmap=cmap, origin='lower', aspect='auto',
                             extent=[freqs_1d.min(), freqs_1d.max(), tau_min, tau_max],
                             interpolation='nearest', vmin=vmin, vmax=vmax)
        ax_tf.set_xlim(0, max_x)
        ax_tf.set_ylim(tau_min, tau_max)
        self.fig_t5.colorbar(im_tf, ax=ax_tf, fraction=0.046, pad=0.04)
        self.format_subplot(ax_tf, "1D Time-Freq Map", "Probe Frequency (THz)", "Excitation Delay τ (ps)")

        # 3. Projections
        # Calculate sums along axes
        pos_t_mask = self.scan.freq_t >= 0
        freq_t_pos = self.scan.freq_t[pos_t_mask]
        
        # Take magnitude
        mag_fft = np.abs(z_comp)
        proj_probe = np.sum(mag_fft[:, pos_t_mask], axis=0)
        proj_exc = np.sum(mag_fft, axis=1)
        
        ax_proj.plot(freq_t_pos, proj_probe, 'm-', label='Probe Proj')
        ax_proj2 = ax_proj.twiny()
        ax_proj2.plot(self.scan.freq_tau, proj_exc, 'g-', label='Excitation Proj')
        
        ax_proj.set_xlim(0, max_x)
        ax_proj2.set_xlim(-max_y, max_y)
        self.format_subplot(ax_proj, "Summed Projections", "Probe Frequency (THz) (Bottom)", "Intensity (a.u.)")
        ax_proj2.set_xlabel("Excitation Frequency (THz) (Top)", color='green', fontsize=9)
        ax_proj2.tick_params(colors='green', labelsize=9)
        
        self.canvas_t5.draw()

    # ----------------------------------------------------
    # TAB 6: CROSS SECTIONS
    # ----------------------------------------------------
    def add_predefined_line(self, name):
        color_map = {
            "Cyan": "cyan", "Red": "red", "Blue": "blue", "Green": "green",
            "Magenta": "magenta", "Yellow": "yellow", "Orange": "orange", "Black": "black"
        }
        col = color_map[self.combo_t6_color.currentText()]
        
        if name == "y=0":
            self.cs_lines.append({'m': 0, 'b': 0, 'name': "y=0", 'color': col, 'vert': False, 'c': 0.0})
        elif name == "y=x":
            self.cs_lines.append({'m': 1.0, 'b': 0, 'name': "y=x", 'color': col, 'vert': False, 'c': 0.0})
        elif name == "y=-x":
            self.cs_lines.append({'m': -1.0, 'b': 0, 'name': "y=-x", 'color': col, 'vert': False, 'c': 0.0})
        elif name == "y=2x":
            self.cs_lines.append({'m': 2.0, 'b': 0, 'name': "y=2x", 'color': col, 'vert': False, 'c': 0.0})
        elif name == "x=0":
            self.cs_lines.append({'m': 0, 'b': 0, 'name': "x=0", 'color': col, 'vert': True, 'c': 0.0})
            
        self.update_active_slices_list()
        self.plot_cross_sections()

    def add_custom_line(self):
        color_map = {
            "Cyan": "cyan", "Red": "red", "Blue": "blue", "Green": "green",
            "Magenta": "magenta", "Yellow": "yellow", "Orange": "orange", "Black": "black"
        }
        col = color_map[self.combo_t6_color.currentText()]
        
        is_vert = self.chk_t6_vert.isChecked()
        if is_vert:
            c = self.spin_t6_c.value()
            self.cs_lines.append({'m': 0, 'b': 0, 'name': f"x={c:.2f}", 'color': col, 'vert': True, 'c': c})
        else:
            m = self.spin_t6_m.value()
            b = self.spin_t6_b.value()
            self.cs_lines.append({'m': m, 'b': b, 'name': f"y={m:.2f}x+{b:.2f}", 'color': col, 'vert': False, 'c': 0.0})
            
        self.update_active_slices_list()
        self.plot_cross_sections()

    def update_active_slices_list(self):
        self.lst_t6_lines.clear()
        for idx, line in enumerate(self.cs_lines):
            item = QListWidgetItem(line['name'])
            # Create a small color indicator
            item.setForeground(QColor(line['color'] if line['color'] != 'black' else '#0f172a'))
            self.lst_t6_lines.addItem(item)

    def remove_slice_line(self):
        curr_row = self.lst_t6_lines.currentRow()
        if curr_row >= 0:
            self.cs_lines.pop(curr_row)
            self.update_active_slices_list()
            self.plot_cross_sections()

    def plot_cross_sections(self):
        if self.scan is None or self.scan.ft_data is None:
            return
        
        self.fig_t6.clear()
        
        # 1x2 layout: guide map and 1D slices
        axes = self.fig_t6.subplots(1, 2)
        
        v_mode = self.combo_t6_y.currentText()
        norm_meth = self.combo_t6_norm.currentText()
        max_x = self.spin_t5_xmax.value()
        max_y = self.spin_t5_ymax.value()
        
        # Map Guide Heatmap
        z_comp = self.apply_normalization(self.scan.ft_data, norm_meth)
        z_mag = np.abs(z_comp)
        
        im = axes[0].imshow(z_mag, cmap='jet', origin='lower', aspect='auto',
                            extent=[self.scan.freq_t.min(), self.scan.freq_t.max(), self.scan.freq_tau.min(), self.scan.freq_tau.max()],
                            interpolation='nearest')
        axes[0].set_xlim(0, max_x)
        axes[0].set_ylim(-max_y, max_y)
        self.format_subplot(axes[0], "Guide Map (Magnitude)", "ν_t (THz)", "ν_τ (THz)")
        
        # Draw all active lines on guide map & calculate slice values
        x_vals = self.scan.freq_t
        y_vals = self.scan.freq_tau
        
        # Build 2D interpolator
        # z_comp has shape (len(y_vals), len(x_vals))
        # RegularGridInterpolator expects coordinate arrays to be strictly sorted.
        interp_comp = RegularGridInterpolator((y_vals, x_vals), z_comp, bounds_error=False, fill_value=0.0)

        # Plot 1D slice profiles
        for line in self.cs_lines:
            # Guide line overlay
            if line['vert']:
                axes[0].axvline(x=line['c'], color=line['color'], linestyle='--', linewidth=1.5)
            else:
                x_pts = np.linspace(0, max_x, 100)
                y_pts = line['m'] * x_pts + line['b']
                axes[0].plot(x_pts, y_pts, color=line['color'], linestyle='--', linewidth=1.5)
                
            # Sample coordinates along the slice line
            if self.combo_t6_x.currentText().startswith("Probe Frequency"):
                # Probe freq is the horizontal axis (nu_t)
                nu_t_pts = np.linspace(0, max_x, 200)
                if line['vert']:
                    # For vertical lines, probe frequency is constant at x=c, so x-axis is excitation frequency!
                    # Skip or plot along excitation freq instead
                    continue
                else:
                    nu_tau_pts = line['m'] * nu_t_pts + line['b']
                    coords = np.column_stack((nu_tau_pts, nu_t_pts))
                    sampled_complex = interp_comp(coords)
                    
                    if v_mode == 'Amplitude': y_data = np.abs(sampled_complex)
                    elif v_mode == 'Real': y_data = np.real(sampled_complex)
                    elif v_mode == 'Imaginary': y_data = np.imag(sampled_complex)
                    else: y_data = np.angle(sampled_complex)
                    
                    axes[1].plot(nu_t_pts, y_data, color=line['color'], linewidth=2, label=line['name'])
            else:
                # Excitation frequency is the horizontal axis (nu_tau)
                nu_tau_pts = np.linspace(-max_y, max_y, 200)
                if line['vert']:
                    nu_t_pts = np.full_like(nu_tau_pts, line['c'])
                else:
                    # nu_tau = m * nu_t + b => nu_t = (nu_tau - b) / m
                    if abs(line['m']) < 1e-6: continue
                    nu_t_pts = (nu_tau_pts - line['b']) / line['m']
                    
                coords = np.column_stack((nu_tau_pts, nu_t_pts))
                sampled_complex = interp_comp(coords)
                
                if v_mode == 'Amplitude': y_data = np.abs(sampled_complex)
                elif v_mode == 'Real': y_data = np.real(sampled_complex)
                elif v_mode == 'Imaginary': y_data = np.imag(sampled_complex)
                else: y_data = np.angle(sampled_complex)
                
                axes[1].plot(nu_tau_pts, y_data, color=line['color'], linewidth=2, label=line['name'])

        axes[1].legend(fontsize=8, loc='best')
        self.format_subplot(axes[1], f"1D Cross Sections ({v_mode})", 
                            self.combo_t6_x.currentText(), f"{v_mode} (a.u.)")
        self.canvas_t6.draw()

    # ----------------------------------------------------
    # TAB 7: 2D GAUSSIAN FILTER
    # ----------------------------------------------------
    def apply_2d_gaussian_filter_tab(self):
        if self.scan is None or self.scan.ft_data is None:
            QMessageBox.warning(self, "No 2D FFT", "Please compute 2D FFT first in Tab 5.")
            return
            
        self.read_params_from_ui()
        
        try:
            # Apply Gaussian Filter
            filtered_df = apply_2d_gaussian_filter(
                self.scan, self.params['gauss_center_t'], self.params['gauss_center_tau'],
                self.params['gauss_fwhm_t'], self.params['gauss_fwhm_tau']
            )
            self.scan.filtered_df = filtered_df
            
            # Compute 1D FFT maps of filtered results
            w_type_backend = ('tukey', 0.5) if self.params['t7_fft_win'] == 'tukey (alpha=0.5)' else self.params['t7_fft_win']
            pad_p2 = int(self.params['t7_fft_pad'])
            
            t7_1d_amp_df, t7_1d_phase_df = do_fft_all_taus(filtered_df, window=w_type_backend, min_time=self.params['t7_fft_min_t'], max_time=self.params['t7_fft_max_t'], pad_power2=pad_p2)
            t7_1d_df = pd.concat([t7_1d_amp_df.iloc[:,0], t7_1d_amp_df.iloc[:,1:] * np.exp(-1J * t7_1d_phase_df.iloc[:,1:])], axis=1)
            self.scan.filtered_tf_df = t7_1d_df
            
            # Reference averages
            fft_B_win_amp, fft_B_win_phase = do_fft_all_taus(self.scan.B, window=w_type_backend, min_time=self.params['t7_fft_min_t'], max_time=self.params['t7_fft_max_t'], pad_power2=pad_p2)
            self.scan.fft_B_avg_t7 = pd.concat([fft_B_win_amp.iloc[:,0], fft_B_win_amp.iloc[:,1:] * np.exp(-1J * fft_B_win_phase.iloc[:,1:])], axis=1).drop(columns='freq').values.mean(axis=1)
            
            fft_A_win_amp, fft_A_win_phase = do_fft_all_taus(self.scan.A, window=w_type_backend, min_time=self.params['t7_fft_min_t'], max_time=self.params['t7_fft_max_t'], pad_power2=pad_p2)
            self.scan.fft_A_avg_t7 = pd.concat([fft_A_win_amp.iloc[:,0], fft_A_win_amp.iloc[:,1:] * np.exp(-1J * fft_A_win_phase.iloc[:,1:])], axis=1).drop(columns='freq').values.mean(axis=1)
            
            self.plot_gaussian_filter_results()
        except Exception as e:
            QMessageBox.critical(self, "Filter Error", f"Failed to apply Gaussian Filter:\n{str(e)}")

    def add_t7_slice(self):
        color_map = {
            "Cyan": "cyan", "Red": "red", "Blue": "blue", "Green": "green",
            "Magenta": "magenta", "Yellow": "yellow", "Orange": "orange", "Black": "black"
        }
        col = color_map[self.combo_t7_slice_color.currentText()]
        
        mode = self.combo_t7_slice_type.currentText()
        val = self.spin_t7_slice_val.value()
        
        if mode == "Constant tau":
            self.t7_cs_taus.append({'tau': val, 'color': col})
        else:
            self.t7_cs_vts.append({'vt': val, 'color': col})
            
        self.update_t7_slices_list()
        self.plot_gaussian_filter_results()

    def update_t7_slices_list(self):
        self.lst_t7_slices.clear()
        for s in self.t7_cs_taus:
            item = QListWidgetItem(f"Constant τ = {s['tau']:.2f} ps")
            item.setForeground(QColor(s['color'] if s['color'] != 'black' else '#0f172a'))
            self.lst_t7_slices.addItem(item)
        for s in self.t7_cs_vts:
            item = QListWidgetItem(f"Constant ν_t = {s['vt']:.2f} THz")
            item.setForeground(QColor(s['color'] if s['color'] != 'black' else '#0f172a'))
            self.lst_t7_slices.addItem(item)

    def remove_t7_slice(self):
        curr_row = self.lst_t7_slices.currentRow()
        if curr_row >= 0:
            num_taus = len(self.t7_cs_taus)
            if curr_row < num_taus:
                self.t7_cs_taus.pop(curr_row)
            else:
                self.t7_cs_vts.pop(curr_row - num_taus)
            self.update_t7_slices_list()
            self.plot_gaussian_filter_results()

    def plot_gaussian_filter_results(self):
        if self.scan is None or not hasattr(self.scan, 'filtered_df'):
            return
            
        self.fig_t7.clear()
        
        # Grid layout: 2x3 grid
        gs = gridspec.GridSpec(2, 3, figure=self.fig_t7)
        ax_ref = self.fig_t7.add_subplot(gs[0, 0])
        ax_filt2d = self.fig_t7.add_subplot(gs[0, 1])
        ax_cuts_freq = self.fig_t7.add_subplot(gs[0, 2]) # Top-right: constant tau slices
        
        ax_time = self.fig_t7.add_subplot(gs[1, 0])
        ax_tf = self.fig_t7.add_subplot(gs[1, 1])
        ax_cuts_time = self.fig_t7.add_subplot(gs[1, 2]) # Bottom-right: constant ν_t slices
        
        max_x = self.spin_t5_xmax.value()
        max_y = self.spin_t5_ymax.value()
        
        # 1. 2D FFT reference with circle FWHM
        ct = self.spin_t7_centt.value()
        ctau = self.spin_t7_centtau.value()
        fwhmt = self.spin_t7_fwhmt.value()
        fwhmtau = self.spin_t7_fwhmtau.value()
        
        z_ref = np.abs(self.scan.ft_data)
        ax_ref.imshow(z_ref, cmap='jet', origin='lower', aspect='auto',
                      extent=[self.scan.freq_t.min(), self.scan.freq_t.max(), self.scan.freq_tau.min(), self.scan.freq_tau.max()],
                      interpolation='nearest')
        ax_ref.set_xlim(0, max_x)
        ax_ref.set_ylim(-max_y, max_y)
        
        # Draw ellipse representing filter FWHM
        ellipse = plt.Circle((ct, ctau), radius=fwhmt/2.0, color='white', fill=False, linestyle='--', linewidth=1.5)
        ax_ref.add_patch(ellipse)
        self.format_subplot(ax_ref, "2D FFT Reference", "ν_t (THz)", "ν_τ (THz)")

        # 2. Filtered 2D FFT
        Freq_t, Freq_tau = np.meshgrid(self.scan.freq_t, self.scan.freq_tau)
        sigma_t = fwhmt / 2.35482 if fwhmt > 0 else 1e-10
        sigma_tau = fwhmtau / 2.35482 if fwhmtau > 0 else 1e-10
        G = np.exp(-0.5 * ((Freq_t - ct)**2 / sigma_t**2 + (Freq_tau - ctau)**2 / sigma_tau**2))
        G += np.exp(-0.5 * ((Freq_t + ct)**2 / sigma_t**2 + (Freq_tau + ctau)**2 / sigma_tau**2))
        z_filt2d = np.abs(self.scan.ft_data * G)
        
        ax_filt2d.imshow(z_filt2d, cmap='jet', origin='lower', aspect='auto',
                         extent=[self.scan.freq_t.min(), self.scan.freq_t.max(), self.scan.freq_tau.min(), self.scan.freq_tau.max()],
                         interpolation='nearest')
        ax_filt2d.set_xlim(0, max_x)
        ax_filt2d.set_ylim(-max_y, max_y)
        self.format_subplot(ax_filt2d, "Filtered 2D FFT", "ν_t (THz)", "")

        # 3. Bottom left: Filtered Time-Time Map
        tt_max = np.max(np.abs(self.scan.filtered_df.drop(columns='time').values))
        self.draw_2d_heatmap(ax_time, self.scan.filtered_df, "Filtered Time-Time Map", tt_max, xl="t (ps)", yl="τ (ps)")

        # 4. Bottom Middle: Filtered Time-Freq Map
        z_tf = self.scan.filtered_tf_df.drop(columns='freq').values.T
        norm_mode = self.combo_t7_norm.currentText()
        if norm_mode != 'None':
            avg_fft = getattr(self.scan, f'fft_{norm_mode}_avg_t7', None)
            if avg_fft is not None:
                conj = np.conj(avg_fft)[np.newaxis, :]
                mag_sq = (np.abs(avg_fft)**2)[np.newaxis, :]
                mag_sq[mag_sq == 0] = 1e-12
                z_tf = 2 * (z_tf * conj) / mag_sq
                
        v_mode = self.combo_t7_vtoplot.currentText()
        if v_mode == 'Amplitude': z_tf_plot = np.abs(z_tf)
        elif v_mode == 'Real': z_tf_plot = np.real(z_tf)
        elif v_mode == 'Imaginary': z_tf_plot = np.imag(z_tf)
        else: z_tf_plot = np.angle(z_tf)
        
        freqs_t7 = self.scan.filtered_tf_df['freq'].values
        taus_t7 = self.scan.filtered_tf_df.columns[1:].astype(float)
        tau_min, tau_max = self.safe_heatmap_limits(taus_t7)
        
        cmap_tf = 'bwr' if v_mode in ['Real', 'Imaginary'] else 'jet'
        tf_max = np.nanmax(np.abs(z_tf_plot))
        
        ax_tf.imshow(z_tf_plot, cmap=cmap_tf, origin='lower', aspect='auto',
                     vmin=-tf_max if v_mode in ['Real', 'Imaginary'] else 0.0, vmax=tf_max,
                     extent=[freqs_t7.min(), freqs_t7.max(), tau_min, tau_max],
                     interpolation='nearest')
        ax_tf.set_xlim(0, max_x)
        ax_tf.set_ylim(tau_min, tau_max)
        
        # Draw slice boundaries overlays
        for s in self.t7_cs_taus:
            ax_tf.axhline(y=s['tau'], color=s['color'], linestyle='--', linewidth=1.2)
        for s in self.t7_cs_vts:
            ax_tf.axvline(x=s['vt'], color=s['color'], linestyle='--', linewidth=1.2)
            
        self.format_subplot(ax_tf, "Filtered Time-Freq Map", "ν_t (THz)", "")

        # 5. Top Right: Constant Time Delay slices (constant tau)
        for s in self.t7_cs_taus:
            idx_tau = np.argmin(np.abs(taus_t7 - s['tau']))
            slice_data = z_tf_plot[idx_tau, :]
            ax_cuts_freq.plot(freqs_t7, slice_data, color=s['color'], linewidth=2, label=f"τ = {s['tau']:.2f} ps")
            
        if self.t7_cs_taus:
            ax_cuts_freq.legend(fontsize=8, loc='best')
        ax_cuts_freq.set_xlim(0, max_x)
        self.format_subplot(ax_cuts_freq, "Constant Time Delay Slices", "Probe Frequency (THz)", "Amplitude (a.u.)")

        # 6. Bottom Right: Constant Frequency slices (constant ν_t)
        for s in self.t7_cs_vts:
            idx_vt = np.argmin(np.abs(freqs_t7 - s['vt']))
            slice_data = z_tf_plot[:, idx_vt]
            ax_cuts_time.plot(taus_t7, slice_data, color=s['color'], linewidth=2, label=f"ν_t = {s['vt']:.2f} THz")
            
        if self.t7_cs_vts:
            ax_cuts_time.legend(fontsize=8, loc='best')
        ax_cuts_time.set_xlim(tau_min, tau_max)
        self.format_subplot(ax_cuts_time, "Constant Frequency Slices", "Excitation Delay τ (ps)", "Amplitude (a.u.)")

        self.canvas_t7.draw()

    # ----------------------------------------------------
    # TAB 8: FFT EXPLORER
    # ----------------------------------------------------
    def get_interactions_points(self, chi_id, nuA, nuB, label, color):
        # Implementation of streamlit mapping
        mapping = {
            "chi2": [(1, 1), (1, -1)],
            "chi3": [(2, 1), (2, -1), (1, 2), (1, -2), (1, 0), (0, 1)],
            "chi4": [(3, 1), (3, -1), (2, 2), (2, -2), (2, 0), (0, 2), (1, 2), (1, -1), (0, 0)],
            "chi5": [(4, 1), (4, -1), (3, 2), (3, -2), (2, 3), (2, -3), (2, 1), (2, -1), (1, 0), (0, 1)],
            "chi7": [(6, 1), (6, -1), (5, 2), (5, -2), (4, 3), (4, -3), (3, 4), (3, -4), (2, 5), (2, -5), (1, 6), (1, -6)]
        }
        self_mapping = {
            "chi2": [(2, 0), (0, 2), (0, 0)],
            "chi3": [(3, 0), (0, 3)],
            "chi4": [(4, 0), (0, 4)],
            "chi5": [(5, 0), (0, 5), (3, 0), (0, 3)]
        }
        pairs = mapping.get(chi_id, [])
        self_pairs = self_mapping.get(chi_id, [])
        
        pts = []
        for cA, cB in pairs + self_pairs:
            marker = 'o' if (cA, cB) in self_pairs else 'x'
            x = cA * nuA + cB * nuB
            y = cA * nuA
            if x < 0:
                x = -x
                y = -y
            pts.append({'x': x, 'y': y, 'color': color, 'marker': marker, 'label': label})
        return pts

    def plot_fft_explorer(self):
        if self.scan is None or self.scan.ft_data is None:
            return
            
        self.fig_t8.clear()
        axes = self.fig_t8.subplots(1, 2)
        
        v_mode = self.combo_t8_val.currentText()
        log_scale = self.chk_t8_log.isChecked()
        cmap = self.combo_t8_cmap.currentText()
        max_x = self.spin_t8_xmax.value()
        max_y = self.spin_t5_ymax.value()

        # Left plot: 2D FFT explorer guide
        z_comp = self.scan.ft_data
        if v_mode == 'Amplitude': z_2d = np.abs(z_comp)
        elif v_mode == 'Real': z_2d = np.real(z_comp)
        elif v_mode == 'Imaginary': z_2d = np.imag(z_comp)
        else: z_2d = np.angle(z_comp)
        
        if log_scale and v_mode != 'Phase':
            z_2d = np.log10(np.clip(z_2d, 1e-10, None))
            
        im = axes[0].imshow(z_2d, cmap=cmap, origin='lower', aspect='auto',
                            extent=[self.scan.freq_t.min(), self.scan.freq_t.max(), self.scan.freq_tau.min(), self.scan.freq_tau.max()],
                            interpolation='nearest')
        axes[0].set_xlim(0, max_x)
        axes[0].set_ylim(-max_y, max_y)
        
        # Calculate overlays
        nuA = self.spin_t8_nua.value()
        nuB = self.spin_t8_nub.value()
        
        active_orders = []
        if self.chk_chi2.isChecked(): active_orders.append(("chi2", "χ⁽²⁾", "#2563eb"))
        if self.chk_chi3.isChecked(): active_orders.append(("chi3", "χ⁽³⁾", "#ea580c"))
        if self.chk_chi4.isChecked(): active_orders.append(("chi4", "χ⁽⁴⁾", "#16a34a"))
        if self.chk_chi5.isChecked(): active_orders.append(("chi5", "χ⁽⁵⁾", "#9333ea"))
        if self.chk_chi7.isChecked(): active_orders.append(("chi7", "χ⁽⁷⁾", "#dc2626"))
        
        for ord_id, label, color in active_orders:
            pts = self.get_interactions_points(ord_id, nuA, nuB, label, color)
            xs = [p['x'] for p in pts]
            ys = [p['y'] for p in pts]
            markers = [p['marker'] for p in pts]
            
            # Plot coordinates
            for px, py, pm in zip(xs, ys, markers):
                axes[0].plot(px, py, color=color, marker=pm, markersize=8, markeredgecolor='white', label=label)
                
        # Unique legend entries
        handles, labels = axes[0].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            axes[0].legend(by_label.values(), by_label.keys(), fontsize=8, loc='best')
            
        self.format_subplot(axes[0], "2D FFT Explorer Map", "ν_t (THz)", "ν_τ (THz)")

        # Right plot: Linear FFT at tau ~ 0
        try:
            taus = self.scan.A.columns[1:].astype(float)
            tau0_idx = np.argmin(np.abs(taus - 0.0))
            col_match = self.scan.A.columns[tau0_idx + 1]
            
            w_type = self.combo_t3_win.currentText()
            w_type_backend = ('tukey', 0.5) if w_type == 'tukey (alpha=0.5)' else w_type
            
            data_B_arr = np.array([self.scan.B['time'].values, self.scan.B[col_match].values])
            data_A_arr = np.array([self.scan.A['time'].values, self.scan.A[col_match].values])
            
            fft_B_arr = do_fft(data_B_arr, window=w_type_backend, min_time=self.spin_t3_min_t.value(), max_time=self.spin_t3_max_t.value(), pad_power2=self.spin_t3_pad.value())
            fft_A_arr = do_fft(data_A_arr, window=w_type_backend, min_time=self.spin_t3_min_t.value(), max_time=self.spin_t3_max_t.value(), pad_power2=self.spin_t3_pad.value())
            
            axes[1].plot(fft_B_arr[0], fft_B_arr[1], 'b-', label='B-Pulse FFT')
            axes[1].plot(fft_A_arr[0], fft_A_arr[1], 'r-', label='A-Pulse FFT')
            
            axes[1].axvline(x=nuA, color='red', linestyle='--', linewidth=1.2, label='nuA')
            axes[1].axvline(x=nuB, color='blue', linestyle='--', linewidth=1.2, label='nuB')
            axes[1].set_xlim(0, max_x)
            axes[1].legend(fontsize=8, loc='best')
            self.format_subplot(axes[1], "Linear FFT (tau ~ 0)", "Frequency (THz)", "Amplitude (a.u.)")
        except Exception as e:
            axes[1].text(0.1, 0.5, f"Calculation Failed:\n{str(e)}", color='red')
            self.format_subplot(axes[1], "Linear FFT (tau ~ 0)", "", "")

        self.canvas_t8.draw()

    # ----------------------------------------------------
    # TAB 9: GENERATE PDF REPORT
    # ----------------------------------------------------
    def generate_pdf_report(self):
        if self.scan is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset first.")
            return
            
        out_filename = self.edit_pdf_filename.text().strip()
        if not out_filename:
            out_filename = "Summary_Report.pdf"
            
        try:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            # Title Page
            pdf.add_page()
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(200, 10, txt="2D THZ SPECTROSCOPY ANALYSIS REPORT", ln=True, align='C')
            pdf.set_font("Arial", size=12)
            pdf.cell(200, 10, txt=f"Dataset: {os.path.basename(self.base_name)}", ln=True, align='C')
            pdf.cell(200, 10, txt=f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
            pdf.ln(10)
            
            # Metadata
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(200, 10, txt="Dataset Metadata Parameters:", ln=True)
            pdf.set_font("Arial", size=9)
            for k, v in self.scan.metadata.items():
                pdf.cell(200, 5, txt=f"{k}: {v}", ln=True)
            pdf.ln(10)
            
            def add_fig_to_pdf(fig, title_txt):
                tmp_img = f"tmp_pdf_export_{np.random.randint(100000)}.png"
                fig.savefig(tmp_img, dpi=150)
                pdf.add_page()
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(200, 8, txt=title_txt, ln=True, align='C')
                pdf.image(tmp_img, x=10, y=25, w=190)
                os.remove(tmp_img)

            # Export selected canvases
            if self.chk_pdf_t1.isChecked():
                add_fig_to_pdf(self.fig_t1, "Tab 1: 2x2 Grid (Time-Time Maps)")
            if self.chk_pdf_t3.isChecked():
                add_fig_to_pdf(self.fig_t3_tds, "Tab 3: Individual TDS Channels (2x2 Grid)")
                if self.ref_base_name:
                    add_fig_to_pdf(self.fig_t3_trans, "Tab 3: Transmission / Reflection Spectra")
                    add_fig_to_pdf(self.fig_t3_opt, "Tab 3: Extracted Optical Constants")
            if self.chk_pdf_t4.isChecked():
                add_fig_to_pdf(self.fig_t4, "Tab 4: Windowed Nonlinear (Time-Time)")
            if self.chk_pdf_t5_map.isChecked():
                # Re-generate 2D FFT figures if needed
                add_fig_to_pdf(self.fig_t5, "Tab 5: 2D FFT Heatmap and Projections")
            if self.chk_pdf_t6.isChecked() and self.cs_lines:
                add_fig_to_pdf(self.fig_t6, "Tab 6: Cross Sections along Guide Lines")
            if self.chk_pdf_t7.isChecked() and hasattr(self.scan, 'filtered_df'):
                add_fig_to_pdf(self.fig_t7, "Tab 7: Filtered Maps and Cuts")
            if self.chk_pdf_t8.isChecked():
                add_fig_to_pdf(self.fig_t8, "Tab 8: FFT Explorer Pathways")
                
            pdf.output(out_filename)
            QMessageBox.information(self, "Success", f"PDF summary report successfully written to:\n{out_filename}")
        except Exception as e:
            QMessageBox.critical(self, "PDF Error", f"Failed to compile PDF summary:\n{str(e)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Force global light mode palette (forces white backgrounds and dark text on macOS dark mode)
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
    
    # Set global application icon if it exists
    icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
        
    window = Analysis2DGUI()
    window.show()
    sys.exit(app.exec())
