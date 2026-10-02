import sys
import os
os.environ["QT_API"] = "pyside6"

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGroupBox, QFormLayout, QLabel, QLineEdit, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QMessageBox, QTabWidget, QSplitter,
    QTableWidget, QTableWidgetItem, QCheckBox, QComboBox, QRadioButton,
    QScrollArea, QFrame, QHeaderView, QListWidget, QListWidgetItem, QSizePolicy, QProgressDialog, QAbstractItemView
)
from PySide6.QtGui import QPalette, QColor, QIcon
from PySide6.QtCore import Qt, Slot, QObject, QEvent

import re
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# --- DYNAMIC PATH RESOLUTION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from mcgillthz.twodim_analysis import THzExp, run_2d_calibration
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

# --- CLASS REPRESENTATION FOR AVERAGED SCANS ---
class AveragedScan:
    def __init__(self, a, b, ab, meta):
        self.A = a
        self.B = b
        self.AB = ab
        self.NL = ab.drop(columns='time') - a.drop(columns='time').values - b.drop(columns='time').values
        self.NL.insert(0, 'time', a['time'].values)
        self.metadata = meta

    def apply_calibration(self, calib_file):
        if not calib_file:
            return
        calibration = np.genfromtxt(calib_file, skip_header=1)
        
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

# --- HELPER UTILITIES ---
def get_root_name(base_path):
    base_name = os.path.basename(base_path)
    match = re.match(r"(.*)_\d+$", base_name)
    if match:
        return os.path.join(os.path.dirname(base_path), match.group(1))
    return base_path

def extract_basenames(file_paths):
    basenames = set()
    for p in file_paths:
        base = p.replace('_AB.csv', '').replace('_A.csv', '').replace('_B.csv', '').replace('_NL.csv', '')
        basenames.add(base)
    return sorted(list(basenames))


class KeyPressFilter(QObject):
    def __init__(self, parent_gui):
        super().__init__()
        self.gui = parent_gui

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress:
            key = event.key()
            focused = QApplication.focusWidget()
            if isinstance(focused, (QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox)):
                return False

            if key == Qt.Key_L:
                self.gui.toggle_current_lock()
                return True
            elif key == Qt.Key_N:
                self.gui.toggle_current_noisy()
                return True
            elif key == Qt.Key_W:
                self.gui.move_dataset_selection(-1)
                return True
            elif key == Qt.Key_S:
                self.gui.move_dataset_selection(1)
                return True
            elif key == Qt.Key_Return or key == Qt.Key_Enter:
                self.gui.toggle_selected_flip()
                return True
            elif key == Qt.Key_Up:
                if self.gui.list_flips.count() > 0:
                    curr_row = self.gui.list_flips.currentRow()
                    if curr_row < 0:
                        curr_row = self.gui.list_flips.count()
                    new_row = max(0, curr_row - 1)
                    self.gui.list_flips.setCurrentRow(new_row)
                    return True
            elif key == Qt.Key_Down:
                if self.gui.list_flips.count() > 0:
                    curr_row = self.gui.list_flips.currentRow()
                    if curr_row < 0:
                        curr_row = -1
                    new_row = min(self.gui.list_flips.count() - 1, curr_row + 1)
                    self.gui.list_flips.setCurrentRow(new_row)
                    return True
        return False


class AverageGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        
        # Install global key event filter
        self.key_filter = KeyPressFilter(self)
        QApplication.instance().installEventFilter(self.key_filter)
        
        self.setWindowTitle("2D THz Spectroscopy Batch Correction & Averaging")
        self.resize(1300, 900)
        
        # State storage
        self.datasets = {}
        self.dataset_list = []
        self.current_base_path = None
        self.averaged_scans = {}
        self.merge_calib = ""
        self.merged_output = None

        # Load Custom Window Icon
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # Force a light mode palette on the window and all child widgets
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
        self.setPalette(light_palette)

        # Setup Status Bar for real-time hover coordinate and value readout
        self.statusBar().setStyleSheet("color: #475569; font-size: 11px; font-weight: bold; background-color: #f1f5f9; border-top: 1px solid #cbd5e1;")
        self.statusBar().showMessage("Ready")

        # Set Fusion style + Slate-Light QSS
        QApplication.instance().setStyleSheet("""
            QMainWindow, QDialog, QMessageBox {
                background-color: #f8fafc;
                color: #0f172a;
                font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
            }
            QDialog QLabel, QMessageBox QLabel {
                color: #0f172a;
            }
            QGroupBox {
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                margin-top: 14px;
                padding-top: 14px;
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
            QLineEdit, QComboBox {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 6px;
                color: #0f172a;
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #2563eb;
            }
            QTabWidget::pane {
                border: 1px solid #cbd5e1;
                background-color: #ffffff;
                border-radius: 8px;
            }
            QTabBar::tab {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-bottom-color: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 16px;
                color: #475569;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #ffffff;
                border-bottom-color: #ffffff;
                color: #0f172a;
            }
            QPushButton {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 8px 16px;
                color: #0f172a;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e2e8f0;
            }
            QPushButton:pressed {
                background-color: #cbd5e1;
            }
            QPushButton#btn_run {
                background-color: #2563eb;
                border: 1px solid #3b82f6;
                color: #ffffff;
            }
            QPushButton#btn_run:hover {
                background-color: #1d4ed8;
            }
            QPushButton#btn_save {
                background-color: #16a34a;
                border: 1px solid #22c55e;
                color: #ffffff;
            }
            QPushButton#btn_save:hover {
                background-color: #15803d;
            }
            QPushButton:disabled {
                background-color: #f8fafc;
                border: 1px solid #e2e8f0;
                color: #94a3b8;
            }
            QTableWidget, QListWidget {
                background-color: #ffffff;
                color: #0f172a;
            }
            QTableWidget {
                gridline-color: #cbd5e1;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
            }
            QHeaderView::section {
                background-color: #f1f5f9;
                color: #475569;
                padding: 4px;
                border: 1px solid #cbd5e1;
                font-weight: bold;
            }
            QTableWidget QTableCornerButton::section {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
            }
            QListWidget {
                border: 1px solid #cbd5e1;
                border-radius: 4px;
            }
            QWidget#sidebar, QWidget#tab_correction, QWidget#tab_averaging, QWidget#tab_merging, QWidget#adjust_content, QWidget#avg_content {
                background-color: #f8fafc;
                color: #0f172a;
            }
            QCheckBox, QRadioButton {
                color: #0f172a;
                background-color: transparent;
            }
            QScrollArea {
                background-color: transparent;
                border: none;
            }
            QToolBar, NavigationToolbar {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 2px;
            }
            QToolButton {
                background-color: transparent;
                border: none;
                border-radius: 3px;
                padding: 4px;
                color: #0f172a;
            }
            QToolButton:hover {
                background-color: #e2e8f0;
            }
            QToolButton:pressed {
                background-color: #cbd5e1;
            }
        """)

        self.setup_ui()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(8)

        # ----------------------------------------------------
        # SIDEBAR (LEFT) CONTROL PANEL
        # ----------------------------------------------------
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(280)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(12)

        # Title
        sidebar_title = QLabel("Batch Controller")
        sidebar_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #0f172a;")
        sidebar_layout.addWidget(sidebar_title)

        # 1. Data loading Group
        load_group = QGroupBox("1. Data Loading")
        load_layout = QVBoxLayout(load_group)
        self.btn_load = QPushButton("📁 Browse and Load Data")
        self.btn_load.setObjectName("btn_run")
        self.btn_load.clicked.connect(self.load_data)
        load_layout.addWidget(self.btn_load)
        sidebar_layout.addWidget(load_group)

        # 2. Global Plot Limits Group
        limits_group = QGroupBox("2. Global Plot Limits")
        limits_layout = QFormLayout(limits_group)
        
        self.spin_vmax_linear = QDoubleSpinBox()
        self.spin_vmax_linear.setRange(0.0001, 100.0)
        self.spin_vmax_linear.setValue(3.0000)
        self.spin_vmax_linear.setDecimals(4)
        self.spin_vmax_linear.setSingleStep(0.01)
        self.spin_vmax_linear.valueChanged.connect(self.trigger_replots)

        self.spin_vmax_nl = QDoubleSpinBox()
        self.spin_vmax_nl.setRange(0.0001, 100.0)
        self.spin_vmax_nl.setValue(0.0500)
        self.spin_vmax_nl.setDecimals(4)
        self.spin_vmax_nl.setSingleStep(0.001)
        self.spin_vmax_nl.valueChanged.connect(self.trigger_replots)

        limits_layout.addRow(QLabel("vmax (A/B/AB):"), self.spin_vmax_linear)
        limits_layout.addRow(QLabel("vmax (Nonlinear):"), self.spin_vmax_nl)
        sidebar_layout.addWidget(limits_group)

        # 3. Dataset Selection Table
        self.select_group = QGroupBox("3. Dataset Selection")
        select_layout = QVBoxLayout(self.select_group)

        # Table showing name, checkbox N (noisy), checkbox L (locked/cleared)
        self.table_datasets = QTableWidget()
        self.table_datasets.setColumnCount(3)
        self.table_datasets.setHorizontalHeaderLabels(["Dataset Name", "Noisy", "Lock"])
        self.table_datasets.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table_datasets.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_datasets.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table_datasets.setTextElideMode(Qt.ElideNone)
        self.table_datasets.cellClicked.connect(self.on_table_cell_clicked)
        select_layout.addWidget(self.table_datasets)
        
        sidebar_layout.addWidget(self.select_group)
        
        # 4. GUI Guide & Shortcuts Info Panel
        help_group = QGroupBox("4. GUI Guide & Help")
        help_layout = QVBoxLayout(help_group)
        help_layout.setContentsMargins(10, 10, 10, 10)
        help_layout.setSpacing(6)
        
        guide_text = QLabel(
            "<b>Keyboard Shortcuts:</b><br>"
            "• <b>W / S</b>: Select Previous / Next scan<br>"
            "• <b>L</b>: Toggle Lock (cleared) state<br>"
            "• <b>N</b>: Toggle Noisy scan flag<br>"
            "• <b>Up / Down</b>: Scroll potential flips list<br>"
            "• <b>Enter</b>: Toggle selected flip check state<br><br>"
            "<b>Parameter Meanings:</b><br>"
            "• <b>Min Correlation:</b> Pearson shape threshold (-1 to 1). Traces below are flagged. Turn all the way down for <b>Bypassed</b>.<br>"
            "• <b>Amp Tolerance:</b> Allowed peak amplitude deviation from median reference. Higher = more tolerant.<br>"
            "• <b>Window (N):</b> Size of computation window centered at peak. N=1 checks peak values directly.<br>"
            "• <b>Check Sign Flip:</b> Flags traces where peak amplitude has inverted sign relative to reference."
        )
        guide_text.setWordWrap(True)
        guide_text.setStyleSheet("font-size: 10px; color: #475569; line-height: 1.3;")
        help_layout.addWidget(guide_text)
        sidebar_layout.addWidget(help_group)
        
        main_layout.addWidget(sidebar)

        # Apply QPalette styling to spinboxes
        spin_palette = QPalette()
        spin_palette.setColor(QPalette.Base, QColor('#ffffff'))
        spin_palette.setColor(QPalette.Text, QColor('#0f172a'))
        spin_palette.setColor(QPalette.Window, QColor('#f8fafc'))
        spin_palette.setColor(QPalette.WindowText, QColor('#0f172a'))
        spin_palette.setColor(QPalette.Button, QColor('#f1f5f9'))
        spin_palette.setColor(QPalette.ButtonText, QColor('#0f172a'))
        self.spin_vmax_linear.setPalette(spin_palette)
        self.spin_vmax_nl.setPalette(spin_palette)

        # ----------------------------------------------------
        # MAIN TAB AREA
        # ----------------------------------------------------
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, stretch=1)

        self.setup_tab_correction()
        self.setup_tab_averaging()
        self.setup_tab_merging()

        self.update_ui_state()

    # --- TAB 1: PHASE FLIP CORRECTION ---
    def setup_tab_correction(self):
        tab = QWidget()
        tab.setObjectName("tab_correction")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Batch Auto-Correction Group
        batch_group = QGroupBox("Batch Auto-Correction Controls")
        batch_layout = QHBoxLayout(batch_group)
        batch_layout.setSpacing(15)

        self.spin_batch_thresh = QDoubleSpinBox()
        self.spin_batch_thresh.setRange(-1.01, 1.00)
        self.spin_batch_thresh.setValue(0.50)
        self.spin_batch_thresh.setSingleStep(0.05)
        self.spin_batch_thresh.setSpecialValueText("Bypassed")
        
        self.spin_batch_amp = QDoubleSpinBox()
        self.spin_batch_amp.setRange(0.01, 10.0)
        self.spin_batch_amp.setValue(0.5)
        self.spin_batch_amp.setSingleStep(0.1)

        self.spin_batch_N = QSpinBox()
        self.spin_batch_N.setRange(1, 500)
        self.spin_batch_N.setValue(50)
        self.spin_batch_N.setSingleStep(5)

        # QPalette application
        spin_palette = QPalette()
        spin_palette.setColor(QPalette.Base, QColor('#ffffff'))
        spin_palette.setColor(QPalette.Text, QColor('#0f172a'))
        spin_palette.setColor(QPalette.Window, QColor('#f8fafc'))
        spin_palette.setColor(QPalette.WindowText, QColor('#0f172a'))
        spin_palette.setColor(QPalette.Button, QColor('#f1f5f9'))
        spin_palette.setColor(QPalette.ButtonText, QColor('#0f172a'))
        self.spin_batch_thresh.setPalette(spin_palette)
        self.spin_batch_amp.setPalette(spin_palette)
        self.spin_batch_N.setPalette(spin_palette)

        self.chk_batch_sign = QCheckBox("Check Sign Flip")
        self.chk_batch_sign.setChecked(True)
        self.chk_batch_sign.setStyleSheet("font-weight: bold; color: #0f172a;")

        batch_layout.addWidget(QLabel("Min Correlation:"))
        batch_layout.addWidget(self.spin_batch_thresh)
        batch_layout.addWidget(QLabel("Amp Tolerance:"))
        batch_layout.addWidget(self.spin_batch_amp)
        batch_layout.addWidget(QLabel("Window (N):"))
        batch_layout.addWidget(self.spin_batch_N)
        batch_layout.addWidget(self.chk_batch_sign)

        self.btn_autocorrect_all = QPushButton("⚡ Auto-Correct All")
        self.btn_autocorrect_all.setObjectName("btn_run")
        self.btn_autocorrect_all.clicked.connect(self.autocorrect_all_datasets)
        batch_layout.addWidget(self.btn_autocorrect_all)
        layout.addWidget(batch_group)

        # Splitter for Plot Canvases (Original vs Corrected)
        self.split_canvases = QSplitter(Qt.Horizontal)
        
        # Left Canvas Group (Original)
        left_group = QGroupBox("Original Uncorrected Scan")
        left_layout = QVBoxLayout(left_group)
        self.fig_original = Figure(tight_layout=True)
        self.canvas_original = FigureCanvas(self.fig_original)
        self.fig_original.patch.set_facecolor('#f8fafc')
        self.toolbar_original = NavigationToolbar(self.canvas_original, self)
        left_layout.addWidget(self.toolbar_original)
        left_layout.addWidget(self.canvas_original)
        self.split_canvases.addWidget(left_group)

        # Right Canvas Group (Corrected)
        right_group = QGroupBox("Final Corrected Scan")
        right_layout = QVBoxLayout(right_group)
        self.fig_corrected = Figure(tight_layout=True)
        self.canvas_corrected = FigureCanvas(self.fig_corrected)
        self.fig_corrected.patch.set_facecolor('#f8fafc')
        self.toolbar_corrected = NavigationToolbar(self.canvas_corrected, self)
        right_layout.addWidget(self.toolbar_corrected)
        right_layout.addWidget(self.canvas_corrected)
        self.split_canvases.addWidget(right_group)
        
        # Connect hover motion events for status bar coordinate readout
        self.canvas_original.mpl_connect('motion_notify_event', self.on_plot_hover)
        self.canvas_corrected.mpl_connect('motion_notify_event', self.on_plot_hover)
        
        layout.addWidget(self.split_canvases, stretch=1)

        # Single Dataset Adjustments Panel (No scrolling, height 170px)
        self.adjust_panel = QWidget()
        self.adjust_panel.setFixedHeight(170)
        
        adjust_layout = QHBoxLayout(self.adjust_panel)
        adjust_layout.setContentsMargins(0, 0, 0, 0)
        adjust_layout.setSpacing(15)

        # Expander 1: Re-evaluate
        self.reeval_group = QGroupBox("⚙️ Re-evaluate Active Dataset")
        reeval_main_layout = QHBoxLayout(self.reeval_group)
        reeval_main_layout.setContentsMargins(8, 8, 8, 8)
        reeval_main_layout.setSpacing(8)
        
        reeval_form = QFormLayout()
        reeval_form.setSpacing(4)
        reeval_form.setContentsMargins(0, 0, 0, 0)
        
        self.spin_reeval_thresh = QDoubleSpinBox()
        self.spin_reeval_thresh.setRange(-1.01, 1.00)
        self.spin_reeval_thresh.setValue(0.50)
        self.spin_reeval_thresh.setPalette(spin_palette)
        self.spin_reeval_thresh.setSpecialValueText("Bypassed")

        self.spin_reeval_amp = QDoubleSpinBox()
        self.spin_reeval_amp.setRange(0.01, 10.0)
        self.spin_reeval_amp.setValue(0.5)
        self.spin_reeval_amp.setPalette(spin_palette)

        self.spin_reeval_N = QSpinBox()
        self.spin_reeval_N.setRange(1, 500)
        self.spin_reeval_N.setValue(50)
        self.spin_reeval_N.setPalette(spin_palette)

        self.btn_redetect = QPushButton("Re-detect\nFlips")
        self.btn_redetect.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.btn_redetect.clicked.connect(self.redetect_active_dataset_flips)

        self.chk_reeval_sign = QCheckBox("Check Sign Flip")
        self.chk_reeval_sign.setChecked(True)
        self.chk_reeval_sign.setStyleSheet("font-weight: bold; color: #0f172a;")

        reeval_form.addRow("Correlation Thresh:", self.spin_reeval_thresh)
        reeval_form.addRow("Amp Tolerance:", self.spin_reeval_amp)
        reeval_form.addRow("Window (N):", self.spin_reeval_N)
        reeval_form.addRow("", self.chk_reeval_sign)
        
        reeval_main_layout.addLayout(reeval_form, stretch=1)
        reeval_main_layout.addWidget(self.btn_redetect)
        
        adjust_layout.addWidget(self.reeval_group)

        # Found Flips Box
        self.flips_group = QGroupBox("Potential Flips Found")
        flips_main_layout = QHBoxLayout(self.flips_group)
        flips_main_layout.setContentsMargins(8, 8, 8, 8)
        flips_main_layout.setSpacing(8)
        
        self.list_flips = QListWidget()
        flips_main_layout.addWidget(self.list_flips, stretch=1)
        
        self.btn_apply_flips = QPushButton("🚀 Correct\nSelected Flips")
        self.btn_apply_flips.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.btn_apply_flips.clicked.connect(self.apply_approved_flips)
        flips_main_layout.addWidget(self.btn_apply_flips)
        
        adjust_layout.addWidget(self.flips_group)

        # Expander 2: Force Manual
        self.manual_group = QGroupBox("➕ Force Manual Correction")
        manual_main_layout = QHBoxLayout(self.manual_group)
        manual_main_layout.setContentsMargins(8, 8, 8, 8)
        manual_main_layout.setSpacing(8)

        manual_form = QFormLayout()
        manual_form.setSpacing(4)
        manual_form.setContentsMargins(0, 0, 0, 0)

        self.combo_man_tau = QComboBox()
        
        self.combo_man_method = QComboBox()
        self.combo_man_method.addItems(["1 - Average Adjacent", "2 - Analytical Math"])

        self.combo_man_type = QComboBox()
        self.combo_man_type.addItems(["both", "A", "B"])

        self.btn_force_apply = QPushButton("Apply Force\nCorrection")
        self.btn_force_apply.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.btn_force_apply.clicked.connect(self.force_manual_flip)

        manual_form.addRow("Delay \u03c4 (ps):", self.combo_man_tau)
        manual_form.addRow("Method:", self.combo_man_method)
        manual_form.addRow("Flip Type:", self.combo_man_type)

        manual_main_layout.addLayout(manual_form, stretch=1)
        manual_main_layout.addWidget(self.btn_force_apply)

        adjust_layout.addWidget(self.manual_group)

        layout.addWidget(self.adjust_panel)

        self.tabs.addTab(tab, "Phase Flip Correction")

    # --- TAB 2: AVERAGING ---
    def setup_tab_averaging(self):
        tab = QWidget()
        tab.setObjectName("tab_averaging")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        
        # Scrollable area showing all root scan groups
        self.avg_scroll = QScrollArea()
        self.avg_scroll.setWidgetResizable(True)
        self.avg_scroll.setFrameShape(QFrame.NoFrame)
        
        self.avg_content = QWidget()
        self.avg_content.setObjectName("avg_content")
        self.avg_content_layout = QVBoxLayout(self.avg_content)
        self.avg_content_layout.setContentsMargins(0, 0, 0, 0)
        self.avg_content_layout.setSpacing(15)
        self.avg_content_layout.addStretch()
        
        self.avg_scroll.setWidget(self.avg_content)
        layout.addWidget(self.avg_scroll)

        self.tabs.addTab(tab, "Average Scans")

    # --- TAB 3: MERGING ---
    def setup_tab_merging(self):
        tab = QWidget()
        tab.setObjectName("tab_merging")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Settings Group
        settings_group = QGroupBox("Scan Merging Settings")
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setSpacing(10)

        # Source Radio buttons
        source_layout = QHBoxLayout()
        source_layout.addWidget(QLabel("Source of Scans:"))
        self.radio_mem = QRadioButton("Averaged Scans (Memory)")
        self.radio_mem.setChecked(True)
        self.radio_mem.toggled.connect(self.populate_merge_selectors)
        self.radio_all = QRadioButton("All Loaded Datasets")
        self.radio_all.toggled.connect(self.populate_merge_selectors)
        source_layout.addWidget(self.radio_mem)
        source_layout.addWidget(self.radio_all)
        source_layout.addStretch()
        settings_layout.addLayout(source_layout)

        # Scan selectors
        selectors_layout = QVBoxLayout()
        selectors_layout.addWidget(QLabel("Select Scans to Merge (2 or more):"))
        self.list_merge_scans = QListWidget()
        self.list_merge_scans.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_merge_scans.setMaximumHeight(100)
        self.list_merge_scans.itemSelectionChanged.connect(self.on_merge_selection_changed)
        selectors_layout.addWidget(self.list_merge_scans)
        settings_layout.addLayout(selectors_layout)

        # Calibration
        calib_layout = QHBoxLayout()
        self.edit_merge_calib = QLineEdit()
        self.edit_merge_calib.setPlaceholderText("Path to calibration file...")
        btn_browse_calib = QPushButton("📁 Browse Calibration")
        btn_browse_calib.clicked.connect(self.browse_merge_calibration)
        calib_layout.addWidget(QLabel("Calibration File:"))
        calib_layout.addWidget(self.edit_merge_calib, stretch=1)
        calib_layout.addWidget(btn_browse_calib)
        settings_layout.addLayout(calib_layout)

        layout.addWidget(settings_group)

        # Preview Button & Canvas
        self.btn_preview_merge = QPushButton("⚡ Preview Merge")
        self.btn_preview_merge.setObjectName("btn_run")
        self.btn_preview_merge.clicked.connect(self.run_merge_preview)
        layout.addWidget(self.btn_preview_merge)

        # Canvas showing the 1x3 comparison grid
        self.fig_merge = Figure(tight_layout=True)
        self.canvas_merge = FigureCanvas(self.fig_merge)
        self.canvas_merge.mpl_connect('motion_notify_event', self.on_plot_hover)
        self.fig_merge.patch.set_facecolor('#f8fafc')
        self.toolbar_merge = NavigationToolbar(self.canvas_merge, self)
        layout.addWidget(self.toolbar_merge)
        layout.addWidget(self.canvas_merge, stretch=1)

        # Export Group
        export_group = QGroupBox("Final Export Controls")
        export_layout = QHBoxLayout(export_group)
        
        self.edit_export_name = QLineEdit()
        self.edit_export_name.setPlaceholderText("Merged Output Filename...")
        
        self.btn_save_merge = QPushButton("💾 Save Merged Scans")
        self.btn_save_merge.setObjectName("btn_save")
        self.btn_save_merge.setEnabled(False)
        self.btn_save_merge.clicked.connect(self.save_merged_files)

        export_layout.addWidget(QLabel("Merged Output Filename:"))
        export_layout.addWidget(self.edit_export_name, stretch=1)
        export_layout.addWidget(self.btn_save_merge)
        
        layout.addWidget(export_group)

        self.tabs.addTab(tab, "Merge Scans (Time Axis)")

    # --- UI STATE CONTROLLER ---
    def update_ui_state(self):
        has_data = len(self.dataset_list) > 0
        
        # Enable/Disable sidebar/correction buttons
        self.table_datasets.setEnabled(has_data)
        self.spin_vmax_linear.setEnabled(has_data)
        self.spin_vmax_nl.setEnabled(has_data)
        self.btn_autocorrect_all.setEnabled(has_data)

        # Adjust panel state
        self.adjust_panel.setEnabled(has_data)
        if not has_data:
            self.clear_canvas(self.fig_original, self.canvas_original)
            self.clear_canvas(self.fig_corrected, self.canvas_corrected)

        self.populate_merge_selectors()

    def clear_canvas(self, fig, canvas):
        fig.clear()
        canvas.draw_idle()
        import gc
        gc.collect()

    # --- DATA LOADING ---
    def load_data(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Select 2D Data Files to Import", "", "CSV Files (*_A.csv *_B.csv *_AB.csv *_NL.csv);;All Files (*)"
        )
        if not file_paths:
            return

        bases = extract_basenames(file_paths)
        if not bases:
            QMessageBox.warning(self, "Invalid Selection", "Could not resolve valid base scans (A/B/AB/NL suffixes) from selection.")
            return

        self.datasets = {}
        self.dataset_list = bases
        self.current_base_path = bases[0]

        progress = QProgressDialog("Loading datasets...", "Cancel", 0, len(bases), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(200)
        progress.setValue(0)
        progress.show()

        for i, base in enumerate(bases):
            if progress.wasCanceled():
                self.dataset_list = list(self.datasets.keys())
                if self.dataset_list:
                    self.current_base_path = self.dataset_list[0]
                break

            progress.setLabelText(f"Loading dataset {i+1}/{len(bases)}:\n{os.path.basename(base)}")
            progress.setValue(i)
            QApplication.processEvents()

            try:
                base_dir = os.path.dirname(base)
                calib_path = os.path.join(base_dir, "calibration.csv")
                calib_to_use = calib_path if os.path.exists(calib_path) else None

                scan_orig = THzExp(base, calibration_file=calib_to_use, shift_times=True, verbose=False)
                scan_corr = THzExp(base, calibration_file=calib_to_use, shift_times=True, verbose=False)
                
                self.datasets[base] = {
                    'scan_original': scan_orig,
                    'scan_corrected': scan_corr,
                    'flips': [],
                    'pending_flips': [],
                    'status': 'Loaded' + (' (Calibrated)' if calib_to_use else '.'),
                    'noisy': False,
                    'cleared': False
                }
            except Exception as e:
                QMessageBox.critical(self, "Load Error", f"Failed to load dataset:\n{os.path.basename(base)}\nError: {str(e)}")

        progress.setValue(len(bases))

        self.populate_dataset_table()
        self.load_active_dataset_plots()
        self.populate_averaging_tab()
        self.update_ui_state()

    def populate_dataset_table(self):
        self.table_datasets.setRowCount(len(self.dataset_list))
        for row, base in enumerate(self.dataset_list):
            data = self.datasets[base]
            
            # Checkbox Noisy (Column 0)
            cb_noisy = QCheckBox()
            cb_noisy.setChecked(data['noisy'])
            cb_noisy.setStyleSheet("margin-left:5px;")
            cb_noisy.setProperty("base_path", base)
            cb_noisy.stateChanged.connect(self.on_noisy_checkbox_changed)

            # Checkbox Lock (Column 1)
            cb_lock = QCheckBox()
            cb_lock.setChecked(data['cleared'])
            cb_lock.setStyleSheet("margin-left:5px;")
            cb_lock.setProperty("base_path", base)
            cb_lock.stateChanged.connect(self.on_lock_checkbox_changed)

            # Label / Name Button
            name_text = f"🔄 {os.path.basename(base)}" if len(data['flips']) > 0 else f"✅ {os.path.basename(base)}"
            item_name = QTableWidgetItem(name_text)
            item_name.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
            
            # Apply bold styling to selected item row
            font = item_name.font()
            if base == self.current_base_path:
                font.setBold(True)
                item_name.setBackground(QColor('#e2e8f0'))
            item_name.setFont(font)

            self.table_datasets.setItem(row, 0, item_name)
            self.table_datasets.setCellWidget(row, 1, cb_noisy)
            self.table_datasets.setCellWidget(row, 2, cb_lock)

    def on_table_cell_clicked(self, row, column):
        if column == 0:  # Name cell clicked
            self.current_base_path = self.dataset_list[row]
            self.populate_dataset_table()
            self.load_active_dataset_plots()

    def on_noisy_checkbox_changed(self, state):
        cb = self.sender()
        base = cb.property("base_path")
        self.datasets[base]['noisy'] = (state == Qt.Checked.value)
        self.populate_averaging_tab()

    def on_lock_checkbox_changed(self, state):
        cb = self.sender()
        base = cb.property("base_path")
        self.datasets[base]['cleared'] = (state == Qt.Checked.value)
        # Disable manual tuning if cleared
        if base == self.current_base_path:
            self.load_active_dataset_plots()

    # --- PLOTTING HEATMAP GRIDS ---
    def load_active_dataset_plots(self):
        if not self.current_base_path or self.current_base_path not in self.datasets:
            return

        data = self.datasets[self.current_base_path]
        is_locked = data['cleared']

        # Update fitting parameters to match active dataset
        self.spin_reeval_thresh.setDisabled(is_locked)
        self.spin_reeval_amp.setDisabled(is_locked)
        self.spin_reeval_N.setDisabled(is_locked)
        self.btn_redetect.setDisabled(is_locked)
        self.manual_group.setDisabled(is_locked)
        self.list_flips.setEnabled(not is_locked)
        self.btn_apply_flips.setEnabled(not is_locked)

        # Plot Original
        self.ax_orig_main = self.plot_2x2_heatmap(self.fig_original, self.canvas_original, data['scan_original'], "Original (Raw)")
        # Plot Corrected
        self.plot_2x2_heatmap(self.fig_corrected, self.canvas_corrected, data['scan_corrected'], "Corrected (Final)", share_ax=self.ax_orig_main)

        # Populate manual combobox
        self.combo_man_tau.clear()
        taus = data['scan_original'].A.columns[1:].astype(float)
        self.combo_man_tau.addItems([f"{t:.3f}" for t in taus])

        # Populate list of pending flips
        self.populate_pending_flips_list()

    def plot_2x2_heatmap(self, fig, canvas, scan, title, share_ax=None):
        # Calculate limits
        vmax_lin = self.spin_vmax_linear.value()
        vmax_nl = self.spin_vmax_nl.value()

        # Data sets
        dfs = [scan.AB, scan.NL, scan.A, scan.B]
        titles = ['AB', 'Nonlinear (NL)', 'A', 'B']

        # If subplots are already created, reuse them for maximum speed and safety
        if len(fig.axes) == 4:
            axes = fig.axes
            for idx in range(4):
                ax = axes[idx]
                for im in list(ax.images):
                    im.remove()
                
                df = dfs[idx]
                t = df['time'].values
                tau = df.columns[1:].astype(float)
                z = df.drop(columns='time').values.T
                
                vmax = vmax_nl if idx == 1 else vmax_lin
                
                # Check for single delay slice
                if len(tau) == 1:
                    tau_min = tau[0] - 0.5
                    tau_max = tau[0] + 0.5
                else:
                    tau_min = tau.min()
                    tau_max = tau.max()
                
                ax.imshow(z, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                          extent=[t.min(), t.max(), tau_min, tau_max],
                          origin='lower', aspect='auto', interpolation='nearest')
                
                ax.set_xlim(t.min(), t.max())
                ax.set_ylim(tau_min, tau_max)
                
                ax._t_data = t
                ax._tau_data = tau
                ax._z_data = z
                
            canvas.draw_idle()
            return fig.axes[0]

        # Initial layout creation (first draw)
        fig.clear()
        main_ax = None
        # Matplotlib layout (2 rows, 2 columns)
        for idx in range(4):
            if idx == 0:
                if share_ax is not None:
                    ax = fig.add_subplot(2, 2, 1, sharex=share_ax, sharey=share_ax)
                else:
                    ax = fig.add_subplot(2, 2, 1)
                main_ax = ax
            else:
                ax = fig.add_subplot(2, 2, idx + 1, sharex=main_ax, sharey=main_ax)
            df = dfs[idx]
            
            t = df['time'].values
            tau = df.columns[1:].astype(float)
            z = df.drop(columns='time').values.T

            # Determine color axis
            vmax = vmax_nl if idx == 1 else vmax_lin
            
            # Check for single delay slice
            if len(tau) == 1:
                tau_min = tau[0] - 0.5
                tau_max = tau[0] + 0.5
            else:
                tau_min = tau.min()
                tau_max = tau.max()

            # Using fast and memory-efficient imshow instead of pcolormesh
            im = ax.imshow(z, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                           extent=[t.min(), t.max(), tau_min, tau_max],
                           origin='lower', aspect='auto', interpolation='nearest')
            
            # Store data on axis for hover lookup
            ax._t_data = t
            ax._tau_data = tau
            ax._z_data = z
            
            # Format axes
            self.format_subplot_axes(ax, titles[idx], "t (ps)" if idx >= 2 else "", "\u03c4 (ps)" if idx % 2 == 0 else "")

        canvas.draw_idle()
        return main_ax

    def format_subplot_axes(self, ax, title, xlabel, ylabel):
        ax.set_facecolor('#ffffff')
        ax.spines['bottom'].set_color('#cbd5e1')
        ax.spines['top'].set_color('#cbd5e1')
        ax.spines['left'].set_color('#cbd5e1')
        ax.spines['right'].set_color('#cbd5e1')
        ax.tick_params(colors='#475569', labelsize=8)
        ax.xaxis.label.set_color('#475569')
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_color('#475569')
        ax.yaxis.label.set_size(9)
        ax.title.set_color('#0f172a')
        ax.title.set_weight('bold')
        ax.set_title(title, pad=4, fontsize=10)
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)

    def trigger_replots(self):
        self.load_active_dataset_plots()

    def on_plot_hover(self, event):
        if event.inaxes:
            ax = event.inaxes
            x_val = event.xdata
            y_val = event.ydata
            
            t = getattr(ax, '_t_data', None)
            tau = getattr(ax, '_tau_data', None)
            z = getattr(ax, '_z_data', None)
            title = ax.get_title()
            
            if t is not None and tau is not None and z is not None:
                idx_t = np.argmin(np.abs(t - x_val))
                if 0 <= idx_t < len(t):
                    if z.ndim == 1 or len(tau) == 1:
                        val = z[idx_t] if z.ndim == 1 else z[0, idx_t]
                        msg = f"{title} | t = {t[idx_t]:.3f} ps, Signal = {val:.4f}"
                    else:
                        idx_tau = np.argmin(np.abs(tau - y_val))
                        if 0 <= idx_tau < len(tau):
                            val = z[idx_tau, idx_t]
                            msg = f"{title} | t = {t[idx_t]:.3f} ps, \u03c4 = {tau[idx_tau]:.3f} ps, Field/Intensity = {val:.4f}"
                    self.statusBar().showMessage(msg)
                    return
        
        self.statusBar().showMessage("Ready")

    def toggle_current_lock(self):
        if not self.current_base_path or self.current_base_path not in self.datasets:
            return
        idx = self.dataset_list.index(self.current_base_path)
        cb_lock = self.table_datasets.cellWidget(idx, 2)
        if cb_lock:
            cb_lock.setChecked(not cb_lock.isChecked())

    def toggle_current_noisy(self):
        if not self.current_base_path or self.current_base_path not in self.datasets:
            return
        idx = self.dataset_list.index(self.current_base_path)
        cb_noisy = self.table_datasets.cellWidget(idx, 1)
        if cb_noisy:
            cb_noisy.setChecked(not cb_noisy.isChecked())

    def move_dataset_selection(self, delta):
        if not self.dataset_list or not self.current_base_path:
            return
        curr_idx = self.dataset_list.index(self.current_base_path)
        new_idx = curr_idx + delta
        if 0 <= new_idx < len(self.dataset_list):
            self.current_base_path = self.dataset_list[new_idx]
            self.populate_dataset_table()
            self.load_active_dataset_plots()
            self.table_datasets.setCurrentCell(new_idx, 0)

    def toggle_selected_flip(self):
        curr_row = self.list_flips.currentRow()
        if curr_row < 0:
            return
        item = self.list_flips.item(curr_row)
        widget = self.list_flips.itemWidget(item)
        if widget:
            checkboxes = widget.findChildren(QCheckBox)
            if checkboxes:
                chk = checkboxes[0]
                chk.setChecked(not chk.isChecked())

    # --- PHASE FLIP CORRECTION LOGIC ---
    def autocorrect_all_datasets(self):
        threshold = self.spin_batch_thresh.value()
        amp_tol = self.spin_batch_amp.value()
        N_param = self.spin_batch_N.value()
        check_sign = self.chk_batch_sign.isChecked()

        for base in self.dataset_list:
            try:
                # Retain lock/noisy settings
                noisy = self.datasets[base]['noisy']
                locked = self.datasets[base]['cleared']
                
                # Auto correct
                res = auto_correct_dataset(base, threshold, amp_tolerance=amp_tol, N=N_param, scan_orig=self.datasets[base]['scan_original'], check_sign_flip=check_sign)
                res['noisy'] = noisy
                res['cleared'] = locked
                self.datasets[base] = res
            except Exception as e:
                QMessageBox.critical(self, "Correction Error", f"Failed correction on:\n{os.path.basename(base)}\n{str(e)}")

        self.populate_dataset_table()
        self.load_active_dataset_plots()
        self.populate_averaging_tab()
        QMessageBox.information(self, "Auto-Correct Done", "Auto-correction applied successfully to all loaded datasets.")

    def redetect_active_dataset_flips(self):
        if not self.current_base_path:
            return
        
        data = self.datasets[self.current_base_path]
        new_thresh = self.spin_reeval_thresh.value()
        new_amp = self.spin_reeval_amp.value()
        new_N = self.spin_reeval_N.value()
        check_sign = self.chk_reeval_sign.isChecked()

        try:
            indices, types = data['scan_original'].detect_flips(threshold_corr=new_thresh, amp_tolerance=new_amp, N=new_N, check_sign_flip=check_sign)
            taus = data['scan_original'].A.columns[1:].astype(float)
            
            pending = []
            for i, t in zip(indices, types):
                def_meth = "Method 2: Analytical Flip" if t == 'A' else "Automatic"
                pending.append({'idx': i, 'type': t, 'tau': taus[i], 'selected': True, 'method': def_meth})
            
            data['pending_flips'] = pending
            data['status'] = f"Found {len(indices)} potential flips. Edit below."
            self.datasets[self.current_base_path] = data
            self.populate_pending_flips_list()
        except Exception as e:
            QMessageBox.critical(self, "Redetect Error", f"Flip detection failed:\n{str(e)}")

    def populate_pending_flips_list(self):
        self.list_flips.clear()
        if not self.current_base_path:
            return

        data = self.datasets[self.current_base_path]
        for idx, pf in enumerate(data['pending_flips']):
            item = QListWidgetItem(self.list_flips)
            
            # Row Widget Container
            widget = QWidget()
            row_layout = QHBoxLayout(widget)
            row_layout.setContentsMargins(5, 2, 5, 2)
            row_layout.setSpacing(10)

            # Details
            lbl_desc = QLabel(f"\u03c4 = {pf['tau']:.3f} ps | Type: {pf['type']}")
            lbl_desc.setStyleSheet("font-weight: bold; color: #0f172a;")

            # Selection Combobox
            combo = QComboBox()
            combo.addItems(["Automatic", "Method 1: Averaging", "Method 2: Analytical Flip"])
            combo.setCurrentText(pf['method'])
            combo.setProperty("flip_index", idx)
            combo.currentTextChanged.connect(self.on_pending_flip_method_changed)

            # Checkbox approval
            chk = QCheckBox("OK")
            chk.setChecked(pf['selected'])
            chk.setProperty("flip_index", idx)
            chk.stateChanged.connect(self.on_pending_flip_selected_changed)

            row_layout.addWidget(lbl_desc)
            row_layout.addWidget(combo)
            row_layout.addWidget(chk)
            
            item.setSizeHint(widget.sizeHint())
            self.list_flips.setItemWidget(item, widget)

    def on_pending_flip_method_changed(self, text):
        cb = self.sender()
        idx = cb.property("flip_index")
        if self.current_base_path:
            self.datasets[self.current_base_path]['pending_flips'][idx]['method'] = text

    def on_pending_flip_selected_changed(self, state):
        cb = self.sender()
        idx = cb.property("flip_index")
        if self.current_base_path:
            self.datasets[self.current_base_path]['pending_flips'][idx]['selected'] = (state == Qt.Checked.value)

    def apply_approved_flips(self):
        if not self.current_base_path:
            return
        
        data = self.datasets[self.current_base_path]
        scan_corr = THzExp(self.current_base_path, shift_times=True, verbose=False)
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
        data['status'] = f"🛠️ Applied {len(final_flips)} of {len(data['pending_flips'])} flips."
        
        self.datasets[self.current_base_path] = data
        self.populate_dataset_table()
        self.load_active_dataset_plots()
        self.populate_averaging_tab()
        self.populate_pending_flips_list()
        QMessageBox.information(self, "Applied", "Selected corrections successfully applied to the scan!")

    def force_manual_flip(self):
        if not self.current_base_path:
            return

        data = self.datasets[self.current_base_path]
        taus_list = data['scan_original'].A.columns[1:].astype(float)
        
        selected_tau_str = self.combo_man_tau.currentText()
        if not selected_tau_str:
            return
            
        selected_tau = float(selected_tau_str)
        tau_idx = list(taus_list).index(selected_tau)

        method_str = self.combo_man_method.currentText()
        method = 1 if "1 -" in method_str else 2

        flip_type = self.combo_man_type.currentText()

        try:
            # Correct scan
            data['scan_corrected'].NL, data['scan_corrected'].AB, data['scan_corrected'].A, data['scan_corrected'].B = data['scan_corrected'].correct_flip(tau_idx, flip_type, how=method)
            data['flips'].append({'tau_idx': tau_idx, 'type': flip_type, 'how': method})
            data['status'] = f"⚠️ Manual Type {method} applied."
            
            self.datasets[self.current_base_path] = data
            self.populate_dataset_table()
            self.load_active_dataset_plots()
            self.populate_averaging_tab()
        except Exception as e:
            QMessageBox.critical(self, "Manual Flip Error", f"Failed manual flip:\n{str(e)}")

    # --- TAB 2: AVERAGING SCOPES ---
    def populate_averaging_tab(self):
        # Clear layout first
        for i in reversed(range(self.avg_content_layout.count())):
            widget = self.avg_content_layout.itemAt(i).widget()
            if widget is not None:
                widget.setParent(None)

        if not self.datasets:
            self.avg_content_layout.addWidget(QLabel("No datasets loaded. Load and correct files in Tab 1 first."))
            self.avg_content_layout.addStretch()
            return

        # Group root names
        groups = {}
        for base in self.datasets:
            root = get_root_name(base)
            groups.setdefault(root, []).append(base)

        for root in sorted(groups.keys()):
            scans = groups[root]
            base_name = os.path.basename(root)

            # Create Group box
            group_box = QGroupBox(f"Group: {base_name} ({len(scans)} scans)")
            g_layout = QVBoxLayout(group_box)
            g_layout.setSpacing(8)

            checkboxes = []
            for s in scans:
                d_s = self.datasets[s]
                is_noisy = d_s.get('noisy', False)
                n_tag = " ⚠️ [NOISY]" if is_noisy else ""
                
                # Checkbox
                chk = QCheckBox(f"{os.path.basename(s)}: {d_s['status']}{n_tag}")
                chk.setChecked(not is_noisy)
                chk.setProperty("base_path", s)
                g_layout.addWidget(chk)
                checkboxes.append(chk)

            # Button average
            btn_avg = QPushButton("🚀 Average and Save Scans" if len(scans) > 1 else "🚀 Save Corrected Scan")
            btn_avg.setObjectName("btn_run" if len(scans) > 1 else "")
            btn_avg.setProperty("group_root", root)
            btn_avg.setProperty("checkboxes", checkboxes)
            btn_avg.clicked.connect(self.on_average_button_clicked)
            g_layout.addWidget(btn_avg)

            self.avg_content_layout.addWidget(group_box)

        self.avg_content_layout.addStretch()

    def on_average_button_clicked(self):
        btn = self.sender()
        root = btn.property("group_root")
        checkboxes = btn.property("checkboxes")

        selected_scans = [chk.property("base_path") for chk in checkboxes if chk.isChecked()]
        if not selected_scans:
            QMessageBox.warning(self, "Selection Error", "No scans selected for averaging.")
            return

        try:
            first_scan = self.datasets[selected_scans[0]]['scan_corrected']
            time_axis = first_scan.A['time'].values
            tau_cols = first_scan.A.columns[1:]

            if len(selected_scans) > 1:
                sum_A = np.zeros_like(first_scan.A.drop(columns='time').values)
                sum_B = np.zeros_like(first_scan.B.drop(columns='time').values)
                sum_AB = np.zeros_like(first_scan.AB.drop(columns='time').values)
                for s in selected_scans:
                    curr = self.datasets[s]['scan_corrected']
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
                df.insert(0, 'time', time_axis)
                return df
            avg_A, avg_B, avg_AB = make_df(avg_A_data), make_df(avg_B_data), make_df(avg_AB_data)

            # Saving directories
            parent_dir_root = os.path.dirname(root)
            raw_dir = os.path.join(parent_dir_root, 'raw_files')
            move_req = os.path.basename(parent_dir_root) != 'raw_files'
            if move_req:
                os.makedirs(raw_dir, exist_ok=True)
            output_root = os.path.join(os.path.dirname(parent_dir_root), os.path.basename(root)) if not move_req else root

            # Move raw files to raw_files folder
            if move_req:
                # Look for all base paths of members
                groups = {}
                for base in self.datasets:
                    groups.setdefault(get_root_name(base), []).append(base)
                all_member_scans = groups[root]
                for s in all_member_scans:
                    for ch in ['A', 'B', 'AB']:
                        f_name = f"{s}_{ch}.csv"
                        if os.path.exists(f_name):
                            shutil.move(f_name, os.path.join(raw_dir, os.path.basename(f_name)))

            # Save A/B/AB
            def save_with_header(df, path, orig_p, ch):
                src = os.path.join(raw_dir, os.path.basename(f"{orig_p}_{ch}.csv"))
                h = ""
                if os.path.exists(src):
                    with open(src, 'r') as f:
                        h = f.readline().strip()
                
                data_to_write = df.drop(columns='time').values.T
                num_cols = data_to_write.shape[1]
                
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
                
                current_commas = h.count(',')
                needed_commas = num_cols - 1
                if needed_commas > current_commas:
                    h += "," * (needed_commas - current_commas)
                
                np.savetxt(path, data_to_write, delimiter=',', header=h, comments='')

            save_with_header(avg_A, f"{output_root}_A.csv", selected_scans[0], 'A')
            save_with_header(avg_B, f"{output_root}_B.csv", selected_scans[0], 'B')
            save_with_header(avg_AB, f"{output_root}_AB.csv", selected_scans[0], 'AB')

            # Store AveragedScan object in memory
            avg_obj = AveragedScan(avg_A, avg_B, avg_AB, first_scan.metadata)
            self.averaged_scans[os.path.basename(output_root)] = avg_obj

            QMessageBox.information(self, "Averaged & Saved", f"Successfully saved averaged files and loaded into memory:\n{os.path.basename(output_root)}")
            self.populate_merge_selectors()

        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Averaging failed:\n{str(e)}")

    # --- TAB 3: MERGING LOGIC ---
    def populate_merge_selectors(self):
        self.list_merge_scans.clear()

        if self.radio_mem.isChecked():
            avg_list = list(self.averaged_scans.keys())
        else:
            avg_list = [os.path.basename(p) for p in self.dataset_list]

        for item_name in avg_list:
            self.list_merge_scans.addItem(item_name)

        if self.list_merge_scans.count() >= 2:
            self.list_merge_scans.item(0).setSelected(True)
            self.list_merge_scans.item(1).setSelected(True)

        self.btn_preview_merge.setEnabled(len(self.list_merge_scans.selectedItems()) >= 2)

    def on_merge_selection_changed(self):
        selected = self.list_merge_scans.selectedItems()
        self.btn_preview_merge.setEnabled(len(selected) >= 2)

    def browse_merge_calibration(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Calibration File", "", "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            self.edit_merge_calib.setText(file_path)

    def run_merge_preview(self):
        selected_items = self.list_merge_scans.selectedItems()
        selected_names = [item.text() for item in selected_items]
        calib_file = self.edit_merge_calib.text()

        if len(selected_names) < 2:
            QMessageBox.warning(self, "Selection Error", "Please select at least two scans to merge.")
            return

        try:
            scans_raw = []
            for s_name in selected_names:
                if self.radio_mem.isChecked():
                    s = self.averaged_scans[s_name]
                else:
                    base = [p for p in self.dataset_list if os.path.basename(p) == s_name][0]
                    d = self.datasets[base]['scan_corrected']
                    s = AveragedScan(d.A.copy(), d.B.copy(), d.AB.copy(), d.metadata)
                scans_raw.append((s_name, s))

            if calib_file and os.path.isfile(calib_file):
                for _, s in scans_raw:
                    s.apply_calibration(calib_file)

            # Calculate relative time and stage offsets
            scan_time_info = []
            for s_name, s in scans_raw:
                t_rel = s.A['time'].values - s.A['time'].values[0]
                offset = -float(s.metadata.get('stage2', 0.0)) / 0.1499
                t_raw = t_rel + offset
                scan_time_info.append({
                    'name': s_name,
                    'scan': s,
                    't_raw': t_raw,
                    't_raw_min': t_raw.min(),
                    't_raw_max': t_raw.max()
                })

            # Sort chronologically by t_raw_min
            scan_time_info.sort(key=lambda x: x['t_raw_min'])

            # Global shift starting at 0
            t_min_abs = min(info['t_raw_min'] for info in scan_time_info)
            for info in scan_time_info:
                info['t_abs'] = info['t_raw'] - t_min_abs
                info['t_min'] = info['t_abs'].min()
                info['t_max'] = info['t_abs'].max()

            # Overlaps
            overlaps = []
            for i in range(len(scan_time_info) - 1):
                o_start = max(scan_time_info[i]['t_min'], scan_time_info[i+1]['t_min'])
                o_end = min(scan_time_info[i]['t_max'], scan_time_info[i+1]['t_max'])
                overlaps.append((o_start, o_end))

            # Merged time axis
            diffs = []
            for info in scan_time_info:
                d = np.diff(info['t_abs'])
                d_valid = d[np.isfinite(d) & (d > 0)]
                if len(d_valid) > 0:
                    diffs.append(np.mean(d_valid))
            dt = float(np.mean(diffs)) if len(diffs) > 0 else 0.05
            if np.isnan(dt) or dt <= 0:
                dt = 0.05

            t_max_all = float(max(info['t_max'] for info in scan_time_info))
            if np.isnan(t_max_all) or t_max_all <= 0:
                t_max_all = max(float(info['t_min']) + 1.0 for info in scan_time_info)

            num_pts = max(2, int(np.round(t_max_all / dt)) + 1)
            t_merged = np.linspace(0.0, t_max_all, num_pts)
            M = len(t_merged)
            N = len(scan_time_info)

            # Linear ramp weights for N scans
            W = np.zeros((N, M))
            scan_bounds = [(info['t_min'], info['t_max']) for info in scan_time_info]

            for m, t in enumerate(t_merged):
                for k in range(N):
                    t_min_k, t_max_k = scan_bounds[k]
                    if t < t_min_k or t > t_max_k:
                        W[k, m] = 0.0
                        continue
                    w_left = 1.0
                    w_right = 1.0
                    if k > 0:
                        o_s_prev, o_e_prev = overlaps[k - 1]
                        if o_e_prev > o_s_prev:
                            if t < o_s_prev: w_left = 0.0
                            elif t <= o_e_prev: w_left = (t - o_s_prev) / (o_e_prev - o_s_prev)
                            else: w_left = 1.0
                        else: w_left = 1.0 if t >= o_s_prev else 0.0
                    if k < N - 1:
                        o_s_next, o_e_next = overlaps[k]
                        if o_e_next > o_s_next:
                            if t < o_s_next: w_right = 1.0
                            elif t <= o_e_next: w_right = 1.0 - (t - o_s_next) / (o_e_next - o_s_next)
                            else: w_right = 0.0
                        else: w_right = 1.0 if t <= o_s_next else 0.0
                    W[k, m] = min(w_left, w_right)

            sum_W = np.sum(W, axis=0)
            for m in range(M):
                if sum_W[m] > 0:
                    W[:, m] /= sum_W[m]
                else:
                    t = t_merged[m]
                    dists = [abs(t - (b[0] + b[1]) / 2.0) for b in scan_bounds]
                    nearest_k = np.argmin(dists)
                    W[:, m] = 0.0
                    W[nearest_k, m] = 1.0

            tau_cols = scan_time_info[0]['scan'].A.columns[1:]
            merged_results = {}

            for ch_name in ['A', 'B', 'AB']:
                interp_scans = []
                for info in scan_time_info:
                    data_val = getattr(info['scan'], ch_name).drop(columns='time').values
                    f_interp = interp1d(info['t_abs'], data_val, axis=0, bounds_error=False, fill_value=0)
                    interp_scans.append(f_interp(t_merged))

                merged_data = np.zeros_like(interp_scans[0])
                for k in range(N):
                    merged_data += W[k][:, np.newaxis] * interp_scans[k]

                df_merged = pd.DataFrame(merged_data, columns=tau_cols)
                df_merged.insert(0, 'time', t_merged)
                merged_results[ch_name] = df_merged

            nl_list = [info['scan'].NL.drop(columns='time').values.T for info in scan_time_info]
            nl_merged = (merged_results['AB'].drop(columns='time').values - merged_results['A'].drop(columns='time').values - merged_results['B'].drop(columns='time').values).T

            self.merged_output = {
                'channels': merged_results,
                't_axis': t_merged,
                'overlaps': overlaps,
                'scan_info': scan_time_info,
                'nl_list': nl_list,
                'nl_merged': nl_merged,
                'tau_axis': tau_cols.astype(float)
            }

            default_export = f"Merged_{scan_time_info[0]['name']}_to_{scan_time_info[-1]['name']}".replace(".csv", "")
            self.edit_export_name.setText(default_export)
            self.btn_save_merge.setEnabled(True)

            # Plot comparison
            self.plot_merge_preview_canvases()

        except Exception as e:
            QMessageBox.critical(self, "Merge Math Error", f"Merge preview calculations failed:\n{str(e)}")

    def plot_merge_preview_canvases(self):
        if not self.merged_output:
            return

        mo = self.merged_output
        scan_info = mo['scan_info']
        N_scans = len(scan_info)
        tau_axis = mo['tau_axis']
        overlaps = mo['overlaps']
        vmax = self.spin_vmax_nl.value()

        titles = [f"Scan {i+1}: {info['name']}" for i, info in enumerate(scan_info)] + ["Merged Extended Scan"]
        axes_data = [(mo['nl_list'][i], info['t_abs']) for i, info in enumerate(scan_info)] + [(mo['nl_merged'], mo['t_axis'])]

        is_single_tau = (len(tau_axis) == 1)

        self.fig_merge.clear()
        main_ax = None

        colors = ['#2563eb', '#dc2626', '#16a34a', '#d97706', '#9333ea', '#0891b2', '#475569']

        for idx in range(N_scans + 1):
            if idx == 0:
                ax = self.fig_merge.add_subplot(1, N_scans + 1, 1)
                main_ax = ax
            else:
                ax = self.fig_merge.add_subplot(1, N_scans + 1, idx + 1, sharex=main_ax, sharey=main_ax)

            z, x = axes_data[idx]

            if is_single_tau:
                line_color = colors[idx % len(colors)] if idx < N_scans else 'black'
                y_val = z[0] if z.ndim == 2 else z
                ax.plot(x, y_val, color=line_color, linewidth=1.5)
                ax.set_xlim(x.min(), x.max())
                ax._t_data = x
                ax._tau_data = tau_axis
                ax._z_data = y_val
                self.format_subplot_axes(ax, titles[idx], "t (ps)", "NL Signal (a.u.)" if idx == 0 else "")
            else:
                tau_min = tau_axis.min()
                tau_max = tau_axis.max()
                ax.imshow(z, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                          extent=[x.min(), x.max(), tau_min, tau_max],
                          origin='lower', aspect='auto', interpolation='nearest')
                ax.set_xlim(x.min(), x.max())
                ax.set_ylim(tau_min, tau_max)
                ax._t_data = x
                ax._tau_data = tau_axis
                ax._z_data = z
                self.format_subplot_axes(ax, titles[idx], "t (ps)", "\u03c4 (ps)" if idx == 0 else "")

            # Add vertical overlap boundary lines
            for o_start, o_end in overlaps:
                if o_start < o_end:
                    ax.axvline(x=o_start, color='black', linestyle='--')
                    ax.axvline(x=o_end, color='black', linestyle='--')

        self.canvas_merge.draw_idle()

    def save_merged_files(self):
        if not self.merged_output:
            return

        output_name = self.edit_export_name.text()
        if not output_name:
            QMessageBox.warning(self, "Filename Error", "Please provide a valid output filename prefix.")
            return

        try:
            save_dir = os.path.dirname(self.dataset_list[0])
            mo = self.merged_output

            for ch, df in mo['channels'].items():
                path = os.path.join(save_dir, f"{output_name}_{ch}.csv")
                
                header = ""
                candidate = f"{self.dataset_list[0]}_{ch}.csv"
                if os.path.exists(candidate):
                    with open(candidate, 'r') as f:
                        header = f.readline().strip()

                data_to_write = df.drop(columns='time').values.T
                num_cols = data_to_write.shape[1]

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

                    current_commas = header.count(',')
                    needed_commas = num_cols - 1
                    if needed_commas > current_commas:
                        header += "," * (needed_commas - current_commas)

                np.savetxt(path, data_to_write, delimiter=',', header=header, comments='')

            QMessageBox.information(self, "Saved", f"Merged CSV files saved successfully to:\n{save_dir}")

        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save merged scans:\n{str(e)}")


def auto_correct_dataset(base_path, threshold_corr, amp_tolerance=0.5, N=50, scan_orig=None, check_sign_flip=False):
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
    
    # Set global application icon
    icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    window = AverageGUI()
    window.show()
    sys.exit(app.exec())
