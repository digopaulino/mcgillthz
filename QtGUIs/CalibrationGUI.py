import sys
import os
os.environ["QT_API"] = "pyside6"

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGroupBox, QFormLayout, QLabel, QLineEdit, QPushButton, QFileDialog,
    QSpinBox, QDoubleSpinBox, QMessageBox, QComboBox
)
from PySide6.QtGui import QPalette, QColor, QIcon
from PySide6.QtCore import Qt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# --- DYNAMIC PATH RESOLUTION ---
# Ensure the parent directory is in sys.path to allow importing from mcgillthz
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mcgillthz.twodim_analysis import run_2d_calibration

class CalibrationGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("2D THz Spectroscopy Calibration")
        self.resize(1100, 850)
        self.calibration_data = None

        # Set Window Icon
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # Apply Slate-Light Stylesheet globally for a premium light-mode aesthetic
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
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 6px;
                color: #0f172a;
            }
            QLineEdit:focus {
                border: 1px solid #2563eb;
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
            QPushButton#btn_run:pressed {
                background-color: #1e40af;
            }
            QPushButton#btn_save {
                background-color: #16a34a;
                border: 1px solid #22c55e;
                color: #ffffff;
            }
            QPushButton#btn_save:hover {
                background-color: #15803d;
            }
            QPushButton#btn_save:pressed {
                background-color: #166534;
            }
            QPushButton:disabled {
                background-color: #f8fafc;
                border: 1px solid #e2e8f0;
                color: #94a3b8;
            }
        """)

        # Main Central Widget and Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ----------------------------------------------------
        # SIDEBAR (SETTINGS) PANEL
        # ----------------------------------------------------
        sidebar = QWidget()
        sidebar.setFixedWidth(340)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(10)

        # Info Header
        info_title = QLabel("2D THz Calibration Setup")
        info_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #0f172a;")
        info_desc = QLabel("Detects peak profiles along delays to map time and intensity parameters.")
        info_desc.setWordWrap(True)
        info_desc.setStyleSheet("font-size: 12px; color: #64748b; padding-bottom: 5px;")
        sidebar_layout.addWidget(info_title)
        sidebar_layout.addWidget(info_desc)

        # 1. Input/Output files Group
        io_group = QGroupBox("1. Input / Output Files")
        io_layout = QFormLayout(io_group)
        io_layout.setLabelAlignment(Qt.AlignLeft)

        self.edit_input_path = QLineEdit()
        self.edit_input_path.setPlaceholderText("Path to calibration data...")
        self.edit_input_path.textChanged.connect(self.input_file_changed)
        btn_browse = QPushButton("📁 Browse")
        btn_browse.clicked.connect(self.browse_input_file)

        self.edit_output_path = QLineEdit()
        self.edit_output_path.setPlaceholderText("Path to output calibration...")

        io_layout.addRow(QLabel("Input Data File:"), self.edit_input_path)
        io_layout.addRow("", btn_browse)
        io_layout.addRow(QLabel("Output File:"), self.edit_output_path)
        sidebar_layout.addWidget(io_group)

        # 2. Parameters Group
        param_group = QGroupBox("2. Fitting Parameters")
        param_layout = QFormLayout(param_group)

        self.spin_order = QSpinBox()
        self.spin_order.setRange(1, 10)
        self.spin_order.setValue(2)
        self.spin_order.valueChanged.connect(self.clear_calibration_state)

        self.spin_height = QDoubleSpinBox()
        self.spin_height.setRange(0.01, 1000.0)
        self.spin_height.setValue(1.0)
        self.spin_height.setSingleStep(0.1)
        self.spin_height.valueChanged.connect(self.clear_calibration_state)

        self.spin_min_time = QSpinBox()
        self.spin_min_time.setRange(0, 9999)
        self.spin_min_time.setValue(0)
        self.spin_min_time.valueChanged.connect(self.clear_calibration_state)

        self.spin_max_time = QSpinBox()
        self.spin_max_time.setRange(1, 9999)
        self.spin_max_time.setValue(18)
        self.spin_max_time.valueChanged.connect(self.clear_calibration_state)

        self.combo_peak_mode = QComboBox()
        self.combo_peak_mode.addItems(["Maximum Field (Positive Peaks)", "Minimum Field (Negative Peaks)", "Absolute Value Peak (Largest Amplitude)"])
        self.combo_peak_mode.currentIndexChanged.connect(self.clear_calibration_state)

        # Force a light mode palette on the inputs so they don't inherit the OS dark theme
        spin_palette = QPalette()
        spin_palette.setColor(QPalette.Base, QColor('#ffffff'))
        spin_palette.setColor(QPalette.Text, QColor('#0f172a'))
        spin_palette.setColor(QPalette.Window, QColor('#f8fafc'))
        spin_palette.setColor(QPalette.WindowText, QColor('#0f172a'))
        spin_palette.setColor(QPalette.Button, QColor('#f1f5f9'))
        spin_palette.setColor(QPalette.ButtonText, QColor('#0f172a'))
        
        for widget in [self.spin_order, self.spin_height, self.spin_min_time, self.spin_max_time, self.combo_peak_mode]:
            widget.setPalette(spin_palette)

        param_layout.addRow(QLabel("Polynomial Order:"), self.spin_order)
        param_layout.addRow(QLabel("Min Peak Height:"), self.spin_height)
        param_layout.addRow(QLabel("Min Time Index:"), self.spin_min_time)
        param_layout.addRow(QLabel("Max Time Index:"), self.spin_max_time)
        param_layout.addRow(QLabel("Peak Detection Mode:"), self.combo_peak_mode)
        sidebar_layout.addWidget(param_group)

        # Action Buttons
        self.btn_run = QPushButton("⚡ Run Calibration")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.clicked.connect(self.run_calibration)

        self.btn_save = QPushButton("💾 Save Calibration")
        self.btn_save.setObjectName("btn_save")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_calibration)

        sidebar_layout.addStretch()
        sidebar_layout.addWidget(self.btn_run)
        sidebar_layout.addWidget(self.btn_save)

        # ----------------------------------------------------
        # CANVAS (PLOTTING) PANEL
        # ----------------------------------------------------
        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)

        # Create Matplotlib Figure
        self.figure = Figure(tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        
        # Style Figure Background to match slate-light theme
        self.figure.patch.set_facecolor('#f8fafc')
        
        self.ax1 = self.figure.add_subplot(211)
        self.ax2 = self.figure.add_subplot(212)
        
        self.format_axes(self.ax1, "Intensity Calibration", "Peak Pixel", "Normalized Peak E-Field")
        self.format_axes(self.ax2, "Time Calibration", "Time (ps)", "Peak Pixel")
        
        self.toolbar = NavigationToolbar(self.canvas, self)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)

        # Add panels to Main Layout
        main_layout.addWidget(sidebar)
        main_layout.addWidget(plot_container, stretch=1)

    def format_axes(self, ax, title, xlabel, ylabel):
        """Styles axes to blend seamlessly with the GUI's slate-light theme."""
        ax.set_facecolor('#ffffff')
        ax.spines['bottom'].set_color('#cbd5e1')
        ax.spines['top'].set_color('#cbd5e1')
        ax.spines['left'].set_color('#cbd5e1')
        ax.spines['right'].set_color('#cbd5e1')
        ax.tick_params(colors='#475569', labelsize=11)
        ax.xaxis.label.set_color('#475569')
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_color('#475569')
        ax.yaxis.label.set_size(13)
        ax.title.set_color('#0f172a')
        ax.title.set_weight('bold')
        ax.set_title(title, pad=10, fontsize=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, color='#cbd5e1', linestyle='--', alpha=0.5)

    def browse_input_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Calibration Data", "", "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            self.edit_input_path.setText(file_path)
            # Default output file in the same directory
            dir_name = os.path.dirname(file_path)
            self.edit_output_path.setText(os.path.join(dir_name, "calibration.csv"))
            self.update_max_time_limit(file_path)

    def clear_calibration_state(self):
        self.calibration_data = None
        self.btn_save.setEnabled(False)

    def input_file_changed(self):
        self.clear_calibration_state()
        self.update_max_time_limit(self.edit_input_path.text())

    def update_max_time_limit(self, file_path):
        if not file_path or not os.path.isfile(file_path):
            return
        try:
            df = pd.read_csv(file_path, header=None, skiprows=1)
            num_rows = len(df) # Number of data rows = number of delay steps
            self.spin_max_time.setMaximum(num_rows)
            self.spin_max_time.setValue(num_rows)
        except Exception:
            pass

    def run_calibration(self):
        input_file = self.edit_input_path.text()
        if not input_file or not os.path.isfile(input_file):
            QMessageBox.warning(self, "Invalid File", "Please select a valid input calibration data file first.")
            return

        try:
            order = self.spin_order.value()
            peak_height = self.spin_height.value()
            min_time = self.spin_min_time.value()
            max_time = self.spin_max_time.value()

            # Map selection index to peak mode string
            mode_map = {0: 'max', 1: 'min', 2: 'abs'}
            peak_mode = mode_map[self.combo_peak_mode.currentIndex()]

            # Execute the calculation package method from the backend
            res = run_2d_calibration(
                file_path=input_file,
                min_time=min_time,
                max_time=max_time,
                peak_height=peak_height,
                order=order,
                peak_mode=peak_mode
            )

            # Store the resulting calibration arrays
            self.calibration_data = res
            self.btn_save.setEnabled(True)

            # Update the Plots
            self.ax1.clear()
            self.ax2.clear()
            if hasattr(self, 'ax1_twin'):
                try:
                    self.ax1_twin.remove()
                except Exception:
                    pass
            self.ax1_twin = self.ax1.twinx()
            
            self.format_axes(self.ax1, "Intensity Calibration", "Peak Pixel", "Normalized Peak E-Field")
            self.format_axes(self.ax2, "Time Calibration", "Time (ps)", "Peak Pixel")

            # Style twin y-axis
            self.ax1_twin.set_ylabel("Peak E-Field (unnorm.)", color='#475569', fontsize=13)
            self.ax1_twin.tick_params(colors='#475569', labelsize=11)
            self.ax1_twin.spines['bottom'].set_color('#cbd5e1')
            self.ax1_twin.spines['top'].set_color('#cbd5e1')
            self.ax1_twin.spines['left'].set_color('#cbd5e1')
            self.ax1_twin.spines['right'].set_color('#cbd5e1')
            self.ax1_twin.grid(False)

            # Plot 1: Intensity Fit
            self.ax1.plot(res['AB_peak_pixels'], res['AB_peak_heights'], 'o', color='#2563eb', markersize=8, label="Extracted Peaks")
            self.ax1.plot(res['pixels'], res['intensity_calibration'], '--', color='#2563eb', linewidth=2, label=f"Fit (Order {order})")
            self.ax1.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', fontsize=10, loc='best')

            # Plot raw peaks invisibly to trigger auto-scaling on the twin axis
            self.ax1_twin.plot(res['AB_peak_pixels'], res['AB_peak_heights_raw'], linestyle='None', marker='None')
            
            # Synchronize limits to ensure perfect visual alignment of the two scales
            max_val = np.max(np.abs(res['AB_peak_heights_raw']))
            ymin, ymax = self.ax1.get_ylim()
            self.ax1_twin.set_ylim(ymin * max_val, ymax * max_val)

            # Plot 2: Time Fit
            line_func = lambda x, a, b: a * x + b
            times_fit = np.linspace(min(res['times']), max(res['times']), 100)
            self.ax2.plot(times_fit, line_func(times_fit, *res['pars']), '-', color='#ea580c', linewidth=2, label="Linear Fit")
            self.ax2.plot(res['times'], res['AB_peak_pixels'], 'o', color='#dc2626', markersize=8, label="Extracted Peaks")
            self.ax2.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', fontsize=11, loc='best')

            # Add Calibration Factor Annotation
            text_str = f"Calibration factor:\n{res['time_pixel_cal']:.5f} ps/px"
            self.ax2.text(0.05, 0.95, text_str, transform=self.ax2.transAxes,
                          verticalalignment='top', fontsize=11, color='#0f172a',
                          bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffffff', alpha=0.9, edgecolor='#cbd5e1'))

            self.canvas.draw()
            QMessageBox.information(self, "Success", "Calibration fitted successfully! Click 'Save Calibration' to write the parameters.")

        except Exception as e:
            self.clear_calibration_state()
            QMessageBox.critical(self, "Calibration Error", f"An error occurred during calculation:\n{str(e)}")

    def save_calibration(self):
        if self.calibration_data is None:
            return

        out_file = self.edit_output_path.text()
        if not out_file:
            QMessageBox.warning(self, "Invalid Path", "Please provide a valid output file path.")
            return

        try:
            header_text = '1st row is calibrated time axis (in ps), 2nd is the pixel-dependence of the peak electric field.'
            
            # Save using arrays from calibration_data
            np.savetxt(
                out_file, 
                [self.calibration_data['calibrated_time'], self.calibration_data['normalized_intensity']], 
                header=header_text
            )
            QMessageBox.information(self, "Saved", f"Calibration saved successfully to:\n{out_file}")

        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save file:\n{str(e)}")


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
        
    window = CalibrationGUI()
    window.show()
    sys.exit(app.exec())
