#!/bin/bash
# Launches the 2D THz Temperature Scan GUI for data from the new acquisition program inside the "thz" conda environment.
# If that environment doesn't exist yet, double-click install_thz_env.command
# (in the main mcgillthz folder) once first.

LAUNCHER_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$LAUNCHER_DIR/_conda_env.sh"
thz_activate || { thz_pause; exit 1; }

cd "$LAUNCHER_DIR/../../GUIs" || exit 1
echo "Starting 2D THz Temperature Scan GUI (legacy version, new acquisition program)..."
streamlit run 2D_legacy/new_data/2DTempScanGUI.py

if [ $? -ne 0 ]; then
    echo ""
    echo "======================================================================="
    echo "ERROR: The 2D THz Temperature Scan GUI crashed or failed to start."
    echo "======================================================================="
    echo "Scroll up to see the error message. If a package is missing, run"
    echo "install_thz_env.command (in the main mcgillthz folder) to fix it."
    echo "======================================================================="
    thz_pause
fi
