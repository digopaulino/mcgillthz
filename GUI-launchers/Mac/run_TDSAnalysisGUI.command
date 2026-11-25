#!/bin/bash
# Launches the TDS Analysis GUI inside the "thz" conda environment.
# If that environment doesn't exist yet, double-click install_thz_env.command
# (in the main mcgillthz folder) once first.

LAUNCHER_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$LAUNCHER_DIR/_conda_env.sh"
thz_activate || { thz_pause; exit 1; }

cd "$LAUNCHER_DIR/../../GUIs" || exit 1
echo "Starting TDS Analysis GUI..."
streamlit run TDSAnalysisGUI.py

if [ $? -ne 0 ]; then
    echo ""
    echo "======================================================================="
    echo "ERROR: The TDS Analysis GUI crashed or failed to start."
    echo "======================================================================="
    echo "Scroll up to see the error message. If a package is missing, run"
    echo "install_thz_env.command (in the main mcgillthz folder) to fix it."
    echo "======================================================================="
    thz_pause
fi
