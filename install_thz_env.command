#!/bin/bash
# =======================================================================
# mcgillthz installer (macOS)
#
# Double-click this file to set up the "thz" conda environment with every
# package mcgillthz, its GUIs and its tutorials need (see environment.yml).
#   - If the environment doesn't exist, it is created.
#   - If it exists but packages are missing, they are installed.
#   - If everything is already there, nothing is changed.
# The launchers in GUI-launchers/Mac/ all run inside this environment.
#
# Requires Anaconda or Miniconda: https://www.anaconda.com/download
# =======================================================================

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR" || exit 1
source "GUI-launchers/Mac/_conda_env.sh"

fail() {
    echo ""
    echo "======================================================================="
    echo "ERROR: $1"
    echo "======================================================================="
    echo "Scroll up to see conda's message. Check your internet connection and"
    echo "try again; if it keeps failing, you can delete the environment with"
    echo "    conda env remove -n $THZ_ENV_NAME"
    echo "and run this installer again for a clean install."
    echo "======================================================================="
    thz_pause
    exit 1
}

echo "======================================================================="
echo " mcgillthz installer: \"$THZ_ENV_NAME\" conda environment"
echo "======================================================================="

thz_init_conda || { thz_pause; exit 1; }
echo "Using conda from: $(conda info --base)"
echo ""

# Use the faster libmamba solver when this conda has it (the default since
# conda 23.10); otherwise conda's "classic" solver is used.
SOLVER_ARGS=()
if conda env create --help 2>/dev/null | grep -q libmamba; then
    SOLVER_ARGS=(--solver=libmamba)
fi

if thz_env_exists; then
    echo "Found the \"$THZ_ENV_NAME\" environment. Checking its packages..."
    conda activate "$THZ_ENV_NAME" || fail "Could not activate \"$THZ_ENV_NAME\"."
    if python GUI-launchers/_check_env.py; then
        echo ""
        echo "Everything is already installed. Nothing to do."
        echo "You can now use the launchers in the GUI-launchers/Mac folder."
        thz_pause
        exit 0
    fi
    conda deactivate
    echo ""
    echo "Installing the missing packages (this can take a few minutes)..."
    conda env update -n "$THZ_ENV_NAME" -f environment.yml "${SOLVER_ARGS[@]}" \
        || fail "Could not update the \"$THZ_ENV_NAME\" environment."
else
    echo "The \"$THZ_ENV_NAME\" environment does not exist yet. Creating it"
    echo "(this downloads ~500 MB and can take a few minutes)..."
    echo ""
    conda env create -n "$THZ_ENV_NAME" -f environment.yml "${SOLVER_ARGS[@]}" \
        || fail "Could not create the \"$THZ_ENV_NAME\" environment."
fi

echo ""
echo "Verifying the installation..."
conda activate "$THZ_ENV_NAME" || fail "Could not activate \"$THZ_ENV_NAME\"."
python GUI-launchers/_check_env.py \
    || fail "Some packages are still missing after the installation."

echo ""
echo "======================================================================="
echo " Done! The \"$THZ_ENV_NAME\" environment is ready."
echo " You can now use the launchers in the GUI-launchers/Mac folder."
echo "======================================================================="
thz_pause
