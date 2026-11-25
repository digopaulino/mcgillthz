# Shared helper for the macOS .command launchers and install_thz_env.command.
# It is sourced by those scripts; don't run it on its own.
#
# It finds your Anaconda/Miniconda installation automatically. If it can't,
# set CONDA_BASE below to that folder (e.g. "$HOME/anaconda3"). You can find it
# by opening a terminal and running:  conda info --base
CONDA_BASE=""

THZ_ENV_NAME="thz"

# Keeps the Terminal window open so error messages can be read.
thz_pause() {
    echo ""
    read -r -p "Press [Enter] to close this window..."
}

# Prints the conda base folder, or returns 1 if none is found.
thz_find_conda_base() {
    local candidate
    local candidates=()

    [ -n "$CONDA_BASE" ] && candidates+=("$CONDA_BASE")
    # Set by "conda init" in the login shell that opened this window
    [ -n "$CONDA_EXE" ] && candidates+=("$(dirname "$(dirname "$CONDA_EXE")")")
    if command -v conda >/dev/null 2>&1; then
        candidates+=("$(conda info --base 2>/dev/null)")
    fi
    candidates+=(
        "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/mambaforge"
        "$HOME/opt/anaconda3" "$HOME/opt/miniconda3"
        "/opt/anaconda3" "/opt/miniconda3" "/opt/miniforge3"
        "/opt/homebrew/anaconda3" "/opt/homebrew/Caskroom/miniconda/base"
        "/opt/homebrew/Caskroom/miniforge/base"
        "/usr/local/anaconda3" "/usr/local/miniconda3"
        "/usr/local/Caskroom/miniconda/base" "/usr/local/Caskroom/miniforge/base"
    )

    for candidate in "${candidates[@]}"; do
        if [ -n "$candidate" ] && [ -f "$candidate/etc/profile.d/conda.sh" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

# Makes the "conda" command (including "conda activate") usable in this script.
thz_init_conda() {
    local base
    if ! base="$(thz_find_conda_base)"; then
        echo "======================================================================="
        echo "ERROR: Could not find an Anaconda/Miniconda installation."
        echo "======================================================================="
        echo "Install Anaconda (https://www.anaconda.com/download) or Miniconda, then"
        echo "try again. If it is already installed in an unusual place, open"
        echo "GUI-launchers/Mac/_conda_env.sh in a text editor and set CONDA_BASE to the"
        echo "output of:  conda info --base"
        echo "======================================================================="
        return 1
    fi
    # shellcheck disable=SC1091
    source "$base/etc/profile.d/conda.sh"
}

# Returns 0 if the thz environment exists.
thz_env_exists() {
    conda env list | awk '{print $1}' | grep -qx "$THZ_ENV_NAME"
}

# Initializes conda and activates the thz environment.
thz_activate() {
    thz_init_conda || return 1
    if ! thz_env_exists || ! conda activate "$THZ_ENV_NAME"; then
        echo "======================================================================="
        echo "ERROR: The \"$THZ_ENV_NAME\" conda environment was not found."
        echo "======================================================================="
        echo "Run install_thz_env.command (in the main mcgillthz folder) once to"
        echo "create it, then try this launcher again."
        echo "======================================================================="
        return 1
    fi
}
