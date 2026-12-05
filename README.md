# McGill THz Spectroscopy package

This package was made to facilitate the analysis of different types of THz spectroscopy experiments performed in McGill's Ultrafast THz Spectroscopy Lab, be it simple time-domain spectroscopy (TDS) experiments, or complex 2D data from optical pump-THz probe spectroscopy (TRTS) or 2D Coherent THz Spectroscopy (2D THz).

A full documentation is not yet available, but all functions are thoroughly described in the files they are defined. Combined with the tutorials in the *tutorials/* folder and the GUIs in the *GUIs/* folder, it should be more than enough to get you going in your analysis.

# Installation

1. Download all the files and extract them into a folder (like "mcgillthz/").
2. Install [Anaconda](https://www.anaconda.com/download) (or Miniconda), if you don't have it yet.
3. Double-click the installer in the main folder:
   - macOS: `install_thz_env.command`
   - Windows: `install_thz_env.bat`

The installer creates a conda environment called `thz` with every package the code needs (listed in `environment.yml`). If the environment already exists, it only installs whatever is missing, and if nothing is missing it changes nothing, so it is safe to run again at any time (e.g. after pulling an update that needs a new package).

The installer finds your Anaconda/Miniconda installation automatically. If it is installed somewhere unusual, set its folder (the output of `conda info --base`) as `CONDA_BASE` in `GUI-launchers/Mac/_conda_env.sh` (macOS) or `GUI-launchers/Windows/_conda_env.bat` (Windows).

Conda only installs Python itself; all other packages are installed with pip. This keeps the installation down to a few minutes on any conda version, including old Anaconda installations.

## Manual installation

If you'd rather set up the environment by hand:

```
conda env create -f environment.yml
conda activate thz
```

The main packages are:
- numpy, scipy, pandas, matplotlib - General
- tqdm - Progress bars
- PyWavelets - Continuous wavelet transforms
- Streamlit, Plotly, kaleido, fpdf2 - GUIs and their PDF reports
- JupyterLab, ipywidgets, ipympl - Tutorials and interactive plots in Jupyter notebooks

# Using the GUIs

All GUIs are built with Streamlit and live in the *GUIs/* folder. After running the installer once, double-click the GUI's launcher: `run_<GUI name>.command` in *GUI-launchers/Mac/*, or `run_<GUI name>.bat` in *GUI-launchers/Windows/*. Each launcher activates the `thz` environment and opens the GUI in your browser. To stop it, close the terminal window that opened with it.

| GUI | What it does |
|---|---|
| `TDSAnalysisGUI` | THz time-domain spectroscopy, in transmission or reflection: FFT, phase correction, transmission/reflection coefficients and response functions (refractive index, conductivity, ...). Reads lock-in `.d2*` files and 2D-THz camera data from both acquisition programs: it tells them apart by the file (`.npz` blocks and csv headers with `Time zero pixel` come from the new program) and asks for a calibration file only for the old program's data. |
| `TRTSAnalysisGUI` | Time-resolved THz spectroscopy: imports and averages raw pump-probe data, and extracts the photoinduced material response. |

The 2D THz GUIs come in two sets, one for each acquisition program:

* *GUIs/2D_new/* - for data taken with the new Python acquisition program (2DTHzCode, `thz2d`). Its files are already intensity-calibrated, and the scans exported from its post-processing tab (`PREFIX_avg_cor_AB.csv` ...) already have the leak removed, so these GUIs have no calibration or leak-subtraction step. They read the time axis and delays from the file header, and always load what is available: the leaked-background file (`PREFIX_..._bg.csv`, next to the data or in its `raw_files` folder) and the export's leak (`NAME_leak.csv`). The data are shown processed by default; tab 2 of `2DAnalysisGUI` can show them with the background and/or the leak still present, and can also remove a still background as the B2 window of the old GUIs (the NL averaged over τ in a rectangular window of lab probe time and τ, by default the last 2 ps and the last ps, removed from every delay). The program saves fractions of (I+ − I−)/(I+ + I−); they are converted to % on loading, as in the old data. On loading, `2DAnalysisGUI` asks for a time convention: *Steady nonlinearity* (as the old GUIs: a larger τ moves pulse A back in time, away from pulse B) or *Moving nonlinearity* (τ flipped, so pulse A and the nonlinear signal move to later probe times, and the probe time becomes t − τ so they stay put). Every following tab, and the batch / temperature / field GUIs through `analysis_config.json`, use the convention chosen. Launchers: `run_<GUI name>`.
* *GUIs/2D_old/* - for data taken with the old LabVIEW program. Launchers: `run_<GUI name>_old`.

| GUI | New | Old | What it does |
|---|---|---|---|
| `2DCalibrationGUI` | | ✓ | Generates the calibration file for the 2D THz setup (the new program calibrates while measuring). |
| `2DAverageGUI` | | ✓ | Batch phase-flip correction, averaging and merging of 2D THz scans (the new program does this in its post-processing tab). |
| `2DAnalysisGUI` | ✓ | ✓ | Full analysis of a single 2D THz scan: import, leaked-channel subtraction (old) or processed/unprocessed view (new), individual FFTs and THz-TDS, windowing, 2D FFT and filtering, with PDF report export. |
| `2DBatchAnalysisGUI` | ✓ | ✓ | Analyzes and compares a batch of 2D THz scans against any parameter. |
| `2DFieldScanGUI` | ✓ | ✓ | Compares 2D THz scans taken at different THz field strengths. |
| `2DTempScanGUI` | ✓ | ✓ | Compares 2D THz scans taken at different temperatures. |

The batch, field and temperature GUIs use the `analysis_config.json` that `2DAnalysisGUI` saves in the data folder. When you select every file of a folder in the new-data versions, they use one file set per scan: the exported average (`_avg_cor`) if there is one, then any other export, then the average (`_avg`), then the first repetition.

To open a GUI from a terminal instead, run it with Streamlit from the *GUIs/* folder:

```
conda activate thz
cd GUIs
streamlit run 2D_new/2DAnalysisGUI.py
```

# File Tree

In the *mcgillthz/* folder, the separate files are organized as follows:

- fft_utils.py - All Fourier transform related functions, including padding, wavelet transforms and more.
- import_utils.py - Functions to easily import experimental data, including error estimation and averaging.
- misc.py - Contains miscellaneous functions like a function to do Hilbert transform, calculate the Carrier Envelope phase (CEP) and to convert between response functions. Also includes physical constants.
- tds_analysis.py - All functions needed for time-domain spectroscopy, from determining the amplitude and phase of the transmission coefficient, to numerically find the complex refractive index.
- trts_analysis.py - All functions needed for 2D time-resolved THz spectroscopy.
- basic_plots.py - Basic functions to do quick standard plots and some interactive plots, including 2D color plots and plots with a slider to help visualizing different pump-probe time delays.
- twodim_analysis.py - All functions and classes needed to do 2D coherent THz spectroscopy (leak subtraction, windowing, 2D FFTs, filtering, calibration and channel-flip correction).
- thz2d_import.py - Reads 2D THz scans from the new acquisition program (`THzExpNew`, same structure as `THzExp`), including the leaked background and the export's leak, in %.
- scripts/ - Standalone scripts (frequency-domain averaging and 2D calibration) meant to be copied next to the data and edited.

The other folders are:

- *tutorials/* - Jupyter notebooks with all the essential steps for analyzing TDS, TRTS and 2D THz data, with example data in *tutorials/data/*. Open them with the `thz` environment (e.g. `conda activate thz` then `jupyter lab`).
- *GUIs/* - The Streamlit GUIs described above (2D ones in *2D_new/* and *2D_old/*).
- *GUI-launchers/* - Double-click launchers for the GUIs (*Mac/* and *Windows/*), plus the helper scripts the launchers and installer share.
- `environment.yml` - The list of packages in the `thz` environment. If you add a package here, also add it to `GUI-launchers/_check_env.py` so the installer can detect when it is missing.

# To-Do:

- Make documentation, at least detailing the physics and numerical methods behind the code.
- Choose license.
