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

## 2D THz GUIs

Two GUIs analyze 2D THz scans of the new Python acquisition program (2DTHzCode, `thz2d`). They work as the TDS and TRTS GUIs: the data are chosen and loaded in the sidebar, every tab updates live (each step is cached and only recalculated when its inputs change), and the fits run live as their settings change.

| GUI | What it does |
|---|---|
| `2DAnalysisGUI` | One scan, in 10 tabs: **1** time-domain maps of A, B, AB and NL, traces at one delay, pulse and NL amplitudes against τ; **2** leaked background and pulse-A leak (present or removed), still-background removal; **3** linear THz-TDS of pulses A and B (spectra, transmission or reflection against a reference block `.npz` or scan, absorption or n and α) with peak fits of the absorption; **4** 2D window; **5** 2D FFT (amplitude, real, imaginary, phase; normalized by the spectrum of pulse A or B with a noise floor), time-frequency map, projections; **6** cross sections along any lines, with peak fits; **7** peak widths: cuts through a 2D peak along ν_t, ν_τ, the diagonal and the anti-diagonal, fitted with Lorentzian, Gaussian or pseudo-Voigt line shapes (FWHM, homogeneous T₂); **8** Gaussian filter of one peak: filtered maps, spectra at chosen delays, kinetics, and decay fits (mono-/bi-exponential, stretched exponential, damped oscillation, with Γ = 1/(πτ)); **9** χ explorer (wave-mixing terms of χ(2) … χ(7) on the 2D spectrum); **10** HTML / PDF report and export of the processed data (`.npz`). |
| `2DBatchAnalysisGUI` | A series of scans against **temperature, field, polarization or any other parameter** (chosen in the sidebar; the value of each scan is read from its file name, e.g. `10K`, `A50_B100`, `45deg`, and can be edited). Every scan is processed as in `2DAnalysisGUI`, with the same settings. Tabs: overview (summary, maps, grid of 2D spectra), cross sections (overlays, cut-vs-parameter map, band values), peak fits of the same curve of every scan (2D cut, projections, NL spectrum, filtered spectrum, linear absorption; optionally chained from scan to scan), filter dynamics with decay fits of every scan (optionally tracking a shifting peak), linear THz-TDS, and **Compare Parameters**: every extracted or fitted quantity against the parameter or against each other (polar plot for polarization), with trend fits suited to the dependence (power law, order parameter, Arrhenius, Bose–Einstein, anharmonic decay, Curie–Weiss, cos 2θ, ...). |

The 2D files of the new program are already intensity-calibrated, and the scans exported from its post-processing tab (`PREFIX_avg_cor_AB.csv` ...) already have the leak removed. The GUIs read the time axis and delays from the file header, and load what is available: the leaked-background file (`PREFIX_..._bg.csv`, next to the data or in its `raw_files` folder) and the export's leak (`NAME_leak.csv`). The program saves fractions of (I+ − I−)/(I+ + I−); they are converted to % on loading. On loading you choose the time zeros (largest |AB| or the header) and a time convention: *Steady nonlinearity* (a larger τ moves pulse A back in time, away from pulse B) or *Moving nonlinearity* (τ flipped, so pulse A and the nonlinear signal move to later probe times, and the probe time becomes t − τ so they stay put).

Both GUIs keep their parameters in `analysis_config.json` in the data folder (💾 Save Config / 📂 Load Config in the sidebar; loaded automatically with the data), so the batch GUI processes a series exactly as the single-scan analysis was set up. The file keeps the keys of the earlier 2D GUIs, so their configs still load; values tied to the time convention (time and delay ranges, windows, filter centres) are only loaded for data in the same convention. When several file sets of a scan are in a folder, the GUIs prefer the exported average (`_avg_cor`), then any other export, then the average (`_avg`), then the first repetition. The fit functions they use are in `mcgillthz/twodim_fits.py`.

### Legacy 2D GUIs

The earlier 2D GUIs are kept in *GUIs/2D_legacy/*:

* *2D_legacy/new_data/* - the first GUIs for the new acquisition program (`2DAnalysisGUI`, `2DBatchAnalysisGUI`, `2DFieldScanGUI`, `2DTempScanGUI`). Launchers: `run_<GUI name>_legacy`.
* *2D_legacy/old_data/* - the GUIs for data taken with the old LabVIEW program, which the new GUIs do not read: `2DCalibrationGUI` (calibration file of the setup), `2DAverageGUI` (phase-flip correction, averaging and merging), `2DAnalysisGUI`, `2DBatchAnalysisGUI`, `2DFieldScanGUI` and `2DTempScanGUI`. Launchers: `run_<GUI name>_old`.

To open a GUI from a terminal instead, run it with Streamlit from the *GUIs/* folder:

```
conda activate thz
cd GUIs
streamlit run 2DAnalysisGUI.py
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
- twodim_fits.py - Fits for 2D THz analysis: multi-peak line shapes (Lorentzian, Gaussian, pseudo-Voigt) for peak positions and widths, decays (exponentials, stretched exponential, damped oscillation) for dynamics, and trends of a fit parameter against temperature, field or angle.
- scripts/ - Standalone scripts (frequency-domain averaging and 2D calibration) meant to be copied next to the data and edited.

The other folders are:

- *tutorials/* - Jupyter notebooks with all the essential steps for analyzing TDS, TRTS and 2D THz data, with example data in *tutorials/data/*. Open them with the `thz` environment (e.g. `conda activate thz` then `jupyter lab`).
- *GUIs/* - The Streamlit GUIs described above (`gui2d_common.py` holds the code shared by the two 2D GUIs; the earlier 2D GUIs are in *2D_legacy/*).
- *GUI-launchers/* - Double-click launchers for the GUIs (*Mac/* and *Windows/*), plus the helper scripts the launchers and installer share.
- `environment.yml` - The list of packages in the `thz` environment. If you add a package here, also add it to `GUI-launchers/_check_env.py` so the installer can detect when it is missing.

# To-Do:

- Make documentation, at least detailing the physics and numerical methods behind the code.
- Choose license.
