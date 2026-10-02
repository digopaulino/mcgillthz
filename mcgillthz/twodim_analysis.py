import numpy as np      # type: ignore
import pandas as pd     # type:ignore
from scipy.optimize import minimize, curve_fit         # type: ignore
from scipy.interpolate import PchipInterpolator, RectBivariateSpline, RegularGridInterpolator  # type: ignore
from scipy.signal import hilbert, find_peaks
from tqdm import tqdm           # type: ignore
from numpy.fft import fft2, fftshift, fftfreq, ifftshift   # type: ignore



from .fft_utils import *
from .import_utils import *
from .basic_plots import *

def get_2d_metadata(filename):
    with open(filename, 'r') as f:
        line = f.readline().strip()

    # Split by commas and extract values
    fields = line.split(',')

    # Map to desired keys
    metadata = {
        "scans": int(fields[0].split(':')[1]),
        "step": float(fields[1].split(':')[1]) / 1000,  # convert fs → ps
        "averaging_time": float(fields[2].split(':')[1]),
        "time_cal": float(fields[3].split(':')[1]),
        "stage1": float(fields[4].split(':')[1]),
        "stage2": float(fields[5].split(':')[1]),
        "notes": fields[6].split(':', 1)[1].strip()  # Keep entire notes string
    }

    return metadata


def fit_leak_NL(NL_df, A_df, tau_min, tau_max, t_min, t_max, C0=1e-3, tau_step=None):
    ts = NL_df['time'].values
    if tau_step is not None:
        zero_idx = np.argmin(np.abs(NL_df.columns[1:].astype(float)))
        taus = (np.arange(len(NL_df.columns) - 1) - zero_idx) * tau_step
    else:
        taus = NL_df.columns[1:].astype(float)  

    t_region = (ts > t_min) & (ts < t_max)
    tau_region = (taus > tau_min) & (taus < tau_max)
    mask_2d = t_region[:, np.newaxis] & tau_region[np.newaxis, :]

    E_NL = NL_df.drop(columns='time')
    red_NL = E_NL.values[mask_2d].copy()
    
    E_A = A_df.drop(columns='time')
    red_A = E_A.values[mask_2d].copy()

    hilb_A = np.imag(hilbert(E_A, axis=0))
    red_hilb = hilb_A[mask_2d].copy()
    
    def leak_residual(params, NL_w_leak, A_field, A_imag):
        C_re , C_im = params
        simulated_blank = C_re * A_field - C_im * A_imag 
        error = np.sum((NL_w_leak - simulated_blank)**2)
        return error
    
    result = minimize(leak_residual, [C0,0], args=(red_NL.flatten(), red_A.flatten(), red_hilb.flatten()), method='Powell')

    C_re_opt, C_im_opt = result.x

    C_amp = np.sqrt(C_re_opt**2 + C_im_opt**2)
    C_phase = np.arctan2(C_im_opt, C_re_opt)
    # print(f"Complex C Optimized -> Amplitude: {C_amp:.4f}, Phase: {C_phase:.4f} rad")


    no_bg_data = E_NL - (C_re_opt * E_A - C_im_opt * hilb_A)
    
    df_out = pd.DataFrame(no_bg_data, columns=NL_df.columns[1:])
    df_out.insert(0, 'time', ts)
    return df_out, [C_amp, C_phase]


def subtract_leak_NL(df, tau_min, tau_max, t_min, t_max, tau_step=None, corner_taper=True):
    """
    Removes a delay-dependent leakage signal (e.g., pump scatter or EOS artifacts)
    by averaging the signal in a shifted time coordinate frame.

    This method isolates features that move linearly with the delay (tau) by:
    1. Selecting data within a specified time/delay window in the unshifted laboratory frame.
    2. Shifting the data (and the window mask) for each delay step so that the feature becomes stationary.
    3. Averaging the valid data points for each shifted time to compute the mean leakage profile.
       Optionally applies a cosine taper in the transposed frame to suppress noise from the
       upper-right and lower-left corners of the rectangular lab-frame window, where only a
       reduced number of tau columns contribute to the average.
    4. Shifting the calculated mean profile back to the original coordinate system.
    5. Subtracting this reconstructed background from the original data.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe with 'time' column and tau delays as column headers.
    tau_min : float
        The minimum excitation delay (tau) to include in the averaging window.
    tau_max : float
        The maximum excitation delay (tau) to include in the averaging window.
    t_min : float
        The lower bound of the time window in the *unshifted* (laboratory) coordinate system.
    t_max : float
        The upper bound of the time window in the *unshifted* (laboratory) coordinate system.
    tau_step : float, optional
        If provided, overrides the tau axis by computing it from the column index and this step.
    corner_taper : bool, optional
        If True (default), applies a cosine taper in the transposed coordinate frame to the
        rows where count_valid < count_max. This suppresses the noise introduced by the
        upper-right and lower-left corners of the rectangular lab-frame selection window,
        where only a few tau columns overlap and the average is noisy. The taper is a
        half-cosine that smoothly goes from 0 (at count_valid=0) to 1 (at count_valid=count_max).

    Returns
    -------
    df_out : pandas.DataFrame
        The 2D spectroscopy data with the calculated leakage background subtracted.
        Structured exactly like the input df.
    """

    ts = df['time'].values
    if tau_step is not None:
        zero_idx = np.argmin(np.abs(df.columns[1:].astype(float)))
        taus = (np.arange(len(df.columns) - 1) - zero_idx) * tau_step
    else:
        taus = df.columns[1:].astype(float)
    data = df.drop(columns='time').values

    t_step = ts[1] - ts[0]

    # Define mask in unshifted (laboratory) frame
    tau_region = (taus > tau_min) & (taus < tau_max)
    t_region = (ts > t_min) & (ts < t_max)
    mask_2d = t_region[:, np.newaxis] & tau_region[np.newaxis, :]

    shifted_data = np.zeros_like(data)
    shifted_mask = np.zeros_like(mask_2d, dtype=bool)

    for j, tau in enumerate(taus):
        shift_indices = int(round(tau / t_step))
        column_data = data[:, j]
        column_mask = mask_2d[:, j]

        if shift_indices > 0:
            # Shift down (forward in time)
            shifted_data[:, j] = np.roll(column_data, shift_indices)
            shifted_data[:shift_indices, j] = 0

            shifted_mask[:, j] = np.roll(column_mask, shift_indices)
            shifted_mask[:shift_indices, j] = False
        elif shift_indices < 0:
            # Shift up (backward in time)
            shifted_data[:, j] = np.roll(column_data, shift_indices)
            shifted_data[shift_indices:, j] = 0

            shifted_mask[:, j] = np.roll(column_mask, shift_indices)
            shifted_mask[shift_indices:, j] = False
        else:
            shifted_data[:, j] = column_data
            shifted_mask[:, j] = column_mask

    # Calculate masked average over valid tau columns
    sum_valid = np.sum(shifted_data * shifted_mask, axis=1)
    count_valid = np.sum(shifted_mask, axis=1)

    avg_leak = np.zeros_like(ts)
    valid_rows = count_valid > 0
    avg_leak[valid_rows] = sum_valid[valid_rows] / count_valid[valid_rows]

    # --- Corner taper in the transposed (shifted) coordinate frame ---
    # In the transposed frame, the rectangular lab-frame window maps to a parallelogram.
    # The count_valid profile is trapezoidal: it ramps up on the lower-left corner,
    # stays flat at count_max in the center, then ramps back down at the upper-right corner.
    # We apply a half-cosine taper that smoothly weights the avg_leak to 0 wherever
    # count_valid < count_max, suppressing the noisy corner contributions without a
    # hard discontinuity.
    if corner_taper:
        count_max = np.max(count_valid)
        if count_max > 1:
            # Normalized fill fraction in [0, 1]; 0 for empty rows, 1 for fully-filled rows
            fill_fraction = np.where(valid_rows, count_valid / count_max, 0.0)
            # Half-cosine taper: w = 0.5 * (1 - cos(pi * fill_fraction))
            # => 0 when fill_fraction=0, 1 when fill_fraction=1
            corner_weight = 0.5 * (1.0 - np.cos(np.pi * fill_fraction))
            avg_leak *= corner_weight

    # Shift back to subtract
    shifted_background = np.zeros_like(data)
    for j, tau in enumerate(taus):
        shift_indices = int(round(-tau / t_step))
        column_background = np.roll(avg_leak, shift_indices)

        if shift_indices > 0:
            column_background[:shift_indices] = 0
        elif shift_indices < 0:
            column_background[shift_indices:] = 0

        shifted_background[:, j] = column_background

    no_bg_data = data - shifted_background

    df_out = pd.DataFrame(no_bg_data, columns=df.columns[1:])
    df_out.insert(0, 'time', ts)
    return df_out



def fit_chi2_NL(NL_df, A_df, B_df, tau_min, tau_max, t_min, t_max, C0=5e-4, method='Powell'):
    ts = NL_df['time'].values
    taus = NL_df.columns[1:].astype(float)  

    t_region = (ts > t_min) & (ts < t_max)
    tau_region = (taus > tau_min) & (taus < tau_max)
    mask_2d = t_region[:, np.newaxis] & tau_region[np.newaxis, :]

    E_NL = NL_df.drop(columns='time')
    red_NL = E_NL.values[mask_2d].copy()
    
    E_A = A_df.drop(columns='time')
    E_B = B_df.drop(columns='time')

    # Chi2 field term
    S = E_A * E_B
    hilb_S = np.imag(hilbert(S, axis=0))

    red_S = S.values[mask_2d].copy()
    red_hilb = hilb_S[mask_2d].copy()
    
    def leak_residual(params, NL_signal, S_term, S_hilb):
        C_re , C_im = params
        simulated_blank = C_re * S_term - C_im * S_hilb
        error = np.sum((NL_signal - simulated_blank)**2)
        return error
    
    result = minimize(leak_residual, [C0,0], args=(red_NL.flatten(), red_S.flatten(), red_hilb.flatten()), method=method)

    C_re_opt, C_im_opt = result.x

    C_amp = np.sqrt(C_re_opt**2 + C_im_opt**2)
    C_phase = np.arctan2(C_im_opt, C_re_opt)
    print(f"Complex C Optimized -> Amplitude: {C_amp:.4f}, Phase: {C_phase:.4f} rad")


    sim_data = (C_re_opt * S - C_im_opt * hilb_S)
    
    df_out = pd.DataFrame(sim_data, columns=NL_df.columns[1:])
    df_out.insert(0, 'time', ts)
    return df_out, [C_amp, C_phase]    


def fit_chi23_NL(NL_df, A_df, B_df, tau_min, tau_max, t_min, t_max, C1=5e-6, C2=1e-4, C3=1e-4, method='Powell'):
    ts = NL_df['time'].values
    taus = NL_df.columns[1:].astype(float)  

    t_region = (ts > t_min) & (ts < t_max)
    tau_region = (taus > tau_min) & (taus < tau_max)
    mask_2d = t_region[:, np.newaxis] & tau_region[np.newaxis, :]

    E_NL = NL_df.drop(columns='time')
    red_NL = E_NL.values[mask_2d].copy()
    
    E_A = A_df.drop(columns='time')
    E_B = B_df.drop(columns='time')

    # Chi2 field term
    S1 = E_A * E_B
    hilb_S1 = np.imag(hilbert(S1, axis=0))

    # Chi3 field terms
    S2 = E_A * E_B**2
    hilb_S2 = np.imag(hilbert(S2, axis=0))

    S3 = E_A**2 * E_B
    hilb_S3 = np.imag(hilbert(S3, axis=0))

    red_S1 = S1.values[mask_2d].copy()
    red_S2 = S2.values[mask_2d].copy()
    red_S3 = S3.values[mask_2d].copy()
    red_hilb1 = hilb_S1[mask_2d].copy()
    red_hilb2 = hilb_S2[mask_2d].copy()
    red_hilb3 = hilb_S3[mask_2d].copy()
    
    def leak_residual(params, NL_signal, S1, S1_hilb, S2, S2_hilb, S3, S3_hilb):
        C1_re , C1_im, C2_re, C2_im, C3_re, C3_im = params
        simulated_blank = (C1_re * S1 - C1_im * S1_hilb) + (C2_re * S2 - C2_im * S2_hilb) + + (C3_re * S3 - C3_im * S3_hilb)
        error = np.sum((NL_signal - simulated_blank)**2)
        return error
    
    result = minimize(leak_residual, [C1,0, C2, 0, C3, 0], 
        args=(red_NL.flatten(), red_S1.flatten(), red_hilb1.flatten(), red_S2.flatten(), red_hilb2.flatten(), red_S3.flatten(), red_hilb3.flatten()), 
        method=method)

    C1_re_opt , C1_im_opt, C2_re_opt, C2_im_opt, C3_re_opt, C3_im_opt  = result.x

    print(f'''C1 EA EB + C2 EA EB^2 + C3 EA^2 EB
C1: Amplitude = {np.sqrt(C1_re_opt**2 + C1_im_opt**2):.2e}, Phase = {np.arctan2(C1_im_opt, C1_re_opt):.2f} rad
C2: Amplitude = {np.sqrt(C2_re_opt**2 + C2_im_opt**2):.2e}, Phase = {np.arctan2(C2_im_opt, C2_re_opt):.2f} rad
C3: Amplitude = {np.sqrt(C3_re_opt**2 + C3_im_opt**2):.2e}, Phase = {np.arctan2(C3_im_opt, C3_re_opt):.2f} rad''')
    

    sim_data = (C1_re_opt * S1 - C1_im_opt * hilb_S1) + (C2_re_opt * S2 - C2_im_opt * hilb_S2) + + (C3_re_opt * S3 - C3_im_opt * hilb_S3)

    
    df_out = pd.DataFrame(sim_data, columns=NL_df.columns[1:])
    df_out.insert(0, 'time', ts)
    return df_out, result.x  

def fit_leakchi23_NL(NL_df, A_df, B_df, tau_min, tau_max, t_min, t_max, C0=1e-4, C1=5e-4, C2=1e-4, C3=1e-4, method='Powell'):
    ts = NL_df['time'].values
    taus = NL_df.columns[1:].astype(float)  

    t_region = (ts > t_min) & (ts < t_max)
    tau_region = (taus > tau_min) & (taus < tau_max)
    mask_2d = t_region[:, np.newaxis] & tau_region[np.newaxis, :]

    E_NL = NL_df.drop(columns='time')
    red_NL = E_NL.values[mask_2d].copy()
    
    E_A = A_df.drop(columns='time')
    E_B = B_df.drop(columns='time')

    # leak term
    EA = E_A*E_A
    hilb_EA = np.imag(hilbert(EA, axis=0))

    # Chi2 field term
    S1 = E_A * E_B
    hilb_S1 = np.imag(hilbert(S1, axis=0))

    # Chi3 field terms
    S2 = E_A * E_B**2
    hilb_S2 = np.imag(hilbert(S2, axis=0))

    S3 = E_A**2 * E_B
    hilb_S3 = np.imag(hilbert(S3, axis=0))


    red_EA = EA.values[mask_2d].copy()
    red_hilbA = hilb_EA[mask_2d].copy()
    red_S1 = S1.values[mask_2d].copy()
    red_S2 = S2.values[mask_2d].copy()
    red_S3 = S3.values[mask_2d].copy()
    red_hilb1 = hilb_S1[mask_2d].copy()
    red_hilb2 = hilb_S2[mask_2d].copy()
    red_hilb3 = hilb_S3[mask_2d].copy()
    
    def leak_residual(params, NL_signal, EA, EA_hilb, S1, S1_hilb, S2, S2_hilb, S3, S3_hilb):
        C0_re , C0_im, C1_re , C1_im, C2_re, C2_im, C3_re, C3_im = params
        simulated_blank = (C0_re * EA - C0_im * EA_hilb) + (C1_re * S1 - C1_im * S1_hilb) + (C2_re * S2 - C2_im * S2_hilb) + + (C3_re * S3 - C3_im * S3_hilb)
        error = np.sum((NL_signal - simulated_blank)**2)
        return error
    
    result = minimize(leak_residual, [C0,0, C1,0, C2, 0, C3, 0], 
        args=(red_NL.flatten(), red_EA.flatten(), red_hilbA.flatten(), red_S1.flatten(), red_hilb1.flatten(), red_S2.flatten(), red_hilb2.flatten(), red_S3.flatten(), red_hilb3.flatten()), 
        method=method)

    C0_re_opt , C0_im_opt, C1_re_opt , C1_im_opt, C2_re_opt, C2_im_opt, C3_re_opt, C3_im_opt  = result.x

    print(f'''C0 EA + C1 EA EB + C2 EA EB^2 + C3 EA^2 EB
C0: Amplitude = {np.sqrt(C0_re_opt**2 + C0_im_opt**2):.2e}, Phase = {np.arctan2(C0_im_opt, C0_re_opt):.2f} rad
C1: Amplitude = {np.sqrt(C1_re_opt**2 + C1_im_opt**2):.2e}, Phase = {np.arctan2(C1_im_opt, C1_re_opt):.2f} rad
C2: Amplitude = {np.sqrt(C2_re_opt**2 + C2_im_opt**2):.2e}, Phase = {np.arctan2(C2_im_opt, C2_re_opt):.2f} rad
C3: Amplitude = {np.sqrt(C3_re_opt**2 + C3_im_opt**2):.2e}, Phase = {np.arctan2(C3_im_opt, C3_re_opt):.2f} rad''')
    

    sim_data = (C0_re_opt * EA - C0_im_opt * hilb_EA) + (C1_re_opt * S1 - C1_im_opt * hilb_S1) \
                    + (C2_re_opt * S2 - C2_im_opt * hilb_S2) + + (C3_re_opt * S3 - C3_im_opt * hilb_S3)
    
    df_out = pd.DataFrame(sim_data, columns=NL_df.columns[1:])
    df_out.insert(0, 'time', ts)
    return df_out, result.x  


def subtract_still_leak_NL(df, tau_min, tau_max, t_min, t_max, tau_step=None):
    """
    Removes a leakage signal in the pulse that's still (e.g., pump scatter or EOS artifacts) 
    by averaging the signal.

    This method isolates features that move linearly with the delay (tau) by:
    1. Averaging the signal within a specified window (defined by tau_min/max and t_min/max) 
    to compute the mean leakage profile.
    2. Subtracting this reconstructed background from the original data.

    Parameters
    ----------
    tau_min : float
        The minimum excitation delay (tau) to include in the averaging window.
    tau_max : float
        The maximum excitation delay (tau) to include in the averaging window.
    t_min : float
        The lower bound of the time window in the *shifted* coordinate system. 
        The averaging window includes times where t > t_min - tau.
    t_max : float
        Defines the upper bound of the time window in the *shifted* coordinate system. 
        The averaging window includes times where t > t_max - tau.
        
        Note: The effective window in the shifted frame is [-t_max, t_min].
        In the laboratory frame, this corresponds to a window of [(-t_max - tau), (t_min - tau)].

    Returns
    -------
    no_bg_data : ndarray
        The 2D spectroscopy data with the calculated leakage background subtracted. 
        Shape matches the original data input.
    """

    ts = df['time'].values
    if tau_step is not None:
        zero_idx = np.argmin(np.abs(df.columns[1:].astype(float)))
        taus = (np.arange(len(df.columns) - 1) - zero_idx) * tau_step
    else:
        taus = df.columns[1:].astype(float)
    data = df.drop(columns='time').values

    tau_region = (taus > tau_min) & (taus < tau_max)
    t_region = (ts > t_min) & (ts < t_max)
    mask_2d = t_region[:, np.newaxis] & tau_region[np.newaxis, :]


    leak_filter = data.copy()
    leak_filter[~mask_2d] = 0
    avg_leak = np.mean(leak_filter[:, tau_region], axis=1)  # Makes array that has only average leak signal 

    leaked_background = np.zeros_like(data)
    for j in range(len(taus)):
        leaked_background[:, j] = avg_leak

    no_bg_data = data - leaked_background
    
    df_out = pd.DataFrame(no_bg_data, columns=df.columns[1:])
    df_out.insert(0, 'time', ts)
    
    return df_out






def cosine_taper_window(M, flat_start, flat_end, rise_start=0, fall_end=None):
    """
    Generates a 1D window with a flat center, cosine-tapered edges, and 
    optional zero-padding (dead zones) at the start and end.

    Shape:
    [0...0] -> [Rise] -> [Flat (1.0)] -> [Fall] -> [0...0]

    Parameters:
    - M (int): Total length of the window.
    - flat_start (int): Index where the Rise ends and Flat region begins.
    - flat_end (int): Index where the Flat region ends and Fall begins.
    - rise_start (int, optional): Index where the Rise begins. 
                                  Indices 0 to rise_start will be 0. 
                                  Default is 0.
    - fall_end (int, optional): Index where the Fall ends. 
                                Indices from fall_end to M will be 0. 
                                Default is M.

    Returns:
    - window (ndarray): The constructed window of length M.
    """
    window = np.zeros(M)
    if fall_end is None:
        fall_end = M

    # Ensure specified values don't exceed bounds if the window is wider than the data
    rise_start = max(0, rise_start)
    fall_end = min(M, fall_end)
    flat_start = max(0, min(M, flat_start))
    flat_end = max(0, min(M, flat_end))

    window[flat_start:flat_end] = 1.0   # Flat region

    # --- 2. Rise Region (Left) ---
    rise_len = flat_start - rise_start
    if rise_len > 0:
        theta = np.linspace(0, np.pi, rise_len, endpoint=False) 
        window[rise_start:flat_start] = 0.5 * (1 - np.cos(theta))

    # --- 3. Fall Region (Right) ---
    fall_len = fall_end - flat_end
    if fall_len > 0:
        theta = np.linspace(0, np.pi, fall_len, endpoint=False)
        window[flat_end:fall_end] = 0.5 * (1 + np.cos(theta))

    return window





def window_2d(df, t_window=('tukey', 0.3), flat_tau_start=0, flat_tau_end=1, min_tau=-np.inf, 
              max_tau=np.inf, min_time=-np.inf, max_time=np.inf,
              subtract_baseline=False, t_base_min=-np.inf, t_base_max=-np.inf):
    """
    Applies a 2D window to spectroscopy data using a standard window for the probe axis
    and a variable-support cosine taper for the delay axis.

    This function generates a 2D mask by computing the outer product of two 1D windows:
    1. Probe Time (t): Uses a standard window function (e.g., Tukey) via scipy.signal.
    2. Excitation Delay (tau): Uses a custom asymmetric cosine window defined by 
       physical time coordinates.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing the 2D dataset. 
        - Column 0: Probe time ('time').
        - Columns 1..N: Excitation delays (tau).
    t_window : str, float, or tuple, optional
        Window type for the probe time axis passed to `scipy.signal.get_window`.
        Default is ('tukey', 0.3).
    flat_tau_start : float
        The delay time (tau) where the window reaches full amplitude (1.0).
        Defines the end of the rising edge.
    flat_tau_end : float
        The delay time (tau) where the window begins to decay from full amplitude.
        Defines the start of the falling edge.
    min_tau : float, optional
        The delay time (tau) where the window starts rising from 0.
        Data corresponding to tau < min_tau will be zeroed out. 
        Default is -inf (uses the first index).
    max_tau : float, optional
        The delay time (tau) where the window finishes decaying to 0.
        Data corresponding to tau > max_tau will be zeroed out.
        Default is inf (uses the last index).
    min_time : float, optional
        The minimum probe time to be included in the window.
        Default is the minimum time in the dataset.
    max_time : float, optional
        The maximum probe time to be included in the window.
        Default is the maximum time in the dataset.
    subtract_baseline : bool
        If True, a baseline is subtracted from each delay time.
        This is calculated as the average value for t_base_min < t < t_base_max.
    t_base_min : float, optional
        The minimum probe time that will be considered when calculating the baseline.
    t_base_max : float, optional
        The maximum probe time that will be considered when calculating the baseline.

    Returns
    -------
    windowed_data : numpy.ndarray
        The 2D array of data (excluding the time column) multiplied by the 
        generated 2D window. Shape corresponds to the values in `df`.
    
    Notes
    -----
    The function converts the provided physical time constants (min_tau, flat_tau_start, etc.) 
    into array indices using nearest-neighbor search (`np.argmin`).
    """
    ts = df['time'].values
    taus = df.columns[1:].astype(float)
    data = df.drop(columns='time').values

    # --- Baseline Subtraction (Applied BEFORE windowing) ---
    if subtract_baseline:
        baseline_mask = (ts >= t_base_min) & (ts <= t_base_max)
        if np.any(baseline_mask):
            baseline_vals = np.mean(data[baseline_mask, :], axis=0)
            data = data - baseline_vals[np.newaxis, :]

    # 1. Probe Time (t) Window
    min_time_ind = 0 if np.isinf(min_time) else np.argmin(np.abs(ts - min_time))
    max_time_ind = len(ts) if np.isinf(max_time) else np.argmin(np.abs(ts - max_time))
    
    # Ensure proper ordering
    if min_time_ind > max_time_ind:
        min_time_ind, max_time_ind = max_time_ind, min_time_ind

    x_window = np.zeros(len(ts))
    if max_time_ind > min_time_ind:
        active_len = max_time_ind - min_time_ind
        x_window[min_time_ind:max_time_ind] = get_window(t_window, active_len)

    # Gets indices for the specified window times
    min_tau_ind = 0 if np.isinf(min_tau) else np.argmin(np.abs(taus - min_tau))
    max_tau_ind = len(taus) if np.isinf(max_tau) else np.argmin(np.abs(taus - max_tau))
    flat_tau_start_ind = np.argmin(np.abs(taus - flat_tau_start))
    flat_tau_end_ind = np.argmin(np.abs(taus - flat_tau_end))

    y_window = cosine_taper_window(len(taus), flat_tau_start_ind, flat_tau_end_ind, min_tau_ind, max_tau_ind)

    window_2d = x_window[:, np.newaxis] * y_window[np.newaxis, :] 
    windowed_data = data * window_2d


    df_out = pd.DataFrame(windowed_data, columns=df.columns[1:])
    df_out.insert(0, 'time', ts)
    return df_out





def compute_2d_fft(df, window=('tukey', 0.1), t_min=-np.inf, t_max=np.inf, 
                   t0_index=None, tau0_index=None, Nt=None, Ntau=None):
    """
    Computes the 2D FFT of time-resolved spectroscopy data with optional zero-padding 
    and phase correction.

    Parameters:
    - df : pandas DataFrame
        Input data with shape [N_delay, N_time+1]. The first column must be 'time'. 
        The remaining columns represent delay steps (tau).
    - window : str, tuple, or float, optional
        Window type passed to scipy.signal.get_window() (e.g., 'hann', ('tukey', 0.3)). 
        This window is only applied to t axis. Windowing beforehand is preferable
        Default is ('tukey', 0.3).
    - t_min : float, optional
        Minimum probe time (t) to include in the analysis.
    - t_max : float, optional
        Maximum probe time (t) to include in the analysis.
    - t0_index : int, optional
        Index of t=0 in the *cropped* time axis. If provided, the data is zero-padded 
        such that this index becomes the geometric center of the array (index N/2). 
        This allows `ifftshift` to correctly align the phase origin to [0,0].
    - tau0_index : int, optional
        Index of tau=0 in the *cropped* delay axis. Similar behavior to t0_index 
        for the delay axis.
    - Nt : int, optional
        Target size for the probe time axis (e.g., 1024, 2048). If provided, the 
        data is padded to this length. If `t0_index` is also provided, the padding 
        is distributed to keep t0 centered. Must be larger than the data length.
        If None, no padding is applied.
    - Ntau : int, optional
        Target size for the delay axis. Similar behavior to Nt.

    Returns:
    - ft_data : ndarray (complex)
        2D FFT result, shifted such that the zero-frequency component is at the center.
    - freq_t : ndarray
        Frequency axis for probe time.
    - freq_tau : ndarray
        Frequency axis for delay time.
    """
    # --- Data Extraction ---
    time = df['time'].values
    mask = (time > t_min) & (time < t_max)
    t = time[mask]

    tau = df.columns[1:].astype(float)

    data = df.drop(columns='time').iloc[mask, :].values.T 

    # --- Windowing ---
    if window is not None:
        win_func = get_window(window, len(t)).reshape(1, -1)
        windowed_data = data * win_func
    else:
        windowed_data = data

    # --- Padding Calculations ---
    n_tau, n_t = windowed_data.shape

    def get_centered_padding(current_len, zero_idx, target_len):
        # Minimal length required to make zero_idx the center
        min_symmetric_len = 2 * max(zero_idx, current_len - zero_idx)
        # Use target_len if it fits the symmetry requirement, otherwise expand
        final_len = max(target_len, min_symmetric_len) if target_len else min_symmetric_len
        
        # Calculate pads to place zero_idx at final_len // 2
        pad_left = (final_len // 2) - zero_idx
        pad_right = final_len - current_len - pad_left
        return (pad_left, pad_right), final_len

    # Axis 0 (Tau) Padding
    if tau0_index is not None:
        (p_tau_l, p_tau_r), final_Ntau = get_centered_padding(n_tau, tau0_index, Ntau)
    else:
        final_Ntau = Ntau if (Ntau and Ntau > n_tau) else n_tau
        p_tau_l, p_tau_r = 0, final_Ntau - n_tau

    # Axis 1 (Time) Padding
    if t0_index is not None:
        (p_t_l, p_t_r), final_Nt = get_centered_padding(n_t, t0_index, Nt)
    else:
        final_Nt = Nt if (Nt and Nt > n_t) else n_t
        p_t_l, p_t_r = 0, final_Nt - n_t

    padded_data = np.pad(windowed_data, ((p_tau_l, p_tau_r), (p_t_l, p_t_r)), mode='constant')

    # --- FFT ---
    if (t0_index is not None) and (tau0_index is not None):
        ft_data = fftshift(fft2(ifftshift(padded_data)))
    else:
        ft_data = fftshift(fft2(padded_data))

    # --- Frequency Axes ---
    dt = t[1] - t[0]
    d_tau = tau[1] - tau[0]
    
    freq_t = fftshift(fftfreq(final_Nt, d=dt))
    freq_tau = fftshift(fftfreq(final_Ntau, d=d_tau))

    return ft_data, freq_t, freq_tau



def apply_2d_gaussian_filter(scan, center_t, center_tau, fwhm_t, fwhm_tau):
    """
    Applies a 2D Gaussian window to a 2D Fourier transform and performs a 
    reverse Fourier transform back into the time-delay domain.
    
    Parameters
    ----------
    scan : class
        THzExp class containing information about 2D THz experiment.
    center_t : float
        Center frequency of the Gaussian window on the probe axis (THz).
    center_tau : float
        Center frequency of the Gaussian window on the excitation axis (THz).
    fwhm_t : float
        Full width at half maximum of the Gaussian on the probe axis (THz).
    fwhm_tau : float
        Full width at half maximum of the Gaussian on the excitation axis (THz).
    symmetric : bool, optional
        If True, creates a symmetric mirror filter at (-center_t, -center_tau). 
        This is required to ensure the resulting inverse FFT is strictly real-valued. 
        Default is True.
        
    Returns
    -------
    df_out : pandas.DataFrame
        DataFrame containing the inverse Fourier transformed data.
        Structured exactly like `scan.NL`, with a 'time' column and tau delays as headers.
    """
    ft_data = scan.ft_data
    freq_t = scan.freq_t
    freq_tau = scan.freq_tau
    # Create 2D meshgrid for frequencies (Tau is axis 0, T is axis 1)
    Freq_t, Freq_tau = np.meshgrid(freq_t, freq_tau)
    
    sigma_t, sigma_tau = fwhm_t / 2.3548200450309493, fwhm_tau / 2.3548200450309493
   
   # Makes Gaussian window and adds a symmetric one for negative frequencies to preserve real value in time-domain signal
    G = np.exp(-0.5 * ((Freq_t - center_t)**2 / sigma_t**2 + (Freq_tau - center_tau)**2 / sigma_tau**2))
    G += np.exp(-0.5 * ((Freq_t + center_t)**2 / sigma_t**2 + (Freq_tau + center_tau)**2 / sigma_tau**2)) 
        
    filtered_ft = ft_data * G
    
    # Perform the Inverse 2D FFT
    # 1. ifftshift centers the zero-frequency component back to index 0 for ifft2
    # 2. fftshift centers the resulting time-domain arrays (reversing the forward centering)
    inv_data = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(filtered_ft)))
    inv_data_real = np.real(inv_data)
    

    # Retrieve the exact dimensions and padding offsets from the scan object
    n_t = len(scan.windowed['time'])
    n_tau = len(scan.windowed.columns) - 1
    t0_idx = scan.t0_index
    tau0_idx = scan.tau0_index
    
    p_tau_l = (len(freq_tau) // 2) - tau0_idx
    p_t_l = (len(freq_t) // 2) - t0_idx
    
    # Slice off the padding to perfectly match original boundaries!
    inv_data_cropped = inv_data_real[p_tau_l : p_tau_l + n_tau, p_t_l : p_t_l + n_t]
    
    df_out = pd.DataFrame(inv_data_cropped.T, columns=scan.windowed.columns[1:])
    df_out.insert(0, 'time', scan.windowed['time'].values)
    
    return df_out



def run_2d_calibration(file_path, min_time=1, max_time=18, peak_height=1.0, order=4, peak_mode='max'):
    """
    Performs 2D coherent THz intensity and time calibration.
    
    Parameters
    ----------
    file_path : str
        Path to the calibration CSV file.
    min_time : int
        Start column index for peak extraction.
    max_time : int
        End column index for peak extraction.
    peak_height : float
        Minimum height threshold for peak detection.
    order : int
        Polynomial order for the intensity calibration.
    peak_mode : str, optional
        Peak detection mode: 'max' (default), 'min', or 'abs'.
        
    Returns
    -------
    dict
        A dictionary containing calibration arrays and fit parameter results:
        - 'AB_peak_pixels': list of peak pixel indices
        - 'AB_peak_heights': normalized peak electric field heights (ndarray)
        - 'pixels': pixel array [0..N-1] (ndarray)
        - 'intensity_calibration': intensity calibration array (ndarray)
        - 'times': time axis array for valid peaks (ndarray)
        - 'pars': linear fit parameters [a, b] for time calibration (ndarray)
        - 'time_pixel_cal': time calibration factor (ps/pixel)
        - 'calibrated_time': time axis array for all pixels (ndarray)
        - 'normalized_intensity': normalized intensity calibration array (ndarray)
    """
    # 1. Get step size from metadata
    with open(file_path, 'r') as f:
        line = f.readline().strip()

    fields = line.split(',')
    time_step = float(fields[1].split(':')[1]) / 1000

    # 2. Import data
    AB = pd.read_csv(file_path, header=None, skiprows=1).T

    # Validate max_time
    actual_max = min(max_time, len(AB.columns))

    valid_times = []
    AB_peak_pixels = []
    AB_peak_heights = []     # Absolute amplitude for fit
    AB_peak_heights_raw = [] # Raw signed amplitude

    # Extract peaks
    for idx, col in enumerate(AB.columns.values[min_time:actual_max]):
        signal = AB[col].values
        
        if peak_mode == 'min':
            search_signal = -signal
        elif peak_mode == 'abs':
            search_signal = np.abs(signal)
        else: # 'max'
            search_signal = signal

        peaks, _ = find_peaks(search_signal, height=peak_height)
        if len(peaks) == 0:
            continue
        
        first_peak = peaks[0]
        AB_peak_pixels.append(first_peak)
        AB_peak_heights.append(np.abs(signal[first_peak]))
        AB_peak_heights_raw.append(signal[first_peak])
        valid_times.append(idx * time_step)

    # Stop if NO peaks were found in ANY column
    if len(AB_peak_pixels) == 0:
        raise ValueError(f"No peaks found with minimum peak height {peak_height} under peak mode '{peak_mode}'.")

    times = np.array(valid_times)
    AB_peak_heights = np.array(AB_peak_heights)
    AB_peak_heights_raw = np.array(AB_peak_heights_raw)

    # Normalize peak heights
    AB_peak_heights_norm = AB_peak_heights / np.max(AB_peak_heights)

    # 3. Intensity calibration (Polynomial Fit)
    coeffs = np.polyfit(AB_peak_pixels, AB_peak_heights_norm, order)
    calibration_poly = np.poly1d(coeffs)
    pixels = np.arange(0, len(AB[0]), 1)
    intensity_calibration = calibration_poly(pixels)

    # 4. Time calibration (Linear Fit)
    line_func = lambda x, a, b: a * x + b
    pars, _ = curve_fit(line_func, times, np.array(AB_peak_pixels))
    
    time_pixel_cal = (1/pars[0] + 1/pars[0]) / 2
    calibrated_time = np.linspace(0, len(AB) * time_pixel_cal, len(AB))
    normalized_intensity = intensity_calibration / np.max(intensity_calibration)

    return {
        'AB_peak_pixels': AB_peak_pixels,
        'AB_peak_heights': AB_peak_heights_norm,
        'AB_peak_heights_raw': AB_peak_heights,
        'pixels': pixels,
        'intensity_calibration': intensity_calibration,
        'intensity_calibration_raw': intensity_calibration * np.max(AB_peak_heights),
        'times': times,
        'pars': pars,
        'time_pixel_cal': float(time_pixel_cal),
        'calibrated_time': calibrated_time,
        'normalized_intensity': normalized_intensity
    }




class THzExp:
    def __init__(self, name, calibration_file=None, shift_times=True, time_window_pct=0.75, verbose=True):
        """
        Initialize a 2D THz Experiment instance.
        
        Parameters
        ----------
        name : str
            Base name of the experiment files (without channel suffix).
        calibration_file : str, optional
            Path to a calibration file (if any).
        """
        self.name = name
        self.calibration_file = calibration_file
        
        # Load all four dataframes
        self.NL, self.AB, self.A, self.B = self._get_all_channels()
        
        # Store default uncalibrated tau_step
        self.tau_step = getattr(self, 'base_tau_step', 0.0)

        # Definying t0 and tau0 by looking at maximum AB signal, within a given time interval from the middle pixel
        AB_data = self.AB.drop(columns='time').values
        r_start = int(max(0, (AB_data.shape[0] * (1-time_window_pct)) // 2))
        r_end = int(min(AB_data.shape[0], (AB_data.shape[0] * (1+time_window_pct)) // 2))
        
        local_t0, self.tau0_index = np.unravel_index(np.argmax(np.abs(AB_data[r_start:r_end, :])), AB_data[r_start:r_end, :].shape)
        self.t0_index = int(r_start + local_t0)

        if shift_times:
            self._shift_times()

        # FFT-related properties (to be calculated later)
        self.ft_data = None
        self.freq_t = None
        self.freq_tau = None

        if verbose:
            self.summary()




    def _get_2d_df(self, channel):
        """Load and process a single channel."""
        self.metadata = get_2d_metadata(f'{self.name}_{channel}.csv')

        df = pd.read_csv(f'{self.name}_{channel}.csv', header=None, skiprows=1).T

        if self.calibration_file is not None:
            calibration = np.genfromtxt(self.calibration_file, skip_header=1)
            df = df.divide(calibration[1], axis=0)
            df.insert(0, 'time', calibration[0])
        else:
            df.insert(0, 'time', np.arange(0, len(df[0])) * self.metadata['time_cal'])
        
        # Robust column renaming based on actual data shape
        num_tau_cols = df.shape[1] - 1
        step = np.abs(self.metadata['step'])
        self.base_tau_step = step
        tau_values = [round(i * step, 3) for i in range(num_tau_cols)]
        df.columns = ['time'] + tau_values

        return df





    def _get_all_channels(self):
        """Load all channels (AB, A, B) and compute the nonlinear response (NL)."""
        AB = self._get_2d_df('AB')
        A = self._get_2d_df('A')
        B = self._get_2d_df('B')

        NL = AB - A - B
        NL['time'] = A['time']
        return NL, AB, A, B


    
    def _shift_times(self):
        """Considers the maximum AB position, and shifts t and tau so that is zeroed"""
        # Getting new arrays
        ts = self.AB['time'].values - self.AB['time'].values[self.t0_index]
        
        step = getattr(self, 'base_tau_step', 0.0)
        num_tau_cols = self.AB.shape[1] - 1
        precise_taus = np.arange(num_tau_cols) * step
        precise_taus = precise_taus - precise_taus[self.tau0_index]

        scale_factor = 1.0
        if self.calibration_file is not None:
            try:
                # Find mask for shifted time delay: 0 < tau < 5
                mask_range = (precise_taus > 0.0) & (precise_taus < 5.0)
                
                # Filter for negative shifted time (time < 0)
                mask_time = ts < 0.0
                
                data_A = self.A.drop(columns='time').values
                ts_neg = ts[mask_time]
                
                peak_times = []
                valid_taus = []
                
                for col_idx in np.where(mask_range)[0]:
                    col_data = data_A[:, col_idx]
                    if len(ts_neg) > 0:
                        col_data_neg = col_data[mask_time]
                        peak_idx = np.argmax(np.abs(col_data_neg))
                        peak_times.append(ts_neg[peak_idx])
                        valid_taus.append(precise_taus[col_idx])
                
                if len(valid_taus) > 1:
                    slope, intercept = np.polyfit(valid_taus, peak_times, 1)
                    scale_factor = np.abs(slope)
                    precise_taus = precise_taus * scale_factor
                    # print(f'Time-delay scale factor: {scale_factor:.3f}')
            except Exception as e:
                # Fallback to uncalibrated shifted taus if fitting fails
                pass

        self.tau_step = step * scale_factor

        # Relabel datasets
        self.NL['time'] = ts
        self.AB['time'] = ts
        self.A['time'] = ts
        self.B['time'] = ts
        
        self.NL.columns = ['time'] + list(np.round(precise_taus, 3))
        self.AB.columns = ['time'] + list(np.round(precise_taus, 3))
        self.A.columns = ['time'] + list(np.round(precise_taus, 3))
        self.B.columns = ['time'] + list(np.round(precise_taus, 3))

    def do_fft_all_ch(self, window=('tukey', 0.3), t_min=-np.inf, t_max=np.inf, Nt=None, complexFFT=False):
        
        if Nt is None:
            power2 = 1
        else:
            power2 = int(np.log2(Nt))
        
        if window is None:
            window = 'boxcar'

        if complexFFT:
            Amp, Angle = do_fft_all_taus(self.A, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_A = Amp * np.exp(1J*Angle)
            
            Amp, Angle = do_fft_all_taus(self.B, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_B = Amp * np.exp(1J*Angle)

            Amp, Angle = do_fft_all_taus(self.AB, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_AB = Amp * np.exp(1J*Angle)

            Amp, Angle = do_fft_all_taus(self.NL, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_NL = Amp * np.exp(1J*Angle)
        else:
            fft_A, _ = do_fft_all_taus(self.A, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_B, _ = do_fft_all_taus(self.B, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_AB, _ = do_fft_all_taus(self.AB, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)
            fft_NL, _ = do_fft_all_taus(self.NL, window=window, min_time=t_min, max_time=t_max, pad_power2=power2)

        return fft_A, fft_B, fft_AB, fft_NL



    def do_2dfft(self, data=None, window=('tukey', 0.3), t_min=-np.inf, t_max=np.inf, 
                 t0_index=None, tau0_index=None, Nt=None, Ntau=None):
        """
        Compute and store 2D FFT results for a given dataframe (default: NL).

        Parameters
        ----------
        data : pandas.DataFrame, optional
            Data to transform (defaults to NL)
        window : tuple
            Window type and parameters for scipy.signal.get_window
        t_min, t_max : float
            Probe time range to include
        t0_index : int, optional
            Index of t=0 in the *cropped* time axis. If provided, the data is zero-padded 
            such that this index becomes the geometric center of the array (index N/2). 
            This allows `ifftshift` to correctly align the phase origin to [0,0].
        tau0_index : int, optional
            Index of tau=0 in the *cropped* delay axis. Similar behavior to t0_index 
            for the delay axis.
        Nt : int, optional
            Target size for the probe time axis (e.g., 1024, 2048). If provided, the 
            data is padded to this length. If `t0_index` is also provided, the padding 
            is distributed to keep t0 centered. Must be larger than the data length.
        Ntau : int, optional
            Target size for the delay axis. Similar behavior to Nt.
        """
        if data is None:
            df = self.NL
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            df = pd.DataFrame(data, columns=self.NL.columns[1:], index = self.NL.index)
            df.insert(0, 'time', self.NL['time'].values)
        
        if (t0_index is None) and (tau0_index is None):
            t0_index = self.t0_index
            tau0_index = self.tau0_index

        self.ft_data, self.freq_t, self.freq_tau = compute_2d_fft(df, window=window, t_min=t_min, t_max=t_max,
                                                                    t0_index=t0_index, tau0_index=tau0_index,
                                                                    Nt=Nt, Ntau=Ntau)








    def summary(self):
        """Print basic info about the experiment."""
        print(f"Experiment: {self.name}")
        print(f"Notes: {self.metadata['notes']}")
        print(f"Channels: AB ({self.AB.shape}), A ({self.A.shape}), B ({self.B.shape}), NL ({self.NL.shape})")
        if self.calibration_file:
            print(f"Calibrated with: {self.calibration_file}")




    # -----------------------------
    # Plotting methods
    # -----------------------------
    def plot_2x2_grid(self, suptitle='', min_t=None, max_t=None, vmax=None, NL_dataset=None):
        """Plot AB, NL, A, B dataframes in a 2x2 grid."""
        if NL_dataset is not None:
            dfs = [self.AB, NL_dataset, self.A, self.B]
        else:
            dfs = [self.AB, self.NL, self.A, self.B]
        titles = ['AB', 'Nonlinear', 'A', 'B']

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()

        t = dfs[0]['time'].values
        tau = dfs[0].columns[1:].astype(float)

        for i, (df, ax) in enumerate(zip(dfs, axes)):
            data = df.drop(columns='time').values.T
            if (min_t is not None) and (max_t is not None):
                time_mask = (t > min_t) & (t < max_t)
            else:
                time_mask = (t > -np.inf)
            
            vmax_abs = np.max(np.abs(data[:, time_mask]))

            if i == 1 and vmax is not None:
                im = ax.imshow(
                    data, aspect='auto',
                    extent=[t.min(), t.max(), tau.min(), tau.max()],
                    origin='lower', cmap='bwr',
                    vmin=-vmax, vmax=vmax
                )
            else:
                im = ax.imshow(
                    data, aspect='auto',
                    extent=[t.min(), t.max(), tau.min(), tau.max()],
                    origin='lower', cmap='bwr',
                    vmin=-vmax_abs, vmax=vmax_abs
                )

            ax.set_xlim(min_t, max_t)
            ax.set_title(titles[i])
            ax.set_xlabel('THz time t (ps)')
            ax.set_ylabel('Excitation delay τ (ps)')
            fig.colorbar(im, ax=ax, orientation='vertical', shrink=0.8)

        plt.suptitle(suptitle or f"{self.name} – Time-domain signals", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        return fig, axes




    def plot_2d_fft(self, vmax=30, vmin=0, title='2D FFT', cmap='magma', log_scale=False, Nt=None, Ntau=None, value_to_plot='abs', ax=None, fig=None):
        """Plot stored 2D FFT result."""
        if self.ft_data is None:
            raise ValueError("No FFT data found. Run add_fft() first.")

        if (ax is None) or (fig is None):
            fig, ax = plt.subplots(figsize=(8, 6))

        freq_t = self.freq_t
        freq_tau = self.freq_tau
        if value_to_plot == 'real':
            ft_data = np.real(self.ft_data)
        elif value_to_plot == 'imag': 
            ft_data = np.imag(self.ft_data) 
        else:
            ft_data = np.abs(self.ft_data)

        if (Nt is not None) and (Ntau is not None):
            interp = RectBivariateSpline(freq_tau, freq_t, ft_data)
            freq_t_fine = np.linspace(freq_t.min(), freq_t.max(), Nt)
            freq_tau_fine = np.linspace(freq_tau.min(), freq_tau.max(), Ntau)
            Z_fine = interp(freq_tau_fine, freq_t_fine)
            T, Tau = np.meshgrid(freq_t_fine, freq_tau_fine)
            ft_data = Z_fine
        else:
            T, Tau = np.meshgrid(freq_t, freq_tau)

        if log_scale:
            pcm = ax.pcolormesh(T, Tau, np.log10(ft_data), shading='auto',
                                cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(pcm, ax=ax, label='Log(FFT Amplitude)')
        else:
            pcm = ax.pcolormesh(T, Tau, ft_data, shading='auto',
                                cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(pcm, ax=ax, label='FFT Amplitude')

        ax.set_xlim(0, 3)
        ax.set_xlabel(r'Probe frequency $\nu_t$ (THz)')
        ax.set_ylabel(r'Excitation frequency $\nu_\tau$ (THz)')
        ax.set_title(title or f"{self.name} – 2D FFT")
        fig.tight_layout()
        return fig, ax





    def plot_time_traces_slider(self, NL_factor=1.0, normalize=False, 
                                    t_min=None, t_max=None, title="Time-domain traces (interactive)"):
            """
            Interactive plot of time-domain traces (A, B, AB, and optionally NL × NL_factor)
            with a slider to move along the delay axis (τ).

            Parameters
            ----------
            NL_factor : float
                Multiplicative factor for the nonlinear (NL) signal.
                If 0, the NL trace is not plotted.
            normalize : bool
                If True, normalize each trace to its maximum absolute value.
            t_min, t_max : float, optional
                Limits for time axis.
            title : str
                Figure title.
            """
            import numpy as np

            t = self.A['time'].values
            tau = self.A.columns[1:].astype(float)

            # Initial index
            tau_idx = 0
            tau_val = tau[tau_idx]

            # Extract initial traces
            A_trace = self.A.iloc[:, tau_idx + 1].values
            B_trace = self.B.iloc[:, tau_idx + 1].values
            AB_trace = self.AB.iloc[:, tau_idx + 1].values
            NL_trace = self.NL.iloc[:, tau_idx + 1].values if NL_factor != 0 else None

            if normalize:
                def norm(x): return x / np.max(np.abs(x))
                A_trace, B_trace, AB_trace = map(norm, [A_trace, B_trace, AB_trace])
                if NL_trace is not None:
                    NL_trace = norm(NL_trace)

            # --- Plot setup ---
            fig, ax = plt.subplots(figsize=(10, 7))
            plt.subplots_adjust(top=0.85, bottom=0.15)
            
            line_AB, = ax.plot(t, AB_trace, label='AB', color='black')
            line_A, = ax.plot(t, A_trace, label='A', color='red')
            line_B, = ax.plot(t, B_trace, label='B', color='blue')
            line_NL = None
            if NL_trace is not None:
                line_NL, = ax.plot(t, NL_trace * NL_factor, label=f'NL × {NL_factor:g}', linestyle='-', color='black', alpha=0.5)

            ax.set_xlabel("Time t (ps)")
            ax.set_ylabel("Signal (a.u.)")
            ax.set_xlim(t_min or t.min(), t_max or t.max())
            ax.set_title(f"{title}\nτ = {tau_val:.2f} ps")
            ax.legend()

            # --- Slider ---
            ax_tau = plt.axes([0.2, 0.92, 0.6, 0.03], facecolor='lightgray')
            tau_slider = Slider(ax_tau, 'τ (ps)', tau.min(), tau.max(), valinit=tau_val)

            # --- Update function ---
            def update(val):
                tau_current = tau_slider.val
                idx = np.argmin(np.abs(tau - tau_current))

                A_trace = self.A.iloc[:, idx + 1].values
                B_trace = self.B.iloc[:, idx + 1].values
                AB_trace = self.AB.iloc[:, idx + 1].values
                NL_trace = self.NL.iloc[:, idx + 1].values if NL_factor != 0 else None

                if normalize:
                    A_trace, B_trace, AB_trace = map(norm, [A_trace, B_trace, AB_trace])
                    if NL_trace is not None:
                        NL_trace = norm(NL_trace)

                line_A.set_ydata(A_trace)
                line_B.set_ydata(B_trace)
                line_AB.set_ydata(AB_trace)
                if line_NL is not None:
                    line_NL.set_ydata(NL_trace * NL_factor)

                ax.set_title(f"{title}\nτ = {tau[idx]:.2f} ps")
                fig.canvas.draw_idle()

            tau_slider.on_changed(update)

            plt.show()

            return tau_slider, ax

    def detect_flips(self, threshold_corr=0.5, amp_tolerance=0.5, N=50, A_amp_tol_factor=5, check_sign_flip=False):
            """
            Detects unusual noise or 'flips' in the A and B channels of the dataset 
            using a hybrid approach: Pearson correlation (shape) and Peak-to-Peak (amplitude).
            
            Channel B is steady in time, so traces are compared directly.
            Channel A moves in time with tau, so it is shifted to a stationary 
            reference frame before comparison.
            
            Parameters
            ----------
            threshold_corr : float, optional
                The Pearson correlation coefficient threshold. Traces with a score 
                lower than this value are classified as a 'flip'. Default is 0.5.
            amp_tolerance : float, optional
                The allowed fractional deviation of the peak-to-peak amplitude 
                compared to the reference. Default is 0.5 (50% deviation).
            N : int, optional
                The number of data points around the peak of the signal to use 
                for calculating the metrics. Default is 50.
                
            Returns
            -------
            flip_indices : list of int
                The integer indices (corresponding to the tau axis) where flips occur.
            flip_types : list of str
                The type of flip detected at the corresponding index: 'A', 'B', or 'both'.
            """

            ts = self.A['time'].values
            taus = self.A.columns[1:].astype(float)
            t_step = ts[1] - ts[0]
            
            # Helper function to get safe window bounds
            def get_window_bounds(ref_signal, peak_idx, window_size):
                half_w = window_size // 2
                start_idx = peak_idx - half_w
                end_idx = start_idx + window_size
                
                if start_idx < 0:
                    start_idx = 0
                    end_idx = min(len(ref_signal), window_size)
                elif end_idx > len(ref_signal):
                    end_idx = len(ref_signal)
                    start_idx = max(0, len(ref_signal) - window_size)
                    
                return start_idx, end_idx

            # Helper function to calculate Pearson correlation vectorized
            def calc_pearson(data_window, ref_window):
                centered_data = data_window - np.mean(data_window, axis=0)
                centered_ref = ref_window - np.mean(ref_window)
                
                covariance = np.sum(centered_data * centered_ref[:, np.newaxis], axis=0)
                std_data = np.sqrt(np.sum(centered_data**2, axis=0))
                std_ref = np.sqrt(np.sum(centered_ref**2))
                
                with np.errstate(divide='ignore', invalid='ignore'):
                    corr = covariance / (std_data * std_ref)
                    corr = np.nan_to_num(corr, nan=0.0)
                    
                return corr

            # ---------------------------------------------------------
            # 1. Check Channel B (Steady in time)
            # ---------------------------------------------------------
            data_B = self.B.drop(columns='time').values
            ref_B = np.median(data_B, axis=1)
            
            peak_idx_B = np.argmax(np.abs(ref_B))
            start_B, end_B = get_window_bounds(ref_B, peak_idx_B, N)
            
            window_data_B = data_B[start_B:end_B, :]
            window_ref_B = ref_B[start_B:end_B]
            
            pearson_B = calc_pearson(window_data_B, window_ref_B)
            amp_ratio_B = np.abs(data_B[peak_idx_B, :]) / np.abs(ref_B[peak_idx_B])
            
            mask_B_corr = pearson_B < threshold_corr
            mask_B_amp = np.abs(1.0 - amp_ratio_B) > amp_tolerance
            # Find the sign of the local peak within a small window around peak_idx_B to be robust to timing jitter
            w = 5
            ref_val_B = ref_B[peak_idx_B]
            trace_vals_B = np.zeros(data_B.shape[1])
            for j in range(data_B.shape[1]):
                start_win = max(0, peak_idx_B - w)
                end_win = min(data_B.shape[0], peak_idx_B + w + 1)
                sub_trace = data_B[start_win:end_win, j]
                local_peak_idx_rel = np.argmax(np.abs(sub_trace))
                trace_vals_B[j] = sub_trace[local_peak_idx_rel]
                
            mask_B_sign = (ref_val_B * trace_vals_B) < 0
            if check_sign_flip:
                mask_B = mask_B_corr | mask_B_amp | mask_B_sign
            else:
                mask_B = mask_B_corr | mask_B_amp
            
            # ---------------------------------------------------------
            # 2. Check Channel A (Moves in time)
            # ---------------------------------------------------------
            data_A = self.A.drop(columns='time').values
            
            # Dynamically fit the slope of A-pulse peak arrival times versus tau to ensure perfect alignment
            # regardless of optical delay geometry or calibration scaling factor. Safe for single tau scans.
            # Only fit slope using taus where the main peak is clearly visible (tau <= abs(ts.min()))
            tau_limit = abs(ts.min())
            valid_tau_mask = taus <= tau_limit
            
            if np.sum(valid_tau_mask) > 1 and np.ptp(taus[valid_tau_mask]) > 0:
                peak_indices_A = np.array([np.argmax(np.abs(data_A[:, j])) for j in np.where(valid_tau_mask)[0]])
                peak_times_A = peak_indices_A * t_step
                slope, intercept = np.polyfit(taus[valid_tau_mask], peak_times_A, 1)
            elif len(taus) > 1 and np.ptp(taus) > 0:
                peak_indices_A = np.array([np.argmax(np.abs(data_A[:, j])) for j in range(len(taus))])
                peak_times_A = peak_indices_A * t_step
                slope, intercept = np.polyfit(taus, peak_times_A, 1)
            else:
                slope, intercept = 0.0, np.argmax(np.abs(data_A[:, 0])) * t_step
            
            shifted_A = np.zeros_like(data_A)
            for j, tau in enumerate(taus):
                # Shift backward by the expected linear displacement
                shift_indices = int(round(-slope * tau / t_step))
                column_data = data_A[:, j]
                
                if shift_indices > 0:
                    shifted_A[:, j] = np.roll(column_data, shift_indices)
                    shifted_A[:shift_indices, j] = 0 
                elif shift_indices < 0:
                    shifted_A[:, j] = np.roll(column_data, shift_indices)
                    shifted_A[shift_indices:, j] = 0 
                else:
                    shifted_A[:, j] = column_data
                    
            mask_A_final = np.zeros(len(taus), dtype=bool)

            def detect_flips_subset(tau_mask, time_mask=None):
                if not np.any(tau_mask):
                    return
                
                sub_shifted_A = shifted_A[:, tau_mask]
                ref_A = np.median(sub_shifted_A, axis=1)
                
                if time_mask is not None:
                    # Find peak only within the time_mask
                    search_ref = ref_A.copy()
                    search_ref[~time_mask] = 0
                    peak_idx_A = np.argmax(np.abs(search_ref))
                else:
                    peak_idx_A = np.argmax(np.abs(ref_A))
                    
                start_A, end_A = get_window_bounds(ref_A, peak_idx_A, N)
                
                window_data_A = sub_shifted_A[start_A:end_A, :]
                window_ref_A = ref_A[start_A:end_A]
                
                pearson_A = calc_pearson(window_data_A, window_ref_A)
                amp_ratio_A = np.abs(sub_shifted_A[peak_idx_A, :]) / np.abs(ref_A[peak_idx_A])
                
                mask_A_corr = pearson_A < threshold_corr
                mask_A_amp = np.abs(1.0 - amp_ratio_A) > (amp_tolerance * A_amp_tol_factor)
                
                w = 5
                ref_val_A = ref_A[peak_idx_A]
                trace_vals_A = np.zeros(sub_shifted_A.shape[1])
                for j in range(sub_shifted_A.shape[1]):
                    start_win = max(0, peak_idx_A - w)
                    end_win = min(sub_shifted_A.shape[0], peak_idx_A + w + 1)
                    sub_trace = sub_shifted_A[start_win:end_win, j]
                    local_peak_idx_rel = np.argmax(np.abs(sub_trace))
                    trace_vals_A[j] = sub_trace[local_peak_idx_rel]
                    
                mask_A_sign = (ref_val_A * trace_vals_A) < 0
                
                if check_sign_flip:
                    mask_A_subset = mask_A_corr | mask_A_amp | mask_A_sign
                else:
                    mask_A_subset = mask_A_corr | mask_A_amp
                    
                mask_A_final[tau_mask] = mask_A_subset

            # Group 1: Main peak is inside the window
            tau_mask_main = taus <= tau_limit
            detect_flips_subset(tau_mask_main, time_mask=None)
            
            # Group 2: Main peak is outside the window, look for the second peak (t > 1 ps)
            tau_mask_second = taus > tau_limit
            time_mask_second = ts > 1.0
            detect_flips_subset(tau_mask_second, time_mask=time_mask_second)
            
            mask_A = mask_A_final
            
            # ---------------------------------------------------------
            # 3. Combine, classify, and print
            # ---------------------------------------------------------
            flip_indices = []
            flip_types = []
            
            # Helper to format the reason for failure
            def get_reason(mask_corr, mask_amp, mask_sign, corr_val, amp_val):
                reasons = []
                if mask_corr: reasons.append(f"Shape (Corr={corr_val:.3f})")
                if mask_amp: reasons.append(f"Amplitude (Ratio={amp_val:.3f})")
                if mask_sign: reasons.append("Sign Flipped")
                return " & ".join(reasons)

            for i, tau in enumerate(taus):
                if mask_A[i] and mask_B[i]:
                    flip_indices.append(i)
                    flip_types.append('both')
                    
                elif mask_A[i]:
                    flip_indices.append(i)
                    flip_types.append('A')
                    
                elif mask_B[i]:
                    flip_indices.append(i)
                    flip_types.append('B')
                    
            return flip_indices, flip_types

    def correct_flip(self, tau_index, flip_type, how):
            """
            Corrects phase flips in the A, B, AB, and NL channels.
            
            Parameters
            ----------
            tau_index : int
                The index of the tau delay where the flip occurs.
            flip_type : str
                The type of flip detected: 'A', 'B', or 'both'.
            how : int
                Correction method:
                0 - Ignore and do nothing.
                1 - Average noise. Replaces the A, B, AB, and NL traces with the average 
                    of adjacent tau steps (shifts moving channels to stationary frame first).
                2 - Correct flip. Applies analytical correction for channel assignment errors.
            
            Returns
            -------
            NL, AB, A, B : pd.DataFrame
                The corrected dataframes.
            """
            # Create copies to avoid modifying the original dataframes
            A = self.A.copy()
            B = self.B.copy()
            AB = self.AB.copy()
            NL = self.NL.copy()

            if how == 0:
                return NL, AB, A, B
                
            col = tau_index + 1  # Offset by 1 because column 0 is 'time'
            ts = A['time'].values
            taus = A.columns[1:].astype(float)
            t_step = ts[1] - ts[0]
            tau_current = taus[tau_index]
            
            # Dynamically fit the slope of A-pulse peak arrival times versus tau to ensure perfect alignment. Safe for single tau scans.
            data_A = A.drop(columns='time').values
            peak_indices_A = np.array([np.argmax(np.abs(data_A[:, j])) for j in range(len(taus))])
            peak_times_A = peak_indices_A * t_step
            if len(taus) > 1 and np.ptp(taus) > 0:
                slope, intercept = np.polyfit(taus, peak_times_A, 1)
            else:
                slope, intercept = 0.0, peak_times_A[0]

            # ---------------------------------------------------------
            # Method 1: Average the noise
            # ---------------------------------------------------------
            if how == 1:
                # Determine adjacent indices (with boundary protection)
                prev_idx = max(0, tau_index - 1)
                next_idx = min(len(taus) - 1, tau_index + 1)
                
                # Helper: Shift a lab-frame trace to the stationary frame
                def get_stationary(trace, tau):
                    shift_idx = int(round(-slope * tau / t_step))
                    shifted = np.roll(trace, shift_idx)
                    if shift_idx > 0:
                        shifted[:shift_idx] = 0
                    elif shift_idx < 0:
                        shifted[shift_idx:] = 0
                    return shifted

                # Helper: Shift a stationary trace back to the lab frame
                def get_lab_frame(trace, tau):
                    shift_idx = int(round(slope * tau / t_step))
                    shifted = np.roll(trace, shift_idx)
                    if shift_idx > 0:
                        shifted[:shift_idx] = 0
                    elif shift_idx < 0:
                        shifted[shift_idx:] = 0
                    return shifted

                # B and NL are steady in time, average without shifting
                for df in [B, NL]:
                    val_prev = df.iloc[:, prev_idx + 1].values
                    val_next = df.iloc[:, next_idx + 1].values
                    df.iloc[:, col] = (val_prev + val_next) / 2.0
                
                # A move with tau, average in the stationary frame
                val_prev = A.iloc[:, prev_idx + 1].values
                val_next = A.iloc[:, next_idx + 1].values
                
                # 1. Shift adjacent traces to the stationary frame
                stat_prev = get_stationary(val_prev, taus[prev_idx])
                stat_next = get_stationary(val_next, taus[next_idx])
                
                # 2. Average them in the stationary frame
                stat_avg = (stat_prev + stat_next) / 2.0
                
                # 3. Shift the averaged trace back to the lab frame for the current tau
                A.iloc[:, col] = get_lab_frame(stat_avg, tau_current)
                
                # AB calculated from A, B and NL
                AB.iloc[:, col] = A.iloc[:, col] + B.iloc[:, col] + NL.iloc[:, col]

            # ---------------------------------------------------------
            # Method 2: Analytical channel correction
            # ---------------------------------------------------------
            elif how == 2:
                # Keep original values for the analytical correction
                old_A = A.iloc[:, col].values.copy()
                old_B = B.iloc[:, col].values.copy()
                old_AB = AB.iloc[:, col].values.copy()
                
                if flip_type == 'B':
                    new_AB = old_A - old_AB
                    new_A = old_B - old_AB
                    new_B = -old_AB
                elif flip_type == 'A':
                    new_AB = old_B - old_A
                    new_A = -old_A
                    new_B = old_AB - old_A
                elif flip_type == 'both':
                    new_AB = -old_B
                    new_A = old_AB - old_B
                    new_B = old_A - old_B
                else:
                    return NL, AB, A, B

                # Apply new arrays
                AB.iloc[:, col] = new_AB
                A.iloc[:, col] = new_A
                B.iloc[:, col] = new_B
                
                # Standard NL recalculation: new_AB - new_A - new_B 
                NL.iloc[:, col] = AB.iloc[:, col] - A.iloc[:, col] - B.iloc[:, col]
                
            return NL, AB, A, B
    


    def check_flip_and_correct(self, tau_index, flip_type, N=200):
            """
            Checks if type 2 correction (analytical) results in a better MSE 
            relative to a median reference compared to the original noisy data.
            If it does, it applies type 2. If not, it applies type 1 (averaging).
            
            Parameters
            ----------
            tau_index : int
                The index of the tau delay where the flip occurs.
            flip_type : str
                The type of flip detected: 'A', 'B', or 'both'.
            N : int, optional
                The number of data points around the peak of the signal to use 
                for calculating the Mean Squared Error. Default is 200.

            Returns
            -------
            int
                The correction method applied (1 or 2).
            """
            col = tau_index + 1
            ts = self.A['time'].values
            taus = self.A.columns[1:].astype(float)
            t_step = ts[1] - ts[0]
            tau_current = taus[tau_index]
            
            # Helper: Get safe window bounds
            def get_window_bounds(ref_signal, peak_idx, window_size):
                half_w = window_size // 2
                start_idx = peak_idx - half_w
                end_idx = start_idx + window_size
                
                if start_idx < 0:
                    start_idx = 0
                    end_idx = min(len(ref_signal), window_size)
                elif end_idx > len(ref_signal):
                    end_idx = len(ref_signal)
                    start_idx = max(0, len(ref_signal) - window_size)
                    
                return start_idx, end_idx

            # ---------------------------------------------------------
            # 1. Establish Median References & Windows
            # ---------------------------------------------------------
            # Channel B (Stationary)
            data_B = self.B.drop(columns='time').values
            ref_B = np.median(data_B, axis=1)
            peak_idx_B = np.argmax(np.abs(ref_B))
            start_B, end_B = get_window_bounds(ref_B, peak_idx_B, N)
            window_ref_B = ref_B[start_B:end_B]

            # Channel A (Moves in time)
            data_A = self.A.drop(columns='time').values
            shifted_A_full = np.zeros_like(data_A)
            for j, tau in enumerate(taus):
                shift_indices = int(round(tau / t_step))
                column_data = data_A[:, j]
                if shift_indices > 0:
                    shifted_A_full[:, j] = np.roll(column_data, shift_indices)
                    shifted_A_full[:shift_indices, j] = 0 
                elif shift_indices < 0:
                    shifted_A_full[:, j] = np.roll(column_data, shift_indices)
                    shifted_A_full[shift_indices:, j] = 0 
                else:
                    shifted_A_full[:, j] = column_data
                    
            ref_A = np.median(shifted_A_full, axis=1)
            peak_idx_A = np.argmax(np.abs(ref_A))
            start_A, end_A = get_window_bounds(ref_A, peak_idx_A, N)
            window_ref_A = ref_A[start_A:end_A]

            # Helper: Calculate windowed MSE against the reference
            def get_windowed_mse(trace, ref_window, start_idx, end_idx, shift_tau=None):
                if shift_tau is not None:
                    shift_indices = int(round(shift_tau / t_step))
                    if shift_indices > 0:
                        shifted = np.roll(trace, shift_indices)
                        shifted[:shift_indices] = 0
                    elif shift_indices < 0:
                        shifted = np.roll(trace, shift_indices)
                        shifted[shift_indices:] = 0
                    else:
                        shifted = trace
                    window_trace = shifted[start_idx:end_idx]
                else:
                    window_trace = trace[start_idx:end_idx]
                    
                return np.mean((window_trace - ref_window)**2)

            # ---------------------------------------------------------
            # 2. Evaluate Original vs. Type 2 Correction
            # ---------------------------------------------------------
            # Original MSE
            trace_A_orig = self.A.iloc[:, col].values
            trace_B_orig = self.B.iloc[:, col].values
            
            mse_orig_A = get_windowed_mse(trace_A_orig, window_ref_A, start_A, end_A, shift_tau=tau_current)
            mse_orig_B = get_windowed_mse(trace_B_orig, window_ref_B, start_B, end_B)
            avg_mse_orig = (mse_orig_A + mse_orig_B) / 2.0
            
            # Try Type 2 Correction
            NL2, AB2, A2, B2 = self.correct_flip(tau_index, flip_type, how=2)
            
            # Type 2 MSE
            trace_A2 = A2.iloc[:, col].values
            trace_B2 = B2.iloc[:, col].values
            
            mse_type2_A = get_windowed_mse(trace_A2, window_ref_A, start_A, end_A, shift_tau=tau_current)
            mse_type2_B = get_windowed_mse(trace_B2, window_ref_B, start_B, end_B)
            avg_mse_type2 = (mse_type2_A + mse_type2_B) / 2.0
            
            # ---------------------------------------------------------
            # 3. Choose the Best Method
            # ---------------------------------------------------------
            if avg_mse_type2 < avg_mse_orig:
                # Type 2 successfully reduced the error
                self.NL, self.AB, self.A, self.B = NL2, AB2, A2, B2
                return 2
            else:
                # Type 2 didn't help (or made it worse), fallback to Type 1
                NL1, AB1, A1, B1 = self.correct_flip(tau_index, flip_type, how=1)
                self.NL, self.AB, self.A, self.B = NL1, AB1, A1, B1
                return 1

    def apply_pipeline(self, 
                       leak_method='Fit', 
                       leak_tau_min=0.0, 
                       leak_tau_max=5.0, 
                       leak_t_min=-7.0, 
                       leak_t_max=-1.0, 
                       win_w_type='tukey', 
                       win_tukey_alpha=0.5, 
                       win_min_time=-9.0, 
                       win_max_time=10.0, 
                       win_flat_tau_start=-0.5, 
                       win_flat_tau_end=1.5, 
                       win_min_tau=-1.5, 
                       win_max_tau=2.5, 
                       win_sub_baseline=False, 
                       win_t_base_min=-2.0, 
                       win_t_base_max=-1.0, 
                       fft2d_Nt=1024, 
                       fft2d_Ntau=512):
        """
        Runs the full 2D coherent THz spectroscopy data-processing pipeline.
        This updates:
        - self.no_bg: leakage-subtracted nonlinear signal
        - self.windowed: windowed nonlinear signal
        - self.ft_data: 2D FFT plane
        - self.freq_t, self.freq_tau: 2D FFT frequency axes
        - self.ft_1d_df: 1D time-frequency data frame
        - self.fft_A_avg, self.fft_B_avg: average linear reference spectrums
        """
        # 1. Leak subtraction/fitting
        if leak_method == 'Average':
            self.no_bg = subtract_leak_NL(self.NL, leak_tau_min, leak_tau_max, leak_t_min, leak_t_max, tau_step=self.tau_step)
        elif leak_method == 'Fit':
            self.no_bg, _ = fit_leak_NL(self.NL, self.A, leak_tau_min, leak_tau_max, leak_t_min, leak_t_max, tau_step=self.tau_step)
        else:
            self.no_bg = self.NL.copy()

        # 2. Time-domain windowing
        t_window_param = (win_w_type, win_tukey_alpha) if win_w_type == 'tukey' else win_w_type
        self.windowed = window_2d(self.no_bg, t_window=t_window_param, 
                                  min_time=win_min_time, max_time=win_max_time,
                                  flat_tau_start=win_flat_tau_start, flat_tau_end=win_flat_tau_end,
                                  min_tau=win_min_tau, max_tau=win_max_tau,
                                  subtract_baseline=win_sub_baseline, 
                                  t_base_min=win_t_base_min, t_base_max=win_t_base_max)

        # 3. 2D FFT
        self.do_2dfft(data=self.windowed, window=None, Nt=fft2d_Nt, Ntau=fft2d_Ntau)

        # 4. 1D FFT over all taus (time-frequency map)
        pad_p2 = int(max(1, np.log2(fft2d_Nt)))
        self.ft_1d_df, _ = do_fft_all_taus(self.windowed, window=None, min_time=-np.inf, max_time=np.inf, pad_power2=pad_p2)

        # 5. Average linear reference spectra (with windowing)
        fft_B_win_df, _ = do_fft_all_taus(
            self.B, window=t_window_param, 
            min_time=win_min_time, 
            max_time=win_max_time, 
            pad_power2=pad_p2
        )
        self.fft_B_avg = fft_B_win_df.drop(columns='freq').values.mean(axis=1)

        fft_A_win_df, _ = do_fft_all_taus(
            self.A, window=t_window_param, 
            min_time=win_min_time, 
            max_time=win_max_time, 
            pad_power2=pad_p2
        )
        self.fft_A_avg = fft_A_win_df.drop(columns='freq').values.mean(axis=1)

    def get_mapped_1d_fft(self, fft_1d_avg):
        """Maps 1D pulse FFT onto the 2D full probe frequency axis (freq_t)."""
        if not hasattr(self, 'ft_1d_df') or self.ft_1d_df is None:
            raise ValueError("No 1D FFT data found. Run apply_pipeline() first.")
        freq_1d = self.ft_1d_df['freq'].values
        interp_r = np.interp(np.abs(self.freq_t), freq_1d, np.real(fft_1d_avg))
        interp_i = np.interp(np.abs(self.freq_t), freq_1d, np.imag(fft_1d_avg))
        sign_f = np.sign(self.freq_t)
        sign_f[sign_f == 0] = 1 
        return interp_r + 1j * (interp_i * sign_f)

    def get_normalized_2d_data(self, norm_method='None'):
        """Returns normalized complex 2D FFT data."""
        if self.ft_data is None:
            raise ValueError("No 2D FFT data found. Run apply_pipeline() or do_2dfft() first.")
            
        z_comp = self.ft_data.copy()
        norm_ch = 'A' if 'A-pulse' in norm_method else 'B' if 'B-pulse' in norm_method else None
        
        if norm_ch and 'FFT' in norm_method:
            avg_fft = getattr(self, f'fft_{norm_ch}_avg', None)
            if avg_fft is not None:
                mapped = self.get_mapped_1d_fft(avg_fft)
                conj = np.conj(mapped)[np.newaxis, :]
                mag_sq = (np.abs(mapped)**2)[np.newaxis, :]
                z_comp = 2 * (z_comp * conj) / mag_sq
        elif norm_ch and 'Power' in norm_method:
            avg_fft = getattr(self, f'fft_{norm_ch}_avg', None)
            if avg_fft is not None:
                scalar_norm = np.sum(np.abs(avg_fft))
                z_comp = z_comp / scalar_norm
                
        return z_comp

    def get_2d_plot_data(self, value_to_plot='Amplitude', log_scale=False, norm_method='None'):
        """Gets the 2D Z matrix for plotting."""
        z_comp = self.get_normalized_2d_data(norm_method)
        
        if value_to_plot == 'Amplitude': z_2d = np.abs(z_comp)
        elif value_to_plot == 'Real': z_2d = np.real(z_comp)
        elif value_to_plot == 'Imaginary': z_2d = np.imag(z_comp)
        elif value_to_plot == 'Phase': z_2d = np.angle(z_comp)
        else: raise ValueError(f"Unknown value_to_plot: {value_to_plot}")
        
        if log_scale and value_to_plot != 'Phase':
            z_2d = np.log10(np.where(np.abs(z_2d) > 0, np.abs(z_2d), 1e-10))
        return z_2d

    def get_tf_plot_data(self, value_to_plot='Amplitude', log_scale=False, norm_method='None'):
        """Gets the time-frequency Z matrix for plotting."""
        if not hasattr(self, 'ft_1d_df') or self.ft_1d_df is None:
            raise ValueError("No 1D FFT data found. Run apply_pipeline() first.")
            
        z_comp = self.ft_1d_df.drop(columns='freq').values.T
        norm_ch = 'A' if 'A-pulse' in norm_method else 'B' if 'B-pulse' in norm_method else None
        
        if norm_ch and 'FFT' in norm_method:
            avg_fft = getattr(self, f'fft_{norm_ch}_avg', None)
            if avg_fft is not None:
                B_conj = np.conj(avg_fft)[np.newaxis, :]
                B_mag_sq = (np.abs(avg_fft)**2)[np.newaxis, :]
                z_comp = 2 * (z_comp * B_conj) / B_mag_sq
        elif norm_ch and 'Power' in norm_method:
            avg_fft = getattr(self, f'fft_{norm_ch}_avg', None)
            if avg_fft is not None:
                scalar_norm = np.sum(np.abs(avg_fft))
                z_comp = z_comp / scalar_norm
                
        if value_to_plot == 'Amplitude': z_tf = np.abs(z_comp)
        elif value_to_plot == 'Real': z_tf = np.real(z_comp)
        elif value_to_plot == 'Imaginary': z_tf = np.imag(z_comp)
        elif value_to_plot == 'Phase': z_tf = np.angle(z_comp)
        else: raise ValueError(f"Unknown value_to_plot: {value_to_plot}")
        
        if log_scale and value_to_plot != 'Phase':
            z_tf = np.log10(np.where(np.abs(z_tf) > 0, np.abs(z_tf), 1e-10))
        return z_tf

    def get_cross_section(self, line_def, x_axis_type, y_axis_type, norm_method='None'):
        """Extracts a slice along a line def: {'m', 'b', 'is_vertical', 'x_val'}."""
        z_comp = self.get_normalized_2d_data(norm_method)
        
        interp_r = RegularGridInterpolator((self.freq_tau, self.freq_t), np.real(z_comp), bounds_error=False, fill_value=np.nan)
        interp_i = RegularGridInterpolator((self.freq_tau, self.freq_t), np.imag(z_comp), bounds_error=False, fill_value=np.nan)
        
        t_min, t_max = self.freq_t.min(), self.freq_t.max()
        tau_min, tau_max = self.freq_tau.min(), self.freq_tau.max()
        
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
        else: raise ValueError(f"Unknown y_axis_type: {y_axis_type}")
        
        if x_axis_type == "Probe Frequency (ν_t)":
            return vt_arr, y_vals, "Probe Frequency ν_t (THz)"
        return vtau_arr, y_vals, "Excitation Frequency ν_τ (THz)"

    def get_2d_projections(self, value_to_plot='Amplitude', norm_method='None'):
        """Calculates positive-frequency projections (integrals) onto ν_t and ν_τ."""
        z_comp = self.get_normalized_2d_data(norm_method)
        
        if value_to_plot == 'Amplitude': z_2d = np.abs(z_comp)
        elif value_to_plot == 'Real': z_2d = np.real(z_comp)
        elif value_to_plot == 'Imaginary': z_2d = np.imag(z_comp)
        elif value_to_plot == 'Phase': z_2d = np.angle(z_comp)
        else: raise ValueError(f"Unknown value_to_plot: {value_to_plot}")
        
        pos_t_mask = self.freq_t >= 0
        freq_t_pos = self.freq_t[pos_t_mask]
        z_2d_pos = z_2d[:, pos_t_mask]
        
        proj_probe = np.sum(z_2d_pos, axis=0) 
        proj_exc = np.sum(z_2d_pos, axis=1)   
        
        return freq_t_pos, proj_probe, proj_exc

