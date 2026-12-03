import os
import re
from datetime import datetime
import numpy as np      # type: ignore
from scipy.fft import rfft, rfftfreq        # type: ignore
from scipy.optimize import minimize         # type: ignore
from scipy.interpolate import PchipInterpolator  # type: ignore
from tqdm import tqdm           # type: ignore


from .fft_utils import *
from .import_utils import *
from .misc import *
from .tds_analysis import *


def get_T_trts(ref_df, ref_amp, ref_phase, pump_df, pump_amp, pump_phase, freqs_for_fit=[2,4], 
               ref_amp_std=None, ref_phase_std=None, pump_amp_std=None, pump_phase_std=None):
    """
    Calculates the transmission or reflection amplitude and phase using reference and pumped data. 
    TO-DO: Remove ref_df and pump_df.

    Parameters:
    ref_df (DataFrame): DataFrame containing reference data, where the first column is frequency and subsequent
                        columns correspond to time delays.
    ref_amp (DataFrame): DataFrame containing the amplitude of the reference signal, where the first column
                         is frequency and subsequent columns correspond to time delays.
    ref_phase (DataFrame): DataFrame containing the phase of the reference signal, where the first column
                           is frequency and subsequent columns correspond to time delays.
    pump_df (DataFrame): DataFrame containing the pumped data, where the first column is frequency and subsequent
                         columns correspond to time delays.
    pump_amp (DataFrame): DataFrame containing the amplitude of the pumped signal, where the first column
                          is frequency and subsequent columns correspond to time delays.
    pump_phase (DataFrame): DataFrame containing the phase of the pumped signal, where the first column
                            is frequency and subsequent columns correspond to time delays.
    freqs_for_fit (list, optional): List of indices corresponding to frequencies used for fitting. Default is [2, 4].

    Returns:
    T_df (DataFrame): DataFrame containing the calculated transmission (or reflection) amplitudes for each time delay.
    phase_df (DataFrame): DataFrame containing the calculated transmission (or reflection) phases for each time delay.
    """
    T_df = pd.DataFrame()
    phase_df = pd.DataFrame()

    if ref_amp_std is not None:
        T_std_df = pd.DataFrame()
        phase_std_df = pd.DataFrame()

        for i, time in enumerate(ref_amp.columns[1:]):
            T_amp = pump_amp[time] / ref_amp[time]
            T_phase_raw = np.unwrap(  pump_phase[time] - ref_phase[time]  )

            # Remove 2pi offset
            mask = (ref_amp.iloc[:,0] > freqs_for_fit[0]) & (ref_amp.iloc[:,0] < freqs_for_fit[1])
            pars, _ = curve_fit(lambda x, a, b: a * x + b, ref_amp.iloc[:,0][mask], T_phase_raw[mask])    # Fit phase to a linear function to remove offset
            T_phase = T_phase_raw - 2 * np.pi * round(pars[1] / (2 * np.pi))

            T_amp_std = T_amp * np.sqrt((pump_amp_std[time] / pump_amp[time])**2 + (ref_amp_std[time] / ref_amp[time])**2)
            T_phase_std = np.sqrt(pump_phase_std[time]**2 + ref_phase_std[time]**2)

            T_df.insert(i, time, T_amp, True)
            phase_df.insert(i, time, T_phase, True)
            T_std_df.insert(i, time, T_amp_std, True)
            phase_std_df.insert(i, time, T_phase_std, True)

        T_df.insert(0, 'freq', ref_amp.iloc[:,0], True)
        phase_df.insert(0, 'freq', ref_amp.iloc[:,0], True)
        T_std_df.insert(0, 'freq', ref_amp.iloc[:,0], True)
        phase_std_df.insert(0, 'freq', ref_amp.iloc[:,0], True)

        return T_df, phase_df, T_std_df, phase_std_df

    else:
        for i, time in enumerate(ref_amp.columns[1:]):
            T_amp = pump_amp[time] / ref_amp[time]
            T_phase = np.unwrap(  pump_phase[time] - ref_phase[time]  )

            T_df.insert(i, time, T_amp, True)
            phase_df.insert(i, time, T_phase, True)

        T_df.insert(0, 'freq', ref_amp.iloc[:,0], True)
        phase_df.insert(0, 'freq', ref_amp.iloc[:,0], True)

        return T_df, phase_df



def sig_tinkham_all(Amps, Phases, d, n, reflection=False, Amps_err=None, Phases_err=None):
    """
    Calculates the change in conductivity using Tinkham's formula for a given set of transmission amplitudes and phases.

    Parameters:
    Amps (DataFrame): DataFrame containing transmission amplitudes, where the first column is frequency
                        and subsequent columns correspond to different time delays.
    Phases (DataFrame): DataFrame containing transmission phases, where the first column is frequency
                          and subsequent columns correspond to different time delays.
    d (float): Thickness of the sample.
    n (float or ndarray): Complex efractive index of the substrate.
    reflection (bool, optional): If true, assumes the experiment was performed in reflection geometry. If falses, assumes it's in transmission.

    Returns:
    dsig_df (DataFrame): DataFrame containing the calculated change in conductivity for each time delay,
                         with the first column as frequency.
    """
    dsig_df = pd.DataFrame()

    freqs = Amps.iloc[:,0] 
    for i, time in enumerate(Amps.columns[1:]):
        exp_amp = Amps[time]
        exp_phase = Phases[time]
        if reflection:
            R = exp_amp * np.exp(1j*exp_phase)
            dsig = (1 - n**2) * (1-R) / (Z0 * d * ( (1+R) + n*(1-R) ))
        else:
            dsig = (1 + n)/(Z0*d) * (1/(exp_amp*np.exp(1J*exp_phase)) - 1)     # Same as sig_tinkham()
        
        dsig_df.insert(i, time, dsig, True)

    dsig_df.insert(0, 'freq', freqs, True)

    if (Amps_err is not None) and (Phases_err is not None):
        dsig_err_df = pd.DataFrame()
        for i, time in enumerate(Amps.columns[1:]):
            amp = Amps[time]
            phase = Phases[time]
            amp_err = Amps_err[time]
            phase_err = Phases_err[time]
            sig_err = sig_tinkham_err(amp, phase, d, n, reflection, amp_err, phase_err)

            dsig_err_df.insert(i, time, sig_err, True)
        
        dsig_err_df.insert(0, 'freq', freqs, True)
        
        return dsig_df, dsig_err_df

    else:
        return dsig_df



def minimize_err_at_freq_trts(dsig, freq, T_function, sig0, T_pars, exp_amp, exp_phase, method='Powell', bound_offset=1e2):
    """
    Minimizes the error between the calculated and experimental transmission values at a specific frequency.

    Parameters:
    dsig (complex): The complex change in conductivity at the given frequency.
    freq (float): The frequency at which to minimize the error.
    T_function (callable): The transmission (or reflection) function used to calculate theoretical transmission (or reflection) values.
    sig0 (complex): The equilibrium conductivity value.
    T_pars (list): Parameters to be passed to the transmission (or reflection) function.
    exp_amp (float): Experimental amplitude value.
    exp_phase (float): Experimental phase value.
    method (str, optional): The optimization method to use (default is 'Powell').
    bound_offset (float, optional): The offset for bounds on the real part of the conductivity (default is 1e2).

    Returns:
    result (OptimizeResult): The result of the optimization process, containing information about the minimum found,
                             the value of the objective function at that point, and success/failure status.
    """
    err_func_simp = lambda x: error_function(x[0] + 1j*x[1], freq, T_function, [sig0, *T_pars], exp_amp, exp_phase)
    result = minimize(err_func_simp, [np.real(dsig), np.imag(dsig)], method=method, bounds=((-np.real(sig0) - bound_offset, np.inf), (-np.inf, np.inf)))

    return result



def minimize_err_trts(dsig0, freqs, T_function, sig0s, T_pars, exp_amp, exp_phase, exp_freqs, method='Powell', start_from='high', bound_offset=1e2, d_tink=100e-9, nsub_tink=1, txt=True):
    """
    Minimizes the error between calculated and experimental transmission values over all frequencies.

    Parameters:
    dsig0 (complex): The initial guess for the complex change in conductivity.
    freqs (ndarray): Frequencies at which to minimize the error.
    T_function (callable): User defined transmission (or reflection) function used to calculate theoretical transmission (or reflection).
        Must have conductivity as 1st parameter, frequency as 2nd, and equilibrium conductivity as 3rd.
    sig0s (ndarray): Equilibrium conductivity values calculated at frequencies "freqs".
    T_pars (list): Additional parameters to be passed to the transmission function.
    exp_amp (ndarray): Experimental amplitude values.
    exp_phase (ndarray): Experimental phase values.
    exp_freqs (ndarray): Experimental frequencies values.
    method (str, optional): The optimization method to use (default is 'Powell').
    start_from (str, optional): 'low', 'high', 'tinkham' or 'tinkham-ref'. Indicates the starting point for optimization. 'low' goes from low to high frequencies, 
        'high' goes from high to low frequencies, 'tinkham' uses the Tinkham approximation to give the initial conductivities in each frequency, and
        'tinkham-ref' does the same but in reflection instead of transmission. 
    bound_offset (float, optional): The offset for bounds on the real part of the conductivity (default is 1e2).
    d_tink (float, optional): Thickness parameter used in Tinkham approximation (default is 100 nm).
    nsub_tink (float, optional): Substrate index used in Tinkham approximation (default is 1).
    txt (bool, optional): If True, print information about the process.

    Returns:
    dsigs (ndarray): The optimized complex change in conductivity for each frequency.
    T_amps (ndarray): The calculated transmission amplitudes at the optimized conductivity values.
    T_phases (ndarray): The calculated transmission phases at the optimized conductivity values.
    """
    # Interpolating the experimental amplitude and phase to the given frequencies
    amp_interp = PchipInterpolator(exp_freqs, exp_amp)
    phase_interp = PchipInterpolator(exp_freqs, exp_phase)

    # start_from can be "low", "high", "tinkham" or "tinkham-ref"
    dsigs = np.zeros(len(freqs), dtype=complex)
    T_amps = np.zeros(len(freqs))
    T_phases = np.zeros(len(freqs))

    if (start_from == 'tinkham') or (start_from == 'Tinkham'):
        if txt: print(f'Using Tinkham as initial guess with d={d_tink/1e-9:.0f} nm, and n_sub={nsub_tink:.2f}')

        amps = amp_interp(freqs)
        phases = phase_interp(freqs)
        for j in range(len(freqs)):       
            result = minimize_err_at_freq_trts(sig_tinkham(np.array([freqs[j], amps[j], phases[j]]), d_tink, nsub_tink), freqs[j], T_function, sig0s[j], T_pars, amps[j], phases[j], method=method, bound_offset=bound_offset)
            dsigs[j] = result.x[0] + 1J*result.x[1]

            T_amps[j], T_phases[j] = T_function(dsigs[j], freqs[j], sig0s[j], *T_pars)
        
        return dsigs, T_amps, T_phases
    
    elif (start_from == 'tinkham-ref') or (start_from == 'Tinkham-Ref'):
        if txt: print(f'Using Tinkham in reflection as initial guess with d={d_tink/1e-9:.0f} nm, and n_sub={nsub_tink:.2f}')

        amps = amp_interp(freqs)
        phases = phase_interp(freqs)
        for j in range(len(freqs)):       
            result = minimize_err_at_freq_trts(sig_tinkham(np.array([freqs[j], amps[j], phases[j]]), d_tink, nsub_tink, reflection=True), freqs[j], T_function, sig0s[j], T_pars, amps[j], phases[j], method=method, bound_offset=bound_offset)
            dsigs[j] = result.x[0] + 1J*result.x[1]

            T_amps[j], T_phases[j] = T_function(dsigs[j], freqs[j], sig0s[j], *T_pars)
        
        return dsigs, T_amps, T_phases

    else:
        if (start_from == 'low') or (start_from == 'Low'):
            func = np.min
            argfunc = np.argmin
        elif (start_from == 'high') or (start_from == 'High'):
            func = np.max
            argfunc = np.argmax
        else:
            if txt: print('Invalid "start_from". Options are "low", "high", "tinkham" or "tinkham-ref". Starting from high frequencies instead.')
            func = np.max
            argfunc = np.argmax

        freq0 = func(freqs)
        amp0 = amp_interp(freq0)
        phase0 = phase_interp(freq0)       

        sig0 = sig0s[ argfunc(freqs) ]
        result = minimize_err_at_freq_trts(dsig0, freq0, T_function, sig0, T_pars, amp0, phase0, method=method, bound_offset=bound_offset)

        if not result.success:
            if txt: print('Initial guess was too off. Trying with Tinkham approximation as initial guess.')

            dsig0 = sig_tinkham(np.array([freq0, amp0, phase0]), d_tink, nsub_tink)

            result = minimize_err_at_freq_trts(dsig0, freq0, T_function, sig0, T_pars, amp0, phase0, method=method, bound_offset=bound_offset)

            if not result.success:
                print('OPTIMIZATION FAILED. Change initial guess, transfer function or solver method.')

                return dsigs, T_amps, T_phases
        

        for i in range(len(freqs)):       
            if (start_from == 'low') or (start_from == 'Low'):
                j = i
            else:
                j = len(freqs)-1 - i
        
            amp = amp_interp(freqs[j])
            phase = phase_interp(freqs[j]) 

            result = minimize_err_at_freq_trts(result.x[0] + 1j*result.x[1], freqs[j], T_function, sig0s[j], T_pars, amp, phase, method=method, bound_offset=bound_offset)
            dsigs[j] = result.x[0] + 1J*result.x[1]

            T_amps[j], T_phases[j] = T_function(dsigs[j], freqs[j], sig0s[j], *T_pars)


        return dsigs, T_amps, T_phases


    

def minimize_err_trts_all(T_amps, T_phases, freqs, T_function, sig0, T_pars, method='Powell', dsig0=0, start_from='tinkham', bound_offset=1e2, d_tink=100e-9, nsub_tink=1):
    """
    Minimizes the error and calculates the conductivity for all time delays between calculated and experimental transmission values over a range of frequencies.

    Parameters:
    T_amps (pd.DataFrame): Experimental amplitude values for each time step and frequency.
    T_phases (pd.DataFrame): Experimental phase values for each time step and frequency.
    freqs (ndarray): Frequencies at which to minimize the error.
    T_function (callable): The transmission function used to calculate theoretical transmission values.
    sig0 (ndarray): Initial conductivity values for each frequency.
    T_pars (list): Parameters to be passed to the transmission function.
    method (str, optional): The optimization method to use (default is 'Powell').
    dsig0 (complex, optional): The initial guess for the complex change in conductivity.
    start_from (str, optional): Indicates the starting point for optimization ('low', 'high', 'tinkham', or 'tinkham-ref'). See minimize_err_trts for details.
    bound_offset (float, optional): The offset for bounds on the real part of the conductivity (default is 1e2).
    d_tink (float, optional): Thickness parameter used in Tinkham approximation (default is 100 nm).
    nsub_tink (float, optional): Substrate index used in Tinkham approximation (default is 1).

    Returns:
    dsig_df (pd.DataFrame): The optimized complex change in conductivity for each time step and frequency.
    T_amps_fit (pd.DataFrame): The calculated transmission amplitudes at the optimized conductivity values for each time step and frequency.
    T_phases_fit (pd.DataFrame): The calculated transmission phases at the optimized conductivity values for each time step and frequency.
    """    
    dsig_df = pd.DataFrame()
    T_amps_fit = pd.DataFrame()
    T_phases_fit = pd.DataFrame()

    exp_freqs = T_amps['freq']    
    for i, time in enumerate(tqdm(T_amps.columns[1:])):
        exp_amp = T_amps[time]
        exp_phase = T_phases[time]

        dsig, T_amp_fit, T_phase_fit = minimize_err_trts(dsig0, freqs, T_function, sig0, T_pars, exp_amp, exp_phase, exp_freqs, method=method, \
                                            start_from=start_from, bound_offset=bound_offset, d_tink=d_tink, nsub_tink=nsub_tink, txt=False)

        dsig_df.insert(i, time, dsig, True)
        T_amps_fit.insert(i, time, T_amp_fit, True)
        T_phases_fit.insert(i, time, T_phase_fit, True)

    
    
    dsig_df.insert(0, 'freq', freqs, True)
    T_amps_fit.insert(0, 'freq', freqs, True)
    T_phases_fit.insert(0, 'freq', freqs, True)


    return dsig_df, T_amps_fit, T_phases_fit






# =====================================================================================
# Raw TRTS data import. Parametrised version of scripts/AverageFD.py, so that it can be
# called from scripts and GUIs without editing global variables.
# =====================================================================================

def parse_trts_header(filename):
    """
    Reads the header (first line) of a TRTS '* Average.*' file.

    Parameters:
    filename (str): Path to the average file.

    Returns:
    dict: 'header' (full line), 'pump_time' (ps, NaN if absent), 'n_averages' (int or None),
          'sensitivity', a dict {1: V, 2: V} with the lock-in sensitivities in volts (None if absent, e.g. from
          'Lock-In 1: 100 mV/nA, 100 ms'), and 'fields', a dict with every 'key: value' pair in the header.
    """
    with open(filename) as open_file:
        line = open_file.readline().strip()

    meta = {'header': line, 'fields': {}}
    m = re.search(r'Pump Probe Time:\s*([-+\d.eE]+)\s*ps', line)
    meta['pump_time'] = float(m.group(1)) if m else np.nan
    m = re.search(r'Averages:\s*(\d+)', line)
    meta['n_averages'] = int(m.group(1)) if m else None

    prefixes = {'': 1.0, 'm': 1e-3, 'u': 1e-6, 'µ': 1e-6, 'μ': 1e-6, 'n': 1e-9}
    meta['sensitivity'] = {}
    for ch in (1, 2):
        m = re.search(rf'Lock-In\s*{ch}\s*:\s*([\d.eE+-]+)\s*([numuµμ]?)V', line)
        meta['sensitivity'][ch] = float(m.group(1)) * prefixes[m.group(2)] if m else None

    for part in line.split(' - ')[1:]:
        if ':' in part:
            key, value = part.split(':', 1)
            meta['fields'][key.strip()] = value.strip()

    return meta


def get_trts_average_list(folder, posfix='.d25', marker='Average'):
    """
    Finds the average files of a TRTS measurement, one per pump-probe delay, named like
    'PREFIX HHMM Average.d25' (e.g. 'UBB Jan13 1900 Average.d25').

    Parameters:
    folder (str): Folder with the data files.
    posfix (str): Extension of the data files.
    marker (str): Word that identifies the average files.

    Returns:
    list of dict: One entry per file, sorted by acquisition date/time, with keys 'file', 'path',
                  'prefix' (e.g. 'UBB Jan13 ') and 'time' (e.g. '1900').
    """
    pattern = re.compile(r'^(?P<prefix>.*\D)(?P<time>\d{3,4})\s*' + re.escape(marker) + re.escape(posfix) + r'$')

    entries = []
    for f in os.listdir(folder):
        m = pattern.match(f)
        if m and os.path.isfile(os.path.join(folder, f)):
            entries.append({'file': f, 'path': os.path.join(folder, f), 'prefix': m.group('prefix'), 'time': m.group('time')})

    def sort_key(e):
        # Same convention as AverageFD: date in the last word of the prefix, followed by HHMM
        try:
            return (0, datetime.strptime(e['prefix'].split()[-1] + e['time'], '%b%d%H%M'), e['file'])
        except (ValueError, IndexError):
            return (1, datetime.min, e['file'])

    return sorted(entries, key=sort_key)


def find_trts_scan_files(folder, prefix, time, posfix='.d25', n_averages=1, max_search=100, stop_time=None):
    """
    Finds the individual scans that belong to one average file. Scans are named 'PREFIX HHMM.posfix', with
    HHMM starting at the time of the average file and increasing.

    Parameters:
    folder (str): Folder with the data files.
    prefix (str): File prefix (e.g. 'UBB Jan13 ').
    time (str): Time stamp of the average file (e.g. '1900').
    posfix (str): Extension of the data files.
    n_averages (int): Number of scans to look for.
    max_search (int): Maximum number of time stamps tried after 'time'.
    stop_time (int or None): Time stamp at which the search stops (excluded). Used so that the scans of
                             the next delay are not taken.

    Returns:
    list of str: Names of the scan files found (at most n_averages).
    """
    width = len(time)
    files = []
    i = 0
    while len(files) < n_averages and i <= max_search:
        t = int(time) + i
        if (stop_time is not None) and (t >= stop_time):
            break
        name = f"{prefix}{t:0{width}d}{posfix}"
        if os.path.exists(os.path.join(folder, name)):
            files.append(name)
        i += 1

    return files


def _combine_channels(E1, E2, ref_sign):
    """Returns (E_ref, E_pump) from the two lock-in channels, following AverageFD."""
    if ref_sign == '-':
        return E1 - E2, E1 + E2
    elif ref_sign == '+':
        return E1 + E2, E1 - E2
    elif ref_sign in ('0', ''):
        return E1, E2
    raise ValueError("Invalid ref_sign. Use '-', '+' or '0'.")


def _complex_mean_err(spectra, freq, subt_phase_offs=True, subt_phase_freqs=(1.5, 3), phase_err_method='unwrap'):
    """
    Averages complex spectra (n_scans x n_freq) and returns the mean and the standard errors of amplitude and phase.
    phase_err_method='unwrap': each scan's phase is unwrapped along frequency and, if subt_phase_offs, its 2pi offset
    is removed by a linear fit in subt_phase_freqs. phase_err_method='phasor': the phase error is calculated from the
    deviation of each scan from the mean phasor, angle(F_i / <F>), which needs no unwrapping.
    """
    n = len(spectra)
    mean = np.mean(spectra, axis=0)
    if n < 2:
        return mean, np.zeros(len(freq)), np.zeros(len(freq))

    amp = np.abs(spectra)
    amp_err = np.std(amp, ddof=1, axis=0) / np.sqrt(n)
    if phase_err_method == 'phasor':
        with np.errstate(divide='ignore', invalid='ignore'):
            dev = np.angle(spectra / mean[np.newaxis, :])
        return mean, amp_err, np.nan_to_num(np.std(dev, ddof=1, axis=0)) / np.sqrt(n)

    angle = np.unwrap(np.angle(spectra), axis=1)
    if subt_phase_offs:
        mask = (freq > subt_phase_freqs[0]) & (freq < subt_phase_freqs[1])
        if np.sum(mask) >= 2:
            for i in range(n):
                _, b = np.polyfit(freq[mask], angle[i][mask], 1)
                angle[i] = angle[i] - 2 * np.pi * round(b / (2 * np.pi))

    phase_err = np.std(angle, ddof=1, axis=0) / np.sqrt(n)
    return mean, amp_err, phase_err


def average_trts_scans(raw_list, max_t_bg=0.3, multiply_ch1=1.0, multiply_ch2=1.0, ref_sign='-', window=('tukey', 0.6),
                       pad_power2=1, subt_phase_offs=True, subt_phase_freqs=(1.5, 3), channels=(1, 2), phase_err_method='unwrap',
                       max_time=None):
    """
    Processes and averages the scans of one pump-probe delay, as in AverageFD: background subtraction, scaling of the
    lock-in channels, calculation of E_ref and E_pump, clipping of the time window, and averaging both in the time and
    Fourier domains.

    Parameters:
    raw_list (list of ndarray): Raw scans, each as loaded by np.genfromtxt(file).transpose().
    max_t_bg (float): Signal before this time (ps) is averaged and subtracted as background.
    max_time (float or None): If given (> 0), the scans are clipped to 0 <= t <= max_time (ps) after the background
                              subtraction, before the FFT and the averages. None or 0 keeps the full time window.
    multiply_ch1, multiply_ch2 (float or list): Multiplicative factors of each lock-in channel. Either one value, or one
                                                value per scan (e.g. when the lock-in sensitivity changed between scans).
    ref_sign (str): '-' gives E_ref = E1 - E2 and E_pump = E1 + E2; '+' the opposite; '0' gives E_ref = E1, E_pump = E2.
    window (str or tuple): Window applied before the FFT. scipy.get_window() names, or 'hann-sin', 'hann-log'.
    pad_power2 (int): Power of 2 to zero-pad the data to before the FFT. 1 pads to the next power of 2. 0 does not pad.
    subt_phase_offs (bool): If True, removes 2pi offsets of each scan's phase before calculating the phase error.
    subt_phase_freqs (list): Frequency range (THz) of the linear fit used to find the 2pi offsets.
    phase_err_method (str): 'unwrap' (as AverageFD, with the 2pi offset subtraction above) or 'phasor' (deviation of each
                            scan from the mean phasor, which needs no unwrapping).
    channels (tuple): Columns of the raw files that hold lock-in channels 1 and 2.

    Returns:
    dict: 'time' and 'freq' axes; 'td' with (average, standard error) of 'E1', 'E2', 'ERef', 'EPump';
          'fd' with (complex average, amplitude error, phase error) of the same signals; 'scans', an array
          (n_scans x 5 x n_time) with time, E1, E2, E_ref and E_pump of each processed scan; 'raw_mean', the mean of
          all raw columns without any processing.
    """
    c1, c2 = channels
    m1 = np.broadcast_to(np.asarray(multiply_ch1, dtype=float), (len(raw_list),))
    m2 = np.broadcast_to(np.asarray(multiply_ch2, dtype=float), (len(raw_list),))
    scans = []
    for raw, f1, f2 in zip(raw_list, m1, m2):
        d = back_sub(np.array([raw[0], raw[c1], raw[c2]]), max_t_bg, channel2=True)
        E1, E2 = d[1] * f1, d[2] * f2
        ERef, EPump = _combine_channels(E1, E2, ref_sign)
        scans.append(np.array([d[0], E1, E2, ERef, EPump]))
    scans = np.array(scans)
    if max_time is not None and max_time > 0:
        keep = (scans[0][0] >= 0) & (scans[0][0] <= max_time)
        if keep.sum() < 2:
            raise ValueError(f"Maximum time {max_time} ps leaves fewer than 2 time points.")
        scans = scans[:, :, keep]
    time = scans[0][0]
    names = ['E1', 'E2', 'ERef', 'EPump']

    # Time domain: average and standard error
    td = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for a, b in [('E1', 'E2'), ('ERef', 'EPump')]:
            avg = avg_err_files([np.array([s[0], s[1 + names.index(a)], s[1 + names.index(b)]]) for s in scans], channel2=True)
            td[a] = (avg[1], np.nan_to_num(avg[3]))
            td[b] = (avg[2], np.nan_to_num(avg[4]))

    # Fourier domain: window, pad, FFT of each scan, then average
    N = len(time)
    dt = abs(time[1] - time[0])
    w = get_asym_window(window, N)
    if pad_power2 == 0:
        n_fft = N
    else:
        if 2**pad_power2 < N:
            pad_power2 = int(np.log2(N)) + 1
        n_fft = 2**pad_power2
        w = pad_to_power2(w, pad_power2)
    freq = rfftfreq(n_fft, dt)

    fd = {}
    for k, name in enumerate(names):
        padded = [s[1 + k] if n_fft == N else pad_to_power2(s[1 + k], pad_power2) for s in scans]
        spectra = np.array([rfft(p * w) for p in padded])
        fd[name] = _complex_mean_err(spectra, freq, subt_phase_offs, subt_phase_freqs, phase_err_method)

    return {'time': time, 'freq': freq, 'td': td, 'fd': fd, 'scans': scans, 'raw_mean': np.mean(np.array(raw_list), axis=0)}


def lockin_scale_factors(meta, full_scale=10.0):
    """
    Factors that convert the saved lock-in outputs into volts, from the sensitivities in the header of an average file.
    The lock-in output is assumed to give `full_scale` (10 V) at full sensitivity, so factor = sensitivity / full_scale
    (a 100 mV sensitivity gives 1/100). Channels without a sensitivity in the header get None.

    Parameters:
    meta (dict): Output of parse_trts_header().
    full_scale (float): Lock-in output at full scale, in the units saved in the files.

    Returns:
    tuple: (factor channel 1, factor channel 2).
    """
    sens = meta.get('sensitivity', {})
    return tuple(sens.get(ch) / full_scale if sens.get(ch) is not None else None for ch in (1, 2))


def _robust_z(x):
    """(x - median) / (1.4826 * MAD), the robust equivalent of a z-score. NaNs are ignored."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        mad = np.nanstd(x) or 1.0
    return (x - med) / mad


def _amp_shift_fit(t, y, ref, n_iter=3):
    """
    Fits y(t) ≈ a * ref(t - dt) by linearising in dt (iterated). Returns (a, dt, residual).
    """
    a, dt = 1.0, 0.0
    for _ in range(n_iter):
        r = np.interp(t - dt, t, ref)
        A = np.vstack([r, -np.gradient(r, t)]).T
        (a, adt), *_ = np.linalg.lstsq(A, y, rcond=None)
        if a == 0 or not np.isfinite(a):
            return np.nan, np.nan, y - ref
        dt += adt / a
    return a, dt, y - a * np.interp(t - dt, t, ref)


def trts_scan_quality(scans_all, scan_list, t_bg=0.3):
    """
    Quality metrics of every individual scan, each compared with the other scans of the same pump-probe delay (its
    siblings). Channel 1 (E1) of the scan is fitted to the median of its siblings as a * E1_med(t - dt), which separates
    a change of amplitude, a time shift (jitter/drift of the THz delay line) and the remaining noise.

    Parameters:
    scans_all (dict): column -> array (n_scans x 5 x n_time) of processed scans (t, E1, E2, E_ref, E_pump), all scans.
    scan_list (list of dict): One dict per scan with 'column', 'delay', 'index' (row in scans_all[column]) and 'file'.
    t_bg (float): Times below this value (ps) are used for the background noise. If they hold fewer than 5 points,
                  the first 10% of the trace is used.

    Returns:
    DataFrame with one row per scan and the columns of scan_list plus:
        'amp_pct': amplitude of E1 relative to the siblings (%), 'shift_fs': time shift relative to the siblings (fs),
        'noise': RMS of the E1 residual after removing amplitude and shift, 'noise_E2': RMS of E2 minus the siblings'
        median, 'bg': standard deviation of E1 and E2 before the pulse (all three relative to the peak of |E_ref|),
        'noise_ratio', 'noise_E2_ratio', 'bg_ratio': the same divided by their median at that delay (1 = typical),
        'z_amp', 'z_shift': robust z-scores of amplitude and shift over all scans of the data set.
    """
    rows = []
    for info in scan_list:
        S = scans_all[info['column']]
        i = info['index']
        t = S[i, 0]
        pk = np.max(np.abs(np.median(S[:, 3], axis=0))) or 1.0
        bg_mask = t < t_bg
        if bg_mask.sum() < 5:
            bg_mask = np.arange(len(t)) < max(5, len(t) // 10)
        row = dict(info)
        row['bg'] = np.sqrt(np.var(S[i, 1][bg_mask]) + np.var(S[i, 2][bg_mask])) / pk
        if len(S) < 2:
            row.update(amp_pct=np.nan, shift_fs=np.nan, noise=np.nan, noise_E2=np.nan)
        else:
            med = np.median(np.delete(S, i, axis=0), axis=0)
            a, dt, res = _amp_shift_fit(t, S[i, 1], med[1])
            row.update(amp_pct=100 * (a - 1), shift_fs=1000 * dt, noise=np.sqrt(np.mean(res**2)) / pk,
                       noise_E2=np.sqrt(np.mean((S[i, 2] - med[2])**2)) / pk)
        rows.append(row)
    q = pd.DataFrame(rows)
    if q.empty:
        return q
    for c in ['noise', 'noise_E2', 'bg']:
        q[c + '_ratio'] = q[c] / q.groupby('column', sort=False)[c].transform('median')
    q['z_amp'] = _robust_z(q['amp_pct'])
    q['z_shift'] = _robust_z(q['shift_fs'])
    return q


def flag_trts_scans(quality, ratio_threshold=1.5, z_threshold=3.5):
    """
    Flags the scans of trts_scan_quality() that stand out from their siblings: noise, E2 noise or background noise more
    than ratio_threshold times the typical value at their delay, or an amplitude change or time shift with a robust
    z-score above z_threshold. Adds the columns 'flagged' (bool) and 'reason' (str) to a copy of the table.
    """
    q = quality.copy()
    reasons = []
    for _, r in q.iterrows():
        why = []
        if r['noise_ratio'] > ratio_threshold:
            why.append(f"noise ×{r['noise_ratio']:.1f}")
        if r['noise_E2_ratio'] > ratio_threshold:
            why.append(f"E2 (pump-induced) noise ×{r['noise_E2_ratio']:.1f}")
        if r['bg_ratio'] > ratio_threshold:
            why.append(f"background noise ×{r['bg_ratio']:.1f}")
        if abs(r['z_shift']) > z_threshold:
            why.append(f"time shift {r['shift_fs']:+.0f} fs")
        if abs(r['z_amp']) > z_threshold:
            why.append(f"amplitude {r['amp_pct']:+.0f}%")
        reasons.append(", ".join(why))
    q['reason'] = reasons
    q['flagged'] = q['reason'] != ''
    return q


def trts_delay_errors(data, z_threshold=3.5):
    """
    Error level of each pump-probe delay of import_trts_rawdata(): RMS over time of the standard errors of E1 and E2,
    relative to the peak of |E_ref| (%), with robust z-scores over all delays. A delay is flagged when either z-score
    is above z_threshold.

    Returns:
    DataFrame with 'delay', 'column', 'n_scans', 'n_excluded', 'err_E1_pct', 'err_E2_pct', 'z_E1', 'z_E2', 'flagged'.
    """
    rows = []
    for f in data['files']:
        c = f['column']
        pk = np.max(np.abs(data['td']['ERef'][c].values)) or 1.0
        rows.append({'delay': f['delay'], 'column': c, 'n_scans': f['n_scans'], 'n_excluded': len(f.get('excluded_files', [])),
                     'err_E1_pct': 100 * np.sqrt(np.mean(data['td_err']['E1'][c].values**2)) / pk,
                     'err_E2_pct': 100 * np.sqrt(np.mean(data['td_err']['E2'][c].values**2)) / pk})
    df = pd.DataFrame(rows)
    df['z_E1'] = _robust_z(df['err_E1_pct'])
    df['z_E2'] = _robust_z(df['err_E2_pct'])
    df['flagged'] = (df['z_E1'] > z_threshold) | (df['z_E2'] > z_threshold)
    return df


def import_trts_rawdata(folder, posfix='.d25', marker='Average', n_averages=None, max_search=100, stop_at_next=True,
                        multiply_ch1=None, multiply_ch2=None, lockin_full_scale=10.0, first_delay=None, progress_callback=None,
                        exclude_files=None, **avg_kwargs):
    """
    Imports a TRTS measurement taken as one average file per pump-probe delay plus its individual scans, and averages
    each delay with average_trts_scans(). Repeated delays are averaged together. Results are sorted by pump-probe delay.

    Parameters:
    folder (str): Folder with the data files.
    posfix (str): Extension of the data files.
    marker (str): Word that identifies the average files.
    n_averages (int or None): Number of scans per delay. If None, read from the 'Averages:' entry of each header.
    max_search (int): Maximum number of time stamps tried when looking for scans.
    stop_at_next (bool): If True, the search for scans stops at the time stamp of the next average file.
    multiply_ch1, multiply_ch2 (float or None): Multiplicative factors of the lock-in channels. If None (default), they are
                  found for each average file from the lock-in sensitivities in its header (see lockin_scale_factors),
                  so the fields are in volts.
    lockin_full_scale (float): Lock-in output at full scale, used to convert the sensitivities into factors.
    first_delay (float or None): Pump-probe delay (ps) assigned to the first data file (first average file in acquisition
                  order). All delays are shifted by the same amount, delay = header delay + (first_delay - header delay
                  of the first file). If None, the delays in the headers are used as they are.
    progress_callback (callable or None): Called as progress_callback(i, n_total, filename) during import.
    exclude_files (list of str or None): Names of scan files left out of the averages. They are still processed, so
                  they appear in 'scans_all' and 'scan_quality'. A delay whose scans are all excluded is dropped.
    **avg_kwargs: Passed to average_trts_scans() (max_t_bg, max_time, ref_sign, window, pad_power2, subt_phase_offs,
                  subt_phase_freqs, channels, phase_err_method).

    Returns:
    dict with:
        'delays' (ndarray), 'columns' (list of str, column names used for the delays),
        'delay_offset' (float, shift applied to the header delays), 'first_file' and 'first_file_header_delay',
        'td' / 'td_err': dicts of DataFrames ('E1', 'E2', 'ERef', 'EPump') with 'time' as first column,
        'fd': dict of complex DataFrames with 'freq' as first column,
        'fd_amp_err' / 'fd_phase_err': dicts of DataFrames with the standard errors in the Fourier domain,
        'scans': dict column -> array (n_scans x 5 x n_time) of processed individual scans used in the averages,
        'scans_all': the same with every scan, excluded ones included (also for delays dropped by the exclusions),
        'scan_list': list of dicts, one per scan file ('file', 'average_file', 'delay', 'column', 'index' in
                     scans_all[column], 'excluded'),
        'scan_quality': DataFrame of trts_scan_quality() for all scans,
        'exclude_requested': sorted list of the requested exclusions, 'excluded_files': those that were found,
        'raw_mean': dict column -> array (n_columns x n_time), mean of the raw files without processing,
        'files': list of dicts describing the files used for each delay,
        'warnings': list of str.
    """
    entries = get_trts_average_list(folder, posfix=posfix, marker=marker)
    if not entries:
        raise FileNotFoundError(f"No files matching '* {marker}{posfix}' found in {folder}")

    warnings_list = []

    # Shift of all delays, so that the first data file has the delay 'first_delay'
    delay_offset = 0.0
    first_meta = parse_trts_header(entries[0]['path'])
    if first_delay is not None:
        if np.isnan(first_meta['pump_time']):
            warnings_list.append(f"{entries[0]['file']}: no 'Pump Probe Time' in header, delays not shifted.")
        else:
            delay_offset = float(first_delay) - first_meta['pump_time']
    groups = {}         # delay -> {'raw': [...], 'files': [...]}
    for idx, e in enumerate(entries):
        if progress_callback is not None:
            progress_callback(idx, len(entries), e['file'])

        meta = parse_trts_header(e['path'])
        n_avg = n_averages if n_averages else (meta['n_averages'] or 1)

        stop_time = None
        if stop_at_next:
            later = [int(o['time']) for o in entries if o['prefix'] == e['prefix'] and int(o['time']) > int(e['time'])]
            stop_time = min(later) if later else None

        scan_files = find_trts_scan_files(folder, e['prefix'], e['time'], posfix, n_avg, max_search, stop_time)
        if len(scan_files) == 0:
            warnings_list.append(f"{e['file']}: no scans found, skipped.")
            continue
        if len(scan_files) < n_avg:
            warnings_list.append(f"{e['file']}: found {len(scan_files)} of {n_avg} scans.")

        delay = meta['pump_time'] + delay_offset
        if np.isnan(delay):
            warnings_list.append(f"{e['file']}: no 'Pump Probe Time' in header, skipped.")
            continue

        f1, f2 = lockin_scale_factors(meta, lockin_full_scale)
        if multiply_ch1 is not None:
            f1 = multiply_ch1
        elif f1 is None:
            f1 = 1.0
            warnings_list.append(f"{e['file']}: no lock-in 1 sensitivity in header, channel 1 not scaled.")
        if multiply_ch2 is not None:
            f2 = multiply_ch2
        elif f2 is None:
            f2 = 1.0
            warnings_list.append(f"{e['file']}: no lock-in 2 sensitivity in header, channel 2 not scaled.")

        key = round(delay, 6)
        g = groups.setdefault(key, {'raw': [], 'files': [], 'm1': [], 'm2': []})
        g['raw'] += [np.genfromtxt(os.path.join(folder, f)).transpose() for f in scan_files]
        g['m1'] += [f1] * len(scan_files)
        g['m2'] += [f2] * len(scan_files)
        g['files'].append({'average_file': e['file'], 'scan_files': scan_files, 'header': meta['header'], 'fields': meta['fields'],
                           'sensitivity': meta['sensitivity'], 'factors': (f1, f2), 'header_delay': meta['pump_time']})

    if progress_callback is not None:
        progress_callback(len(entries), len(entries), '')

    if not groups:
        raise ValueError("No usable data found.")

    lengths = {g['raw'][0].shape[1] for g in groups.values()}
    if len(lengths) > 1:
        raise ValueError(f"Scans have different numbers of time points: {sorted(lengths)}")

    exclude = set(exclude_files or [])
    td, td_err, fd, fd_amp_err, fd_phase_err, scans, raw_mean, files = {}, {}, {}, {}, {}, {}, {}, []
    scans_all, scan_list, excluded_found = {}, [], []
    names = ['E1', 'E2', 'ERef', 'EPump']
    results = {}
    for d in sorted(groups.keys()):
        col = f'{d:g}'
        g = groups[d]
        scan_files = sum([f['scan_files'] for f in g['files']], [])
        avg_file_of = {sf: f['average_file'] for f in g['files'] for sf in f['scan_files']}
        keep = [sf not in exclude for sf in scan_files]
        res_all = average_trts_scans(g['raw'], multiply_ch1=g['m1'], multiply_ch2=g['m2'], **avg_kwargs)
        scans_all[col] = res_all['scans']
        scan_list += [{'file': sf, 'average_file': avg_file_of[sf], 'delay': d, 'column': col, 'index': i, 'excluded': not k}
                      for i, (sf, k) in enumerate(zip(scan_files, keep))]
        excl_here = [sf for sf, k in zip(scan_files, keep) if not k]
        excluded_found += excl_here
        if not any(keep):
            warnings_list.append(f"Delay {col} ps: all {len(scan_files)} scans excluded, delay left out.")
            continue
        if all(keep):
            results[col] = res_all
        else:
            sel = lambda lst: [v for v, k in zip(lst, keep) if k]
            results[col] = average_trts_scans(sel(g['raw']), multiply_ch1=sel(g['m1']), multiply_ch2=sel(g['m2']), **avg_kwargs)
        scans[col] = results[col]['scans']
        raw_mean[col] = results[col]['raw_mean']
        if len(g['files']) > 1:
            warnings_list.append(f"Delay {col} ps measured {len(g['files'])} times; all scans averaged together.")
        files.append({'delay': d, 'column': col, 'n_scans': int(sum(keep)), 'n_total': len(scan_files),
                      'average_files': [f['average_file'] for f in g['files']],
                      'scan_files': [sf for sf, k in zip(scan_files, keep) if k], 'excluded_files': excl_here,
                      'header': g['files'][0]['header'], 'fields': g['files'][0]['fields'],
                      'sensitivity': [f['sensitivity'] for f in g['files']], 'factors': [f['factors'] for f in g['files']],
                      'header_delays': [f['header_delay'] for f in g['files']]})

    if not files:
        raise ValueError("All scans are excluded.")
    missing = exclude - set(excluded_found)
    if missing:
        warnings_list.append(f"{len(missing)} excluded file(s) not found in this data set: {', '.join(sorted(missing))}")
    delays = np.array([f['delay'] for f in files])
    columns = [f['column'] for f in files]
    scan_quality = trts_scan_quality(scans_all, scan_list, t_bg=avg_kwargs.get('max_t_bg', 0.3))

    time = results[columns[0]]['time']
    freq = results[columns[0]]['freq']
    for name in names:
        td[name] = pd.DataFrame({'time': time, **{c: results[c]['td'][name][0] for c in columns}})
        td_err[name] = pd.DataFrame({'time': time, **{c: results[c]['td'][name][1] for c in columns}})
        fd[name] = pd.DataFrame({'freq': freq, **{c: results[c]['fd'][name][0] for c in columns}})
        fd_amp_err[name] = pd.DataFrame({'freq': freq, **{c: results[c]['fd'][name][1] for c in columns}})
        fd_phase_err[name] = pd.DataFrame({'freq': freq, **{c: results[c]['fd'][name][2] for c in columns}})

    return {'delays': delays, 'columns': columns, 'delay_offset': delay_offset,
            'first_file': entries[0]['file'], 'first_file_header_delay': first_meta['pump_time'], 'td': td, 'td_err': td_err, 'fd': fd,
            'fd_amp_err': fd_amp_err, 'fd_phase_err': fd_phase_err, 'scans': scans, 'raw_mean': raw_mean,
            'scans_all': scans_all, 'scan_list': scan_list, 'scan_quality': scan_quality,
            'exclude_requested': sorted(exclude), 'excluded_files': excluded_found,
            'files': files, 'warnings': warnings_list}


def save_trts_averagefd_files(data, out_dir):
    """
    Writes the output of import_trts_rawdata() in the same files and formats as scripts/AverageFD.py:
    Pumpindex.dat, PumpTimes.dat, E1.dat, E2.dat, ERef.dat, EPump.dat, ERef_fd.dat, EPump_fd.dat,
    ERef_std_fd.dat and EPump_std_fd.dat. Columns are sorted by pump-probe delay.

    Parameters:
    data (dict): Output of import_trts_rawdata().
    out_dir (str): Folder where the files are written.

    Returns:
    list of str: Paths of the written files.
    """
    os.makedirs(out_dir, exist_ok=True)
    written = []

    def save(name, arr, **kw):
        path = os.path.join(out_dir, name)
        np.savetxt(path, arr, **kw)
        written.append(path)

    n = len(data['delays'])
    save('Pumpindex.dat', np.arange(1, n + 1), fmt='%d', newline='\n')
    save('PumpTimes.dat', data['delays'], fmt='%.2f', newline='\n')

    # ERef/EPump in the time domain are always the combined signals, E1/E2 the scaled channels
    for name in ['E1', 'E2', 'ERef', 'EPump']:
        save(f'{name}.dat', data['td'][name].values, delimiter='\t', newline='\n', fmt='%-.7f')

    for name in ['ERef', 'EPump']:
        save(f'{name}_fd.dat', data['fd'][name].values, delimiter='\t', newline='\n', fmt='%-.7f')
        # Same encoding as AverageFD: |std| = amplitude error, -angle(std) = phase error
        std = data['fd_amp_err'][name].iloc[:, 1:].values * np.exp(-1j * data['fd_phase_err'][name].iloc[:, 1:].values)
        save(f'{name}_std_fd.dat', np.column_stack([data['fd'][name]['freq'].values, std]), delimiter='\t', newline='\n', fmt='%-.7f')

    return written


# =====================================================================================
# Material model of the photoexcited layer and of the unpumped material (substrate)
# =====================================================================================

def skin_depth(resistivity, wavelength, mu_r=1.0):
    """
    Classical skin depth of a conductor, delta = sqrt(2 rho / (omega mu)), at the frequency of light of a given
    wavelength. The field decays as exp(-z/delta); the intensity (and the absorbed pump) as exp(-2z/delta).

    Parameters:
    resistivity (float): DC resistivity (Ohm m).
    wavelength (float): Vacuum wavelength of the pump (m).
    mu_r (float): Relative permeability.

    Returns:
    float: Skin depth (m).
    """
    omega = 2 * np.pi * c / wavelength
    return np.sqrt(2 * resistivity / (omega * mu_r * 4e-7 * np.pi))


def read_tds_fit_params(text, source='Step2'):
    """
    Reads a fit-parameter file exported by the TDS GUI (TDSAnalysisGUI.py) and returns the dielectric model, ready
    for eps_model(). The 'Amplitude' term (a measurement correction, not part of the material) is dropped.

    Parameters:
    text (str): Content of the .csv file.
    source (str): Column with the values to use: 'Step2', 'Step1' or 'Initial'. Missing values fall back to 'Initial'.

    Returns:
    tuple: (terms, params, missing), where terms is the list of model terms (e.g. ['Drude', 'Lorentz']), params the
           parameters in the order of model_param_names(terms), and missing the parameters not found in the file.
    """
    import io, json
    terms = None
    for line in text.splitlines():
        if not line.startswith('#'):
            break
        m = re.match(r"#\s*terms\s*=\s*(.+)$", line)
        if m:
            terms = list(json.loads(m.group(1)))
    df = pd.read_csv(io.StringIO(text), comment='#')
    if 'key' not in df or 'Initial' not in df:
        raise ValueError("Not a TDS fit-parameter file (missing 'key'/'Initial' columns).")
    keys = [str(k) for k in df['key']]
    if terms is None:       # Rebuild the terms from the parameter names
        terms = ([t for t in ('Drude', 'Drude-Smith') if f"{t}1_fp" in keys] +
                 ['Lorentz'] * len({k.split('_')[0] for k in keys if k.startswith('Lorentz')}))
    unknown = [t for t in terms if t not in MODEL_TERMS]
    if unknown:
        raise ValueError(f"Unknown model terms: {unknown}")
    terms = [t for t in terms if t != 'Amplitude']

    by_key = {str(r['key']): r for r in df.to_dict('records')}
    params, missing = [], []
    for name in model_param_names(terms):
        row = by_key.get(name)
        v = None
        if row is not None:
            v = row.get(source)
            if v is None or pd.isna(v):
                v = row.get('Initial')
        if v is None or pd.isna(v):
            missing.append(name)
            v = 1.0 if name == 'eps_inf' else 0.0
        params.append(float(v))
    return terms, np.array(params), missing
