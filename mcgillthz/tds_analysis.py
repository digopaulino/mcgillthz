
import numpy as np  # type: ignore
from scipy.optimize import curve_fit, minimize, OptimizeWarning # type: ignore
from scipy.interpolate import PchipInterpolator  # type: ignore

from .fft_utils import *
from .import_utils import *
from .misc import *


def get_T_tds(ref_td, ref_fft, samp_td, samp_fft, freqs_for_fit=[2, 4], min_freq=0, max_freq=np.inf):
    """
    Calculate the transmission function T(ω) from reference and sample time-domain and frequency-domain data. Requires same frequencies
    for both reference and sample data.

    Parameters:
    ref_td (ndarray): 2D array with time-domain data for the reference.
    ref_fft (ndarray): 2D array with frequency-domain data for the reference.
    samp_td (ndarray): 2D array with time-domain data for the sample.
    samp_fft (ndarray): 2D array with frequency-domain data for the sample.
    freqs_for_fit (list, optional): List containing the minimum and maximum frequencies for fitting. Defauls it [2,4]

    Returns:
    ndarray: Array containing frequency, transmission amplitude, phase, amplitude error, and phase error.
        If ref_fft does not contain the errors, the output also won't contain the errors.
    """
    freq = samp_fft[0]
    T_amp = samp_fft[1] / ref_fft[1]  # Amplitude transmission

    t0_ref, t0_samp = ref_td[0][np.argmax(ref_td[1])], samp_td[0][np.argmax(samp_td[1])]

    # # Calculate reduced unwrapped phase following Jepsen's method
    phi0_ref, phi0_samp = 2*np.pi*ref_fft[0]*t0_ref, 2*np.pi*samp_fft[0]*t0_samp
    dphi0_reduced = np.unwrap( np.angle(np.exp(1J*(samp_fft[2] - phi0_samp))) - np.angle(np.exp(1J*(ref_fft[2] - phi0_ref))  ) )   
    mask = (freq < freqs_for_fit[1]) & (freq > freqs_for_fit[0])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        pars, _ = curve_fit(lambda x, a, b: a * x + b, freq[mask], dphi0_reduced[mask])    # Fit phase to a linear function to remove offset
    phase0 = dphi0_reduced - 2 * np.pi * round(pars[1] / (2 * np.pi))
    # Add back the linear phases removed above: phi0_samp - phi0_ref = 2 pi f (t0_samp - t0_ref) already holds the whole
    # delay between the pulse peaks (adding 2 pi f (t0_samp - t0_ref) once more would count it twice)
    phase = phase0 - phi0_ref + phi0_samp
    


    if len(ref_fft) > 3:
        T_amp_err = T_amp * np.sqrt((samp_fft[3] / samp_fft[1])**2 + (ref_fft[3] / ref_fft[1])**2)
        phase_err = np.sqrt(samp_fft[4]**2 + ref_fft[4]**2)

        T = np.array([freq, T_amp, phase, T_amp_err, phase_err])
    else:
        T = np.array([freq, T_amp, phase])
    
    return T[:, (T[0]>min_freq) & (T[0]<max_freq)]


def get_R_tds(ref_td, ref_fft, samp_td, samp_fft, freqs_for_fit=[1, 1.7], min_freq=0, max_freq=np.inf, offset_sub=False):
    """
    Calculate the reflection function T(ω) from reference and sample time-domain and frequency-domain data. Requires same frequencies
    for both reference and sample data. The unwrapping procedure here is simpler than in transmission (as described in the Jepsen paper)

    Parameters:
    ref_td (ndarray): 2D array with time-domain data for the reference.
    ref_fft (ndarray): 2D array with frequency-domain data for the reference.
    samp_td (ndarray): 2D array with time-domain data for the sample.
    samp_fft (ndarray): 2D array with frequency-domain data for the sample.
    freqs_for_fit (list, optional): List containing the minimum and maximum frequencies for fitting. Resthralen band is good.

    Returns:
    ndarray: Array containing frequency, transmission amplitude, phase, amplitude error, and phase error.
        If ref_fft does not contain the errors, the output also won't contain the errors.
    """
    freq = samp_fft[0]
    R_amp = samp_fft[1] / ref_fft[1]  # Amplitude reflection

    raw_phase = np.unwrap(samp_fft[2] - ref_fft[2])

    mask = (freq < freqs_for_fit[1]) & (freq > freqs_for_fit[0])

    ## Perform an offset subtraction, so that the initial phase is 0
    _, b = np.polyfit(freq[mask], raw_phase[mask], 1)
    if offset_sub:
        R_phase = raw_phase - b
    else:
        # R_phase = raw_phase - np.pi * round(b/np.pi)  # Substract so that it is within the -pi, pi range
        R_phase = raw_phase

    if len(ref_fft) > 3:
        R_amp_err = R_amp * np.sqrt((samp_fft[3] / samp_fft[1])**2 + (ref_fft[3] / ref_fft[1])**2)
        R_phase_err = np.sqrt(samp_fft[4]**2 + ref_fft[4]**2)

        R = np.array([freq, R_amp, R_phase, R_amp_err, R_phase_err])
    else:
        R = np.array([freq, R_amp, R_phase])
    
    return R[:, (R[0]>min_freq) & (R[0]<max_freq)]



def sig_tinkham_dT(Tc, d, n, reflection=False):
    """
    Complex derivative d sigma / d T of the Tinkham conductivity with respect to the complex transmission T (or
    reflection R): -(1 + n) / (Z0 d T^2) in transmission, -2 (1 - n^2) / (Z0 d [(1 + n) + R (1 - n)]^2) in reflection.
    """
    if reflection:
        return -2 * (1 - n**2) / (Z0 * d * ((1 + n) + Tc * (1 - n))**2)
    return -(1 + n) / (Z0 * d * Tc**2)


def sig_tinkham_err(amp, phase, d, n, reflection, amp_err, phase_err):
    """
    Error of the Tinkham conductivity, by linear propagation of independent amplitude and phase errors.

    The conductivity is a complex (holomorphic) function of T = amp * exp(i phase) (or R), so its derivatives are
    d sigma / d amp = sigma'(T) exp(i phase) and d sigma / d phase = sigma'(T) i T, with
        transmission: sigma'(T) = -(1 + n) / (Z0 d T^2)
        reflection:   sigma'(R) = -2 (1 - n^2) / (Z0 d [(1 + n) + R (1 - n)]^2).
    Valid for a complex and frequency-dependent n.

    Parameters:
    amp, phase (ndarray): Transmission/reflection amplitude and phase.
    d (float): Thickness of the photoexcited layer.
    n (complex or ndarray): Refractive index of the substrate (unpumped material).
    reflection (bool): Reflection (True) or transmission (False) geometry.
    amp_err, phase_err (ndarray): Standard errors of the amplitude and phase.

    Returns:
    ndarray: err(Re sigma) + 1j * err(Im sigma).
    """
    Tc = amp * np.exp(1j * phase)
    dsig = sig_tinkham_dT(Tc, d, n, reflection)
    d_amp = dsig * np.exp(1j * phase)
    d_phase = dsig * 1j * Tc
    err_re = np.sqrt((np.real(d_amp) * amp_err)**2 + (np.real(d_phase) * phase_err)**2)
    err_im = np.sqrt((np.imag(d_amp) * amp_err)**2 + (np.imag(d_phase) * phase_err)**2)
    return err_re + 1j * err_im


def sig_tinkham(T, d, n, reflection=False, amp_err=None, phase_err=None):
    """
    Calculates the change in conductivity using Tinkham's formula for a given set of transmission/reflection amplitudes and phases.

    Parameters:
    T (ndarray): Array containing frequencies (1st column), transmission/reflection amplitude (2nd column) and phase (3rd column).

    d (float): Thickness of the sample.
    n (float or ndarray): Complex refractive index of the substrate.
    reflection (bool, optional): If true, assumes the experiment was performed in reflection geometry. If falses, assumes it's in transmission.

    amp_err, phase_err (ndarray, optional): Errors of the amplitude and phase. If given, the error of the conductivity
                                            is also returned (see sig_tinkham_err).

    Returns:
    sig (ndarray): Array containing the complex conductivity (and its error, if amp_err and phase_err are given).
    """

    amp = T[1]
    phase = T[2]

    if reflection:
        R = amp * np.exp(1j*phase)
        sig = (1 - n**2) * (1-R) / (Z0 * d * ( (1+R) + n*(1-R) ))       
    else:
        T = amp * np.exp(1j*phase)
        sig = (1 + n)/(Z0*d) * (1/T - 1)

    if (amp_err is not None) and (phase_err is not None):
        return sig, sig_tinkham_err(amp, phase, d, n, reflection, amp_err, phase_err)
    else:
        return sig



def error_function(n_til, freq, T_function, T_function_pars, exp_amp, exp_phase):
    """
    Compute the error between the experimental and theoretical transmission functions.

    Parameters:
    n_til (complex): Complex refractive index.
    freq (float): Frequency value.
    T_function (callable): Transmission function.
    T_function_pars (tuple): Parameters for the transmission function.
    exp_amp (float): Experimental amplitude.
    exp_phase (float): Experimental phase.

    Returns:
    float: Error value.
    """
    amp, phase = T_function(n_til, freq, *T_function_pars)

    chi1 = (np.log(amp) - np.log(exp_amp))**2
    chi2 = (phase - exp_phase)**2

    return chi1 + chi2

def minimize_err_at_freq_tds(n_til, freq, T_function, T_function_pars, exp_amp, exp_phase, method='L-BFGS-B'):
    """
    Minimize the error at a specific frequency to find the best-fit complex refractive index.

    Parameters:
    n_til (complex): Initial guess for the complex refractive index.
    freq (float): Frequency value.
    T_function (callable): Transmission function.
    T_function_pars (tuple): Parameters for the transmission function.
    exp_amp (float): Experimental amplitude.
    exp_phase (float): Experimental phase.
    method (str, optional): Optimization method. Options include L-BFGS-B, Powell or Nelder-Mead
                    See scipy.optimize.minimize function for explanation.

    Returns:
    OptimizeResult: Result of the optimization.
    """
    err_func_simp = lambda x: error_function(x[0] + 1j * x[1], freq, T_function, T_function_pars, exp_amp, exp_phase)

    result = minimize(err_func_simp, [np.real(n_til), np.imag(n_til)], method=method, bounds=((0, np.inf), (-np.inf, np.inf)))
    return result

def minimize_err_tds(freqs, T_function, T_function_pars, exp_freqs, exp_amp, exp_phase, start_from='simple', method='L-BFGS-B', n_til0=1, d=None):
    """
    Minimize the error over a range of frequencies to find the best-fit complex refractive index for each frequency.

    Parameters:
    freqs (ndarray): Frequency values to calculate the index, in THz.
    T_function (callable): Transmission function.
    T_function_pars (tuple): Parameters for the transmission function.
    exp_freqs (ndarray): Experimental frequency values.
    exp_amp (ndarray): Experimental amplitude values.
    exp_phase (ndarray): Experimental phase values.
    start_from (str, optional): 'low', 'high', 'simple'. Indicates the starting point for optimization. 'low' goes from low to high frequencies, 
        'high' goes from high to low frequencies, 'simple' considers the sample is transparent, with no substrate and no Fabry-Perot reflection.
    method (str, optional): Optimization method. Options include L-BFGS-B, Powell or Nelder-Mead. Default for TDS is 'L-BFGS-B'
                    See scipy.optimize.minimize function for explanation.
    n_til0 (complex, optional): Initial guess for the complex refractive index. Highly recommended when 'start_from' is 'low' or 'high'.
    d (float, optional): Thickness of the sample. Required for 'start_from == simple'.

    Returns:
    ndarray: Best-fit complex refractive indices for each frequency.
    """
    # Interpolating the experimental amplitude and phase to the given frequencies
    amp_interp = PchipInterpolator(exp_freqs, exp_amp)
    phase_interp = PchipInterpolator(exp_freqs, exp_phase)

    if (start_from == 'simple') or (start_from == 'Simple'):
        n_tils = np.zeros(len(freqs), dtype=complex)

        if d is None:
            print('Please insert an estimated thickness using the variable "d".')
            return n_tils

        for i in range(len(freqs)):       
            freq = freqs[i]
            amp = amp_interp(freq)
            phase = phase_interp(freq)
            n0 = n_thick_transp(freq, amp, phase, d, nsub=1)

            result = minimize_err_at_freq_tds(n0, freq, T_function, T_function_pars, amp, phase, method=method)
            n_tils[i] = result.x[0] + 1J * result.x[1]

        return n_tils


    else:
        if (start_from == 'low') or (start_from == 'Low'):
            func = np.min
        elif (start_from == 'high') or (start_from == 'High'):
            func = np.max
        else:
            print('Invalid "start_from". Starting from high frequencies instead.')
            func = np.max
        
        if n_til0 == 1:
            print('Using n = 1 as initial guess. If optimization fails, please insert an initial guess for variable "n_til0".')

        amp0 = exp_amp[np.argmin(np.abs(exp_freqs - func(freqs)))]
        phase0 = exp_phase[np.argmin(np.abs(exp_freqs - func(freqs)))]

        result = minimize_err_at_freq_tds(n_til0, func(freqs), T_function, T_function_pars, amp0, phase0, method=method)

        if not result.success:
            print('Optimization failed! Change initial guess.')
            return result
        else:
            n_tils = np.zeros(len(freqs), dtype=complex)
            
            for i in range(len(freqs)):       
                if (start_from == 'low') or (start_from == 'Low'):
                    j = i
                else:
                    j = len(freqs) - 1 - i
        
                freq = freqs[j]
                amp = amp_interp(freq)
                phase = phase_interp(freq)

                result = minimize_err_at_freq_tds(result.x[0] + 1J * result.x[1], freq, T_function, T_function_pars, amp, phase, method=method)
                n_tils[j] = result.x[0] + 1J * result.x[1]

            return n_tils

def get_total_err_tds(n_tils, freqs, T_function, T_function_pars, exp_freqs, exp_amps, exp_phases):
    """
    Calculate the total error for the fitted complex refractive indices over a range of frequencies.

    Parameters:
    n_tils (ndarray): Best-fit complex refractive indices.
    freqs (ndarray): Frequency values, in THz.
    T_function (callable): Transmission function.
    T_function_pars (tuple): Parameters for the transmission function.
    exp_freqs (ndarray): Experimental frequency values.
    exp_amps (ndarray): Experimental amplitude values.
    exp_phases (ndarray): Experimental phase values.

    Returns:
    float: Total error.
    """
    total_err = 0
    for i, f in enumerate(freqs):
        ind_of_freq = np.argmin(np.abs(exp_freqs - freqs[i]))
        amp = exp_amps[ind_of_freq]
        phase = exp_phases[ind_of_freq]

        total_err += error_function(n_tils[i], f, T_function, T_function_pars, amp, phase)
    
    return total_err

def get_R2(n_tils, freqs, T_function, T_function_pars, exp_freqs, exp_amps, exp_phases):
    """
    Calculate the R2 parameter for the fitted complex refractive indices over a range of frequencies.

    Parameters:
    n_tils (ndarray): Best-fit complex refractive indices.
    freqs (ndarray): Frequency values.
    T_function (callable): Transmission function.
    T_function_pars (tuple): Parameters for the transmission function.
    exp_freqs (ndarray): Experimental frequency values.
    exp_amps (ndarray): Experimental amplitude values.
    exp_phases (ndarray): Experimental phase values.

    Returns:
    float: Total error.
    """
    sum_sqr_res = 0
    sum_sqr = 0
    for i, f in enumerate(freqs):
        ind_of_freq = np.argmin(np.abs(exp_freqs - freqs[i]))
        amp = exp_amps[ind_of_freq]
        phase = exp_phases[ind_of_freq]

        sum_sqr_res += error_function(n_tils[i], f, T_function, T_function_pars, amp, phase)
        sum_sqr += (np.log(amp) - np.log(np.mean(exp_amps)))**2 + (phase - np.mean(exp_phases))**2
    
    R2 = 1 - sum_sqr_res/sum_sqr
    return R2



# =====================================================================================================================
# THz-TDS IN TRANSMISSION: TRANSFER FUNCTIONS AND THEIR INVERSION
# =====================================================================================================================
# Transfer functions of J. Neu and C. A. Schmuttenmaer, J. Appl. Phys. 124, 231101 (2018), Sec. VI, written in the
# conventions of this package: T = E_sample / E_reference = |T| exp(i phi) with phi growing with the delay of the sample,
# propagation P_j = exp(+i k0 d_j n_j) and n = n + ik with k > 0 for absorption (the paper uses exp(-i k0 d n)).
#
# Layers: 0 = incident medium (air), 1 = substrate (n1, d1), 2 = sample (n2, d2), 3 = exit medium (n3, air).
# The reference is the same system without the sample (the substrate alone, or air when there is no substrate), so the
# sample replaces a layer d2 of the exit medium. General form (Eq. 23):
#     T = t12 t23 P2 FP012 FP123 / (t13 P3 FP013),      P3 = exp(i k0 d2 n3),
# with the Fresnel coefficients t_jk = 2 n_j / (n_j + n_k), r_jk = (n_j - n_k) / (n_j + n_k) (Eq. 18) and the
# Fabry-Perot factor of layer k between j and l, for M internal round trips (Eq. 20):
#     FP_jkl = sum_{m=0}^{M} (r_kl r_kj P_k^2)^m       (M = inf: 1 / (1 - r_kl r_kj P_k^2), Eq. 27).
# Special cases: thick substrate (no substrate echoes, FP012 = FP013 = 1, Eq. 24), thick sample (FP123 = 1, Eq. 25; a
# free-standing slab when n1 = n3 = 1, Eq. 26), thin sample (all echoes, Eq. 28). Separately: the thin conducting film
# (Tinkham, Eq. 30, sig_tinkham) and the thick, weakly absorbing slab with real Fresnel coefficients (Eqs. 32-33).

T_MODELS = {
    'thick_analytic': "Thick sample, weak absorption (analytic, Eqs. 32–33)",
    'thick': "Thick sample, no echoes (Eqs. 25–26)",
    'echoes': "Sample with M internal echoes (Eqs. 20, 24)",
    'thin': "Thin sample, all echoes (Eqs. 27–28)",
    'general': "Sample on a substrate with echoes in both layers (general form, Eqs. 17–23)",
    'tinkham': "Thin conducting film: Tinkham (Eq. 30)",
}


def k0_of(freq):
    """Vacuum wave number (1/m) at the frequency freq (THz)."""
    return 2 * np.pi * np.asarray(freq, float) * 1e12 / c


def t_jk(nj, nk):
    """Fresnel transmission coefficient from medium j to medium k (normal incidence)."""
    return 2 * nj / (nj + nk)


def r_jk(nj, nk):
    """Fresnel reflection coefficient at the interface from medium j to medium k (normal incidence)."""
    return (nj - nk) / (nj + nk)


def fabry_perot(nj, nk, nl, k0, dk, M):
    """Fabry-Perot factor of layer k (index nk, thickness dk) between media j and l, for M internal round trips
    (Eq. 20; M = np.inf or None: all of them, Eq. 27). M = 0 gives 1."""
    if M is not None and np.isfinite(M) and int(M) == 0:
        return np.ones(np.broadcast(np.asarray(nk), np.asarray(k0)).shape, complex)
    x = r_jk(nk, nl) * r_jk(nk, nj) * np.exp(2j * k0 * dk * nk)
    if M is None or not np.isfinite(M):
        return 1 / (1 - x)
    return np.sum([x**m for m in range(int(M) + 1)], axis=0)


def log_T_layers(n2, freq, d2, n1=1.0, d1=0.0, n3=1.0, M1=0, M2=0):
    """
    Natural log of the general transfer function (Eq. 23), ln T = ln|T| + i phi, with the bulk phase k0 d2 Re(n2 - n3)
    added analytically, so that phi is continuous (no 2 pi wrapping) and can be compared with a measured, unwrapped phase.

    Parameters:
    n2 (complex or ndarray): Refractive index of the sample (n + ik).
    freq (float or ndarray): Frequency (THz).
    d2 (float): Thickness of the sample (m).
    n1 (complex): Refractive index of the substrate on the incident side (1: free-standing sample).
    d1 (float): Thickness of the substrate (m), only used for the substrate echoes (M1 > 0).
    n3 (complex): Refractive index of the exit medium (1: air).
    M1, M2 (int or np.inf): Number of internal round trips (echoes) in the substrate and in the sample within the time
                            window (0: thick layer, echoes cut by the window; np.inf: all of them, thin layer).

    Returns:
    complex ndarray: ln T.
    """
    k0 = k0_of(freq)
    n2 = np.asarray(n2, complex)
    rest = t_jk(n1, n2) * t_jk(n2, n3) / t_jk(n1, n3) * fabry_perot(n1, n2, n3, k0, d2, M2)
    if M1:
        rest = rest * fabry_perot(1.0, n1, n2, k0, d1, M1) / fabry_perot(1.0, n1, n3, k0, d1, M1)
    return np.log(rest) + 1j * k0 * d2 * (n2 - n3)


def T_layers(n2, freq, d2, n1=1.0, d1=0.0, n3=1.0, M1=0, M2=0):
    """Complex transfer function of Eq. 23 (see log_T_layers)."""
    return np.exp(log_T_layers(n2, freq, d2, n1, d1, n3, M1, M2))


def n_thick_analytic(freq, amp, phase, d, n1=1.0, n3=1.0):
    """
    Thick, weakly absorbing sample (Eqs. 32-33): the Fresnel coefficients are taken as real, so the phase gives the real
    part directly and the amplitude the imaginary part:
        n = n3 + phi / (k0 d),     k = -ln(|T| / |t12 t23 / t13|) / (k0 d),
    with the Fresnel coefficients evaluated at the real n (n1: substrate or incident medium, n3: exit medium).
    """
    k0 = k0_of(freq)
    n_re = np.real(n3) + phase / (k0 * d)
    tt = np.abs(t_jk(n1, n_re) * t_jk(n_re, n3) / t_jk(n1, n3))
    kap = -np.log(amp / tt) / (k0 * d)
    return n_re + 1j * kap


def invert_T_layers(freq, amp, phase, d2, n1=1.0, d1=0.0, n3=1.0, M1=0, M2=0, n_start=None, max_iter=60, tol=1e-10):
    """
    Numerical inversion of the general transfer function (Eq. 23) at each frequency: solves ln T_model(n2) = ln|T| + i phi
    for the complex n2 by a damped complex Newton iteration (ln T_model is holomorphic in n2), started from the analytic
    thick-sample estimate (or n_start).

    Returns:
    n2 (complex ndarray), and the residual |ln T_model - ln T_meas| at each frequency (small where it converged).
    """
    freq, amp, phase = (np.atleast_1d(np.asarray(v, float)) for v in (freq, amp, phase))
    target = np.log(amp) + 1j * phase
    n = n_thick_analytic(freq, amp, phase, d2, n1, n3) if n_start is None else np.array(n_start, complex) * np.ones(len(freq))
    n = np.where(np.isfinite(n), n, np.real(n3) + 0.5 + 0j)
    n = np.where(np.real(n) > 0.05, n, 0.05 + 1j * np.imag(n))
    F = lambda nn: log_T_layers(nn, freq, d2, n1, d1, n3, M1, M2) - target
    h = 1e-7
    res = F(n)
    for _ in range(max_iter):
        dF = (F(n + h) - res) / h
        step = res / dF
        step = np.where(np.isfinite(step), step, 0)
        big = np.abs(step) > 0.5                      # damping: at most 0.5 per iteration
        with np.errstate(divide='ignore', invalid='ignore'):
            step = np.where(big, 0.5 * step / np.abs(step), step)
        n_new = n - step
        n_new = np.where(np.real(n_new) > 0.01, n_new, 0.01 + 1j * np.imag(n_new))
        res_new = F(n_new)
        better = (np.abs(res_new) <= np.abs(res)) | ~np.isfinite(res)
        n = np.where(better, n_new, n - 0.5 * step)    # backtrack where the residual grew
        res = np.where(better, res_new, F(n))
        if np.all(np.abs(res[np.isfinite(res)]) < tol):
            break
    return n, np.abs(res)


def invert_transmission(model, freq, amp, phase, d2, n1=1.0, d1=0.0, n3=1.0, M1=0, M2=0, eps_inf_film=1.0):
    """
    Complex refractive index of the sample from the measured transmission, for one of the models of T_MODELS.

    Parameters:
    model (str): Key of T_MODELS.
    freq, amp, phase (ndarray): Frequency (THz), |T| and the unwrapped phase of T.
    d2 (float): Sample (or film) thickness (m).
    n1, d1, n3, M1, M2: As in log_T_layers ('echoes' uses M2, 'general' uses M1 and M2).
    eps_inf_film (float): For 'tinkham': background permittivity of the film, used to give n from the conductivity.

    Returns:
    dict: 'n' (complex ndarray), 'resid' (residual of the inversion, zero for the analytic models), and for 'tinkham'
          also 'sig' (S/m) and 'sig_sheet' (S).
    """
    freq, amp, phase = (np.asarray(v, float) for v in (freq, amp, phase))
    if model == 'thick_analytic':
        return {'n': n_thick_analytic(freq, amp, phase, d2, n1, n3), 'resid': np.zeros(len(freq))}
    if model == 'tinkham':
        sig = sig_tinkham(np.array([freq, amp, phase]), d2, n1)
        return {'n': n_from_sig(sig, freq, eps_inf=eps_inf_film), 'sig': sig, 'sig_sheet': sig * d2,
                'resid': np.zeros(len(freq))}
    M1u, M2u = model_echoes(model, M1, M2)
    n, resid = invert_T_layers(freq, amp, phase, d2, n1, d1, n3, M1u, M2u)
    return {'n': n, 'resid': resid}


def model_echoes(model, M1=0, M2=0):
    """Numbers of substrate and sample round trips (M1, M2) used by each numerical model of T_MODELS."""
    return {'thick': (0, 0), 'echoes': (0, M2), 'thin': (0, np.inf), 'general': (M1, M2)}[model]


def log_T_model(model, n2, freq, d2, n1=1.0, d1=0.0, n3=1.0, M1=0, M2=0, eps_inf_film=1.0):
    """
    ln T predicted by one of the models of T_MODELS for the sample index n2 (the forward model that invert_transmission
    inverts), with a continuous phase. For 'thick_analytic' the Fresnel coefficients are evaluated at Re(n2); for 'tinkham'
    the film conductivity is sigma = -i eps0 w (n2^2 - eps_inf_film) and T = (1 + n1) / (1 + n1 + Z0 sigma d2).
    """
    k0 = k0_of(freq)
    n2 = np.asarray(n2, complex)
    if model == 'thick_analytic':
        n_re = np.real(n2)
        tt = np.abs(t_jk(n1, n_re) * t_jk(n_re, n3) / t_jk(n1, n3))
        return np.log(tt) - k0 * d2 * np.imag(n2) + 1j * k0 * d2 * (n_re - np.real(n3))
    if model == 'tinkham':
        sig = sig_from_eps(n2**2, freq, eps_inf=eps_inf_film)
        return np.log((1 + n1) / (1 + n1 + Z0 * sig * d2))
    M1u, M2u = model_echoes(model, M1, M2)
    return log_T_layers(n2, freq, d2, n1, d1, n3, M1u, M2u)


def invert_transmission_with_errors(model, freq, amp, phase, d2, amp_err=None, phase_err=None, rel_h=1e-5, **kw):
    """
    invert_transmission, plus the derivatives of n with respect to |T| and to the phase (by inverting slightly perturbed
    data), 'dn_damp' and 'dn_dphase', and, if amp_err and phase_err are given, the error 'n_err' = err(n) + i err(k)
    from independent amplitude and phase errors.
    """
    out = invert_transmission(model, freq, amp, phase, d2, **kw)
    hA = rel_h * np.maximum(np.abs(amp), 1e-12)
    hP = rel_h
    nA = invert_transmission(model, freq, amp + hA, phase, d2, **kw)['n']
    nP = invert_transmission(model, freq, amp, phase + hP, d2, **kw)['n']
    out['dn_damp'], out['dn_dphase'] = (nA - out['n']) / hA, (nP - out['n']) / hP
    if amp_err is not None and phase_err is not None:
        dA, dP = out['dn_damp'], out['dn_dphase']
        out['n_err'] = (np.sqrt((dA.real * amp_err)**2 + (dP.real * phase_err)**2) +
                        1j * np.sqrt((dA.imag * amp_err)**2 + (dP.imag * phase_err)**2))
    return out


# =====================================================================================================================
# THz-TDS IN REFLECTION: REFERENCES, KRAMERS-KRONIG PHASE CORRECTION AND MODEL FITTING
# =====================================================================================================================
# Conventions (same as the rest of the package): the FFT phase is phi = -angle(rfft), and complex response functions
# are amp * exp(1j * phase). With this convention a delay dt of the sample adds +2*pi*f*dt to the phase, refractive
# indices are n + ik with k > 0 for absorption, and eps = eps_inf + 1j*sig/(eps0*w).
#
# R_meas = E_sample / E_reference. The reference has Fresnel coefficient r_ref (r = -1 for an ideal metal mirror), so
# the sample Fresnel coefficient is r_samp = R_meas * r_ref. The functions below use
#     R = -r_samp = R_meas * (-r_ref),
# the reflection coefficient relative to an ideal metal mirror. R is ~ +1 at low frequency for metals and ~ (n-1)/(n+1)
# for dielectrics, so its phase goes to zero at zero frequency, as needed by the Kramers-Kronig relations.

from scipy.optimize import least_squares, minimize_scalar     # type: ignore
from scipy.fft import rfft, irfft, rfftfreq                    # type: ignore

try:
    _trapz = np.trapezoid
except AttributeError:      # numpy < 2
    _trapz = np.trapz


def fresnel_r(n, theta=0.0, pol='s'):
    """
    Fresnel reflection coefficient from vacuum into a medium of complex index n.

    Parameters:
    n (complex or ndarray): Complex refractive index (n + ik).
    theta (float): Angle of incidence, in degrees.
    pol (str): 's' or 'p'. Sign convention such that both reduce to (1 - n)/(1 + n) at normal incidence
               (an ideal metal mirror gives r = -1 for both polarizations).

    Returns:
    complex or ndarray: Reflection coefficient.
    """
    th = np.deg2rad(theta)
    n = np.asarray(n, dtype=complex)
    cos_t, sin_t = np.cos(th), np.sin(th)
    u = np.sqrt(n**2 - sin_t**2)
    u = np.where(np.real(u) < 0, -u, u)
    if pol == 'p':
        return (u - n**2 * cos_t) / (u + n**2 * cos_t)
    return (cos_t - u) / (cos_t + u)


def n_from_fresnel_r(r, theta=0.0, pol='s'):
    """
    Inverts fresnel_r(): complex refractive index from the Fresnel reflection coefficient of a semi-infinite medium.

    Parameters:
    r (complex or ndarray): Reflection coefficient (same convention as fresnel_r).
    theta (float): Angle of incidence, in degrees.
    pol (str): 's' or 'p'.

    Returns:
    complex or ndarray: Complex refractive index, with the branch Re(n) > 0.
    """
    th = np.deg2rad(theta)
    r = np.asarray(r, dtype=complex)
    a = (1 - r) / (1 + r)
    cos2, sin2 = np.cos(th)**2, np.sin(th)**2
    if pol == 'p' and theta != 0:
        # (1 - r)/(1 + r) = n^2 cos(t) / sqrt(n^2 - sin^2) = b -> cos^2 x^2 - b^2 x + b^2 sin^2 = 0, x = n^2.
        # Both roots can reproduce r (known p-polarization ambiguity): the one that does, closest to the
        # normal-incidence solution, is kept.
        b = a
        disc = np.sqrt(b**4 - 4 * b**2 * sin2 * cos2)
        roots = [np.sqrt((b**2 + s * disc) / (2 * cos2)) for s in (1, -1)]
        roots = [np.where(np.real(n) < 0, -n, n) for n in roots]
        errs = [np.abs(fresnel_r(n, theta, 'p') - r) for n in roots]
        tol = 1e-6 * (1 + np.abs(r))
        both = (errs[0] < tol) & (errs[1] < tol)
        first = np.where(both, np.abs(roots[0]) >= np.abs(roots[1]), errs[0] <= errs[1])
        return np.where(first, roots[0], roots[1])
    n = np.sqrt(sin2 + cos2 * a**2)
    return np.where(np.real(n) < 0, -n, n)


def reference_factor(freq, n_ref=None, theta=0.0, pol='s'):
    """
    Factor -r_ref(f) that converts the measured ratio R_meas = E_sample/E_reference into the reflection coefficient
    relative to an ideal metal mirror, R = R_meas * (-r_ref).

    Parameters:
    freq (ndarray): Frequencies (THz).
    n_ref (None, complex, ndarray or callable): Complex index of the reference. None for an ideal metal mirror (r = -1).
                                              A callable is evaluated as n_ref(freq).
    theta (float): Angle of incidence, in degrees.
    pol (str): 's' or 'p'.

    Returns:
    ndarray: Complex factor -r_ref on the frequency axis.
    """
    freq = np.asarray(freq, dtype=float)
    if n_ref is None:
        return np.ones(len(freq), dtype=complex)
    n = n_ref(freq) if callable(n_ref) else np.broadcast_to(np.asarray(n_ref, dtype=complex), freq.shape)
    return -fresnel_r(n, theta, pol)


def n_from_R(R, theta=0.0, pol='s'):
    """Complex refractive index from the reflection coefficient relative to an ideal mirror, R = -r_samp."""
    return n_from_fresnel_r(-np.asarray(R, dtype=complex), theta, pol)


def R_from_n(n, theta=0.0, pol='s'):
    """Reflection coefficient relative to an ideal mirror, R = -r_samp, of a semi-infinite medium with index n."""
    return -fresnel_r(n, theta, pol)


def remove_2pi_offset(freq, phase, fmin, fmax):
    """
    Removes the 2*pi multiple of the phase, found from a linear fit in [fmin, fmax] extrapolated to zero frequency.

    Returns:
    tuple: (corrected phase, number of 2*pi removed, intercept of the fit before correction)
    """
    mask = (freq >= fmin) & (freq <= fmax)
    if np.sum(mask) < 2:
        return phase, 0, np.nan
    _, b = np.polyfit(freq[mask], phase[mask], 1)
    m = int(np.round(b / (2 * np.pi)))
    return phase - 2 * np.pi * m, m, b


def _pv_integral(grid, h_grid, w_eval, dh_eval=None, h_eval=None):
    """
    Principal value P int_0^E h(W) / (W^2 - w^2) dW on a uniform grid [0, E], for each w in w_eval (0 < w).
    The singularity is subtracted analytically:
        P int = int [h(W) - h(w)] / (W^2 - w^2) dW + h(w) * ln|(E - w)/(E + w)| / (2w)
    """
    E = grid[-1]
    w = np.asarray(w_eval, dtype=float)[:, None]
    hw = (np.interp(w_eval, grid, h_grid) if h_eval is None else np.asarray(h_eval))[:, None]
    if dh_eval is None:
        dh_eval = np.interp(w_eval, grid, np.gradient(h_grid, grid))
    W = grid[None, :]
    den = W**2 - w**2
    close = np.abs(W - w) < 1e-9 * max(E, 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        integrand = np.where(close, (np.asarray(dh_eval)[:, None] / (2 * w)) * np.ones_like(den), (h_grid[None, :] - hw) / den)
    regular = _trapz(integrand, grid, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        singular = hw[:, 0] * np.log(np.abs((E - w[:, 0]) / (E + w[:, 0]))) / (2 * w[:, 0])
    return regular + singular


def _kk_grid(f_end, n_grid=4000):
    return np.linspace(0, f_end, n_grid + 1)


def extend_phase_kk(freq, phase, f_low, f_end, n_grid=4000):
    """
    Phase on a uniform grid [0, f_end] for the Kramers-Kronig integrals: measured phase (PCHIP interpolation) between
    f_low and f_end, and a straight line to zero phase at zero frequency below f_low (the phase is odd in frequency).

    Returns:
    tuple: (grid, phase on grid)
    """
    grid = _kk_grid(f_end, n_grid)
    m = (freq >= f_low) & (freq <= f_end)
    interp = PchipInterpolator(freq[m], phase[m], extrapolate=True)
    ph0 = float(interp(f_low))
    ph = np.where(grid < f_low, ph0 * grid / f_low, interp(np.clip(grid, f_low, f_end)))
    return grid, ph


def extend_lnr_kk(freq, amp, f_low, f_end, low='constant', n_grid=4000, n_avg_end=10):
    """
    ln|R| on a uniform grid [0, f_end] for the direct Kramers-Kronig relation. Below f_low the amplitude is held
    constant ('constant') or follows the Hagen-Rubens law 1 - |R|^2 ~ sqrt(f) ('hagen-rubens', metals).
    Also returns ln|R(f_end)|, averaged over the last n_avg_end points, used for the constant extrapolation above f_end.

    Returns:
    tuple: (grid, ln|R| on grid, ln|R(f_end)|)
    """
    grid = _kk_grid(f_end, n_grid)
    m = (freq >= f_low) & (freq <= f_end)
    lnr = np.log(amp[m])
    interp = PchipInterpolator(freq[m], lnr, extrapolate=True)
    out = interp(np.clip(grid, f_low, f_end))
    low_mask = grid < f_low
    if low == 'hagen-rubens':
        R2_low = np.exp(2 * interp(f_low))
        A = (1 - R2_low) / np.sqrt(f_low)
        out[low_mask] = 0.5 * np.log(np.clip(1 - A * np.sqrt(grid[low_mask]), 1e-12, None))
    ln_end = float(np.mean(lnr[-n_avg_end:]))
    return grid, out, ln_end


def kk_lnr_from_phase(freq, phase, f_eval, f_low, f_end, f_ref, n_grid=4000):
    """
    Inverse (subtractive) Kramers-Kronig relation, truncated at f_end (Jatkar et al., arXiv:2412.18662, 2412.21073):
        ln|R(f)| - ln|R(f')| = (2/pi) P int_0^f_end W phi(W) [1/(W^2 - f^2) - 1/(W^2 - f'^2)] dW

    Parameters:
    freq, phase (ndarray): Measured frequency axis (THz) and phase (rad) of R.
    f_eval (ndarray): Frequencies where ln|R| is calculated (0 < f < f_end).
    f_low (float): Below this frequency the phase is extrapolated linearly to zero.
    f_end (float): Upper limit of the integral.
    f_ref (float): Reference frequency f'.

    Returns:
    ndarray: ln|R(f)| - ln|R(f')| at f_eval.
    """
    grid, ph = extend_phase_kk(freq, phase, f_low, f_end, n_grid)
    h = grid * ph
    I = _pv_integral(grid, h, np.asarray(f_eval, dtype=float))
    I_ref = _pv_integral(grid, h, np.array([float(f_ref)]))[0]
    return 2 / np.pi * (I - I_ref)


def kk_phase_from_amp(freq, amp, f_eval, f_low, f_end, low='constant', n_grid=4000, phi0=0.0):
    """
    Direct Kramers-Kronig relation (phase from amplitude), with |R| held constant above f_end:
        phi(f) = phi0 - (2f/pi) P int_0^f_end ln|R(W)| / (W^2 - f^2) dW - (1/pi) ln|R(f_end)| ln|(f_end + f)/(f_end - f)|
    The sign corresponds to the package convention R = |R| exp(+i phi). Reported to be sensitive to the truncation, so
    it is used here as a diagnostic.

    Returns:
    ndarray: Phase (rad) at f_eval.
    """
    f_eval = np.asarray(f_eval, dtype=float)
    grid, lnr, ln_end = extend_lnr_kk(freq, amp, f_low, f_end, low=low, n_grid=n_grid)
    I = _pv_integral(grid, lnr, f_eval)
    with np.errstate(divide='ignore', invalid='ignore'):
        tail = ln_end * np.log(np.abs((f_end + f_eval) / (f_end - f_eval)))
    return phi0 - 2 * f_eval / np.pi * I - tail / np.pi


def kk_delta_m(freq, amp, phase, f_eval, f_low, f_end, n_grid=4000):
    """
    Delta_m(f) = (2/pi) P int_0^f_end W phi_m(W)/(W^2 - f^2) dW - ln|R_m(f)|  (Jatkar et al., Eq. 7 of 2412.21073).
    For a measured phase phi_m = phi_i + 2 pi f dt (sample delayed by dt with respect to the reference):
        Delta_m(f) ~ 2 f dt ln|(f_end - f)/(f_end + f)| + C       (f in THz, dt in ps)

    Returns:
    ndarray: Delta_m at f_eval.
    """
    f_eval = np.asarray(f_eval, dtype=float)
    grid, ph = extend_phase_kk(freq, phase, f_low, f_end, n_grid)
    I = _pv_integral(grid, grid * ph, f_eval)
    return 2 / np.pi * I - np.log(np.interp(f_eval, freq, amp))


def _shift_basis(f, f_end):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 2 * f * np.log(np.abs((f_end - f) / (f_end + f)))


def kk_fit_time_shift(freq, amp, phase, f_low, f_end, fit_fmin, fit_fmax, amp_err=None, n_grid=4000):
    """
    Analytical Kramers-Kronig phase correction (Jatkar et al., arXiv:2412.21073): fits
        Delta_m(f) = 2 f dt ln|(f_end - f)/(f_end + f)| + C
    to find the time shift dt between sample and reference (e.g. from a sample misplacement l = c dt / (2 cos(theta))).
    The intrinsic phase is phi_i = phi_m - 2 pi f dt.

    Parameters:
    freq, amp, phase (ndarray): Measured R (relative to an ideal mirror): frequency (THz), amplitude, phase (rad).
    f_low (float): Lowest frequency with good data. Below it the phase is extrapolated linearly to zero.
    f_end (float): Upper limit of the KK integral.
    fit_fmin, fit_fmax (float): Frequency range of the fit (must lie inside (f_low, f_end)).
    amp_err (ndarray, optional): Amplitude error, used to weight the fit (error of ln|R| = amp_err/amp).

    Returns:
    dict: 'dt' (ps), 'dt_err', 'C', 'C_err', 'f', 'delta_m', 'delta_fit', 'r2'.
    """
    m = (freq >= max(fit_fmin, f_low)) & (freq <= min(fit_fmax, f_end)) & (freq > 0) & (freq < f_end)
    f = freq[m]
    if len(f) < 3:
        raise ValueError("The KK fit range contains fewer than 3 frequency points.")
    dm = kk_delta_m(freq, amp, phase, f, f_low, f_end, n_grid)
    X = np.column_stack([_shift_basis(f, f_end), np.ones(len(f))])
    w = np.ones(len(f))
    if amp_err is not None and np.all(np.asarray(amp_err)[m] > 0):
        w = 1 / (np.asarray(amp_err)[m] / amp[m])
        w = w / np.mean(w)
    coef, *_ = np.linalg.lstsq(X * w[:, None], dm * w, rcond=None)
    fit = X @ coef
    resid = dm - fit
    dof = max(len(f) - 2, 1)
    s2 = np.sum((resid * w)**2) / dof
    cov = s2 * np.linalg.pinv((X * w[:, None]).T @ (X * w[:, None]))
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    ss_tot = np.sum((dm - dm.mean())**2)
    return {'dt': float(coef[0]), 'dt_err': float(err[0]), 'C': float(coef[1]), 'C_err': float(err[1]),
            'f': f, 'delta_m': dm, 'delta_fit': fit, 'r2': float(1 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else np.nan}


def kk_scan_time_shift(freq, amp, phase, f_low, f_end, f_ref, dts, mis_fmin=None, mis_fmax=None, n_grid=4000, n_line=4):
    """
    Kramers-Kronig phase correction by minimization (Jatkar et al., arXiv:2412.18662, simulated misplacement): for each
    trial shift dt, the phase phi_m - 2 pi f dt is used in the inverse KK relation to calculate |R_calc|, and the mismatch
    int ||R_calc| - |R_m|| df is evaluated. The minimum is refined by crossing straight lines fitted on both sides.

    Parameters:
    freq, amp, phase (ndarray): Measured R (relative to an ideal mirror).
    f_low, f_end, f_ref (float): As in kk_lnr_from_phase.
    dts (ndarray): Trial time shifts (ps).
    mis_fmin, mis_fmax (float, optional): Frequency range of the mismatch integral (default f_low to f_end).
    n_line (int): Number of points on each side of the minimum used for the line fits.

    Returns:
    dict: 'dts', 'mismatch', 'dt' (refined), 'dt_grid' (grid minimum), 'f', 'amp_calc' (at the refined dt), 'lines'.
    """
    dts = np.asarray(dts, dtype=float)
    lo = f_low if mis_fmin is None else max(mis_fmin, f_low)
    hi = f_end if mis_fmax is None else min(mis_fmax, f_end)
    m = (freq >= lo) & (freq <= hi) & (freq < f_end) & (freq > 0)
    f = freq[m]
    if len(f) < 3:
        raise ValueError("The mismatch range contains fewer than 3 frequency points.")
    # The inverse KK relation is linear in the phase: ln|R_calc| = ln|R(f')| + K[phi_m] - dt * K[2 pi f]
    lnr_ref = float(np.log(np.interp(f_ref, freq, amp)))
    K_phi = kk_lnr_from_phase(freq, phase, f, f_low, f_end, f_ref, n_grid)
    K_lin = kk_lnr_from_phase(freq, 2 * np.pi * freq, f, f_low, f_end, f_ref, n_grid)
    amp_m = amp[m]
    mism = np.array([_trapz(np.abs(np.exp(lnr_ref + K_phi - d * K_lin) - amp_m), f) for d in dts])
    i0 = int(np.argmin(mism))
    dt_best, lines = dts[i0], None
    left, right = np.arange(max(0, i0 - n_line), i0 + 1), np.arange(i0, min(len(dts), i0 + n_line + 1))
    if len(left) >= 2 and len(right) >= 2:
        a1, b1 = np.polyfit(dts[left], mism[left], 1)
        a2, b2 = np.polyfit(dts[right], mism[right], 1)
        if a1 < 0 < a2 and a1 != a2:
            x = (b2 - b1) / (a1 - a2)
            if dts[left[0]] <= x <= dts[right[-1]]:
                dt_best = float(x)
                lines = (a1, b1, a2, b2)
    amp_calc = np.exp(lnr_ref + K_phi - dt_best * K_lin)
    return {'dts': dts, 'mismatch': mism, 'dt': float(dt_best), 'dt_grid': float(dts[i0]), 'f': f, 'amp_calc': amp_calc,
            'lines': lines}


# ---------------------------------------------------------------------------------------------------------------------
# Dielectric function models (frequencies in THz: f_p = w_p/2pi, gamma = 1/(2 pi tau), f_0 = w_0/2pi)
#   Drude:        eps = - f_p^2 / (f^2 + i f gamma)
#   Drude-Smith:  eps = - f_p^2 / (f^2 + i f gamma) * (1 + c gamma / (gamma - i f))   [sigma ~ (1 + c/(1 - i w tau))]
#   Lorentz:      eps =   f_p^2 / (f_0^2 - f^2 - i f gamma)
#   Amplitude:    not a dielectric term: constant factor A multiplying the model reflection (R_fit = A * R_model), which
#                 absorbs an amplitude mismatch between the sample and reference measurements.
# ---------------------------------------------------------------------------------------------------------------------
MODEL_TERMS = {
    'Drude': ['fp', 'gamma'],
    'Drude-Smith': ['fp', 'gamma', 'c'],
    'Lorentz': ['f0', 'fp', 'gamma'],
    'Amplitude': ['A'],
}


def model_param_names(terms):
    """
    Names of the parameters of a dielectric model.

    Parameters:
    terms (list of str): Model terms, e.g. ['Amplitude', 'Drude', 'Lorentz', 'Lorentz'].

    Returns:
    list of str: ['eps_inf', 'A', 'Drude1_fp', 'Drude1_gamma', 'Lorentz1_f0', ...].
    """
    names, counts = ['eps_inf'], {}
    for t in terms:
        if t == 'Amplitude':
            names.append('A')
            continue
        counts[t] = counts.get(t, 0) + 1
        names += [f"{t}{counts[t]}_{p}" for p in MODEL_TERMS[t]]
    return names


def eps_model(freq, terms, params):
    """
    Dielectric function of a sum of Drude, Drude-Smith and Lorentz terms.

    Parameters:
    freq (ndarray): Frequencies (THz).
    terms (list of str): Model terms (see MODEL_TERMS).
    params (array-like): Parameters in the order of model_param_names(terms).

    Returns:
    ndarray: Complex dielectric function.
    """
    f = np.asarray(freq, dtype=float)
    p = list(params)
    eps = np.full(len(f), p[0], dtype=complex)
    i = 1
    with np.errstate(divide='ignore', invalid='ignore'):
        for t in terms:
            if t == 'Drude':
                fp, g = p[i:i + 2]
                eps += -fp**2 / (f**2 + 1j * f * g)
            elif t == 'Drude-Smith':
                fp, g, cc = p[i:i + 3]
                eps += -fp**2 / (f**2 + 1j * f * g) * (1 + cc * g / (g - 1j * f))
            elif t == 'Lorentz':
                f0, fp, g = p[i:i + 3]
                eps += fp**2 / (f0**2 - f**2 - 1j * f * g)
            i += len(MODEL_TERMS[t])
    return eps


def amp_factor(terms, params):
    """Amplitude correction factor A of the model (1 if the model has no 'Amplitude' term)."""
    i = 1
    for t in terms:
        if t == 'Amplitude':
            return float(params[i])
        i += len(MODEL_TERMS[t])
    return 1.0


def R_model(freq, terms, params, theta=0.0, pol='s', include_A=True):
    """
    Reflection coefficient relative to an ideal mirror (R = -r_samp) of a semi-infinite medium described by eps_model.
    With an 'Amplitude' term and include_A=True, the result is multiplied by A (as compared with the measured R).
    """
    R = R_from_n(n_from_eps(eps_model(freq, terms, params)), theta, pol)
    return R * amp_factor(terms, params) if include_A else R


def _run_least_squares(resid, p0, lb, ub, fixed):
    """least_squares on the free parameters only. Returns (full parameter vector, errors (nan for fixed), result)."""
    p0, lb, ub = (np.asarray(v, dtype=float) for v in (p0, lb, ub))
    fixed = np.asarray(fixed, dtype=bool)
    free = ~fixed
    if not np.any(free):
        raise ValueError("All parameters are fixed.")

    def full(x):
        p = p0.copy()
        p[free] = x
        return p

    x0 = np.clip(p0[free], lb[free], ub[free])
    eps = 1e-12 * np.maximum(np.abs(x0), 1)
    x0 = np.where(x0 <= lb[free], lb[free] + eps, np.where(x0 >= ub[free], ub[free] - eps, x0))
    res = least_squares(lambda x: resid(full(x)), x0, bounds=(lb[free], ub[free]), x_scale='jac', max_nfev=20000)
    p = full(res.x)
    err = np.full(len(p), np.nan)
    try:
        J = res.jac
        dof = max(len(res.fun) - np.sum(free), 1)
        cov = np.linalg.pinv(J.T @ J) * (2 * res.cost / dof)
        err[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        pass
    return p, err, res


def fit_reflection_amplitude(freq, amp, terms, p0, lb, ub, fixed, theta=0.0, pol='s', amp_err=None):
    """
    Fits |R_model| to the measured reflection amplitude (relative to an ideal mirror). Insensitive to the phase, so it can
    be done before the phase is corrected.

    Parameters:
    freq, amp (ndarray): Frequencies (THz) and measured |R| in the fit range.
    terms (list of str): Model terms (see eps_model).
    p0, lb, ub (array-like): Initial values and bounds, in the order of model_param_names(terms).
    fixed (array-like of bool): Parameters kept at their initial value.
    theta, pol: Angle of incidence (degrees) and polarization.
    amp_err (ndarray, optional): Amplitude errors used as weights.

    Returns:
    dict: 'params', 'errors', 'names', 'r2', 'chi2_red', 'success', 'message'.
    """
    w = np.ones(len(freq)) if amp_err is None or not np.all(np.asarray(amp_err) > 0) else 1 / np.asarray(amp_err)
    resid = lambda p: (np.abs(R_model(freq, terms, p, theta, pol)) - amp) * w
    p, err, res = _run_least_squares(resid, p0, lb, ub, fixed)
    r = np.abs(R_model(freq, terms, p, theta, pol)) - amp
    ss_tot = np.sum((amp - amp.mean())**2)
    return {'params': p, 'errors': err, 'names': model_param_names(terms), 'success': bool(res.success), 'message': res.message,
            'r2': float(1 - np.sum(r**2) / ss_tot) if ss_tot > 0 else np.nan,
            'chi2_red': float(2 * res.cost / max(len(freq) - np.sum(~np.asarray(fixed, bool)), 1))}


def fit_reflection_complex(freq, R_meas, terms, p0, lb, ub, fixed, theta=0.0, pol='s', dt0=0.0, fit_dt=True, dt_bounds=(-5, 5)):
    """
    Joint fit of the complex reflection: R_meas * exp(-2 pi i f dt) = R_model(f), with the model parameters and
    (optionally) the time shift dt free.

    Parameters:
    freq (ndarray): Frequencies (THz) in the fit range.
    R_meas (ndarray): Complex measured R (relative to an ideal mirror), before the time-shift correction.
    terms, p0, lb, ub, fixed, theta, pol: As in fit_reflection_amplitude.
    dt0 (float): Initial (or fixed) time shift (ps).
    fit_dt (bool): If False, dt is kept at dt0.
    dt_bounds (tuple): Bounds of dt (ps).

    Returns:
    dict: 'params', 'errors', 'names', 'dt', 'dt_err', 'r2', 'chi2_red', 'success', 'message'.
    """
    n_p = len(p0)
    P0 = np.append(np.asarray(p0, float), dt0)
    LB = np.append(np.asarray(lb, float), dt_bounds[0])
    UB = np.append(np.asarray(ub, float), dt_bounds[1])
    FX = np.append(np.asarray(fixed, bool), not fit_dt)

    def resid(p):
        d = R_meas * np.exp(-2j * np.pi * freq * p[-1]) - R_model(freq, terms, p[:n_p], theta, pol)
        return np.concatenate([d.real, d.imag])

    p, err, res = _run_least_squares(resid, P0, LB, UB, FX)
    d = R_meas * np.exp(-2j * np.pi * freq * p[-1])
    r = resid(p)
    ss_tot = np.sum(np.abs(d - d.mean())**2)
    return {'params': p[:n_p], 'errors': err[:n_p], 'names': model_param_names(terms), 'dt': float(p[-1]), 'dt_err': float(err[-1]),
            'success': bool(res.success), 'message': res.message,
            'r2': float(1 - np.sum(r**2) / ss_tot) if ss_tot > 0 else np.nan,
            'chi2_red': float(2 * res.cost / max(len(r) - np.sum(~FX), 1))}


def _band_filter(freq, f_lo, f_hi, taper=0.1):
    """Smooth band-pass (cosine edges of width taper*(f_hi - f_lo)) used to compare waveforms within the analysis band."""
    w = np.zeros(len(freq))
    edge = max(taper * (f_hi - f_lo), 1e-9)
    inside = (freq >= f_lo) & (freq <= f_hi)
    w[inside] = 1.0
    lo = (freq >= f_lo - edge) & (freq < f_lo)
    hi = (freq > f_hi) & (freq <= f_hi + edge)
    w[lo] = 0.5 * (1 - np.cos(np.pi * (freq[lo] - (f_lo - edge)) / edge))
    w[hi] = 0.5 * (1 + np.cos(np.pi * (freq[hi] - f_hi) / edge))
    return w


def simulate_sample_waveform(ref_td, R_meas_model, freq_model, window='hann', min_time=-np.inf, max_time=np.inf, pad_power2=1,
                             dt=0.0, band=None):
    """
    Simulated sample waveform E_sim(t) = IFFT[ E_ref(f) * R_meas_model(f) * exp(2 pi i f dt) ] (package phase convention),
    from the windowed and padded reference, as done by do_fft.

    Parameters:
    ref_td (ndarray): Reference time trace [time, field].
    R_meas_model (ndarray): Model of the measured ratio E_sample/E_reference on freq_model.
    freq_model (ndarray): Frequency axis of R_meas_model (THz). Interpolated to the FFT axis (R = 1 outside).
    window, min_time, max_time, pad_power2: As in do_fft.
    dt (float): Delay of the sample (ps).
    band (tuple, optional): (f_lo, f_hi) band-pass applied to the result.

    Returns:
    tuple: (time axis of the padded trace, simulated sample waveform)
    """
    mask = (ref_td[0] > min_time) & (ref_td[0] < max_time)
    t = ref_td[0][mask]
    spec, freq, n_fft = _windowed_rfft(ref_td[1][mask], t, window, pad_power2)
    Rm = np.interp(freq, freq_model, np.real(R_meas_model), left=1, right=1) + \
        1j * np.interp(freq, freq_model, np.imag(R_meas_model), left=0, right=0)
    H = np.conj(Rm) * np.exp(-2j * np.pi * freq * dt)       # scipy rfft convention is the complex conjugate
    if band is not None:
        H = H * _band_filter(freq, *band)
    sim = irfft(spec * H, n_fft)
    t_full = t[0] + np.arange(n_fft) * abs(t[1] - t[0])
    return t_full, sim


def _windowed_rfft(E, t, window, pad_power2):
    w = get_asym_window(window, len(E))
    if pad_power2 == 0:
        n_fft = len(E)
    else:
        if 2**pad_power2 < len(E):
            pad_power2 = int(np.log2(len(E))) + 1
        n_fft = 2**pad_power2
    x = np.zeros(n_fft)
    x[:len(E)] = E * w
    return rfft(x), rfftfreq(n_fft, abs(t[1] - t[0])), n_fft


def fit_time_shift_waveform(ref_td, samp_td, R_meas_model, freq_model, window='hann', min_time=-np.inf, max_time=np.inf,
                            pad_power2=1, band=None, dt_range=(-2, 2)):
    """
    Fits the time shift dt between the measured sample waveform and the waveform simulated from the reference and the
    model reflection, E_sim(t; dt) (see simulate_sample_waveform). Both are windowed and band-passed in the same way.

    Returns:
    dict: 'dt' (ps), 'rms' (relative rms residual), 't', 'E_samp' (filtered), 'E_sim' (at dt), 'E_sim0' (at dt = 0),
          'xcorr_dt' (initial guess from the cross-correlation).
    """
    mask = (samp_td[0] > min_time) & (samp_td[0] < max_time)
    t = samp_td[0][mask]
    s_spec, freq, n_fft = _windowed_rfft(samp_td[1][mask], t, window, pad_power2)
    r_spec, _, _ = _windowed_rfft(ref_td[1][(ref_td[0] > min_time) & (ref_td[0] < max_time)], t, window, pad_power2)
    Rm = np.interp(freq, freq_model, np.real(R_meas_model), left=1, right=1) + \
        1j * np.interp(freq, freq_model, np.imag(R_meas_model), left=0, right=0)
    B = _band_filter(freq, *band) if band is not None else np.ones(len(freq))
    S = s_spec * B
    M = r_spec * np.conj(Rm) * B
    tt = t[0] + np.arange(n_fft) * abs(t[1] - t[0])

    # Cross-correlation for the initial guess (circular, on the padded grid)
    xc = irfft(S * np.conj(M), n_fft)
    lag = int(np.argmax(xc))
    if lag > n_fft // 2:
        lag -= n_fft
    dt0 = lag * abs(t[1] - t[0])

    norm = np.sum(np.abs(S)**2)

    def cost(d):
        return np.sum(np.abs(S - M * np.exp(-2j * np.pi * freq * d))**2) / norm

    # The cost oscillates with period ~1/f_max: dense grid over the whole range, then a local refinement
    f_hi = freq[B > 0].max() if np.any(B > 0) else freq.max()
    step = min((dt_range[1] - dt_range[0]) / 2000, 1 / (20 * f_hi))
    grid = np.arange(dt_range[0], dt_range[1] + step / 2, step)
    costs = np.array([cost(g) for g in grid])
    g0 = grid[int(np.argmin(costs))]
    res = minimize_scalar(cost, bounds=(g0 - step, g0 + step), method='bounded', options={'xatol': 1e-7})
    d = float(res.x)
    return {'dt': d, 'rms': float(np.sqrt(cost(d))), 't': tt, 'E_samp': irfft(S, n_fft),
            'E_sim': irfft(M * np.exp(-2j * np.pi * freq * d), n_fft), 'E_sim0': irfft(M, n_fft), 'xcorr_dt': float(dt0)}


def fit_time_shift_spectrum(freq, R_meas, R_mod, dt_range=(-2, 2)):
    """
    Fits the time shift dt that minimizes sum |R_meas exp(-2 pi i f dt) - R_model|^2 over the given frequencies.

    Returns:
    dict: 'dt' (ps), 'rms' (relative rms residual).
    """
    norm = np.sum(np.abs(R_mod)**2)
    cost = lambda d: np.sum(np.abs(R_meas * np.exp(-2j * np.pi * freq * d) - R_mod)**2) / norm
    step = min((dt_range[1] - dt_range[0]) / 2000, 1 / (20 * np.max(freq)))
    grid = np.arange(dt_range[0], dt_range[1] + step / 2, step)
    d0 = grid[np.argmin([cost(g) for g in grid])]
    res = minimize_scalar(cost, bounds=(d0 - step, d0 + step), method='bounded', options={'xatol': 1e-7})
    return {'dt': float(res.x), 'rms': float(np.sqrt(cost(res.x)))}


def fft_with_errors(scans, window='hann', min_time=-np.inf, max_time=np.inf, pad_power2=1):
    """
    FFT (do_fft) of the average of several scans, with standard errors of amplitude and phase from the individual scans
    (phase error from the deviation of each scan's spectrum from the mean phasor, which needs no unwrapping).

    Parameters:
    scans (ndarray): (n_scans x n_time) fields on a common time axis, or a list of [time, field] arrays.
    window, min_time, max_time, pad_power2: As in do_fft.

    Returns:
    ndarray: [freq, amplitude, phase, amplitude error, phase error] (errors are zero for a single scan).
    """
    scans = [np.asarray(s) for s in scans]
    t = scans[0][0]
    fields = np.array([s[1] for s in scans])
    mean = do_fft(np.array([t, fields.mean(axis=0)]), window=window, min_time=min_time, max_time=max_time, pad_power2=pad_power2)
    n = len(fields)
    if n < 2:
        return np.array([mean[0], mean[1], mean[2], np.zeros(len(mean[0])), np.zeros(len(mean[0]))])
    specs = []
    for E in fields:
        F = do_fft(np.array([t, E]), window=window, min_time=min_time, max_time=max_time, pad_power2=pad_power2)
        specs.append(F[1] * np.exp(-1j * F[2]))
    specs = np.array(specs)
    Fm = mean[1] * np.exp(-1j * mean[2])
    amp_err = np.std(np.abs(specs), axis=0, ddof=1) / np.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        dev = np.angle(specs / Fm[None, :])
    phase_err = np.nan_to_num(np.std(dev, axis=0, ddof=1)) / np.sqrt(n)
    return np.array([mean[0], mean[1], mean[2], amp_err, phase_err])
