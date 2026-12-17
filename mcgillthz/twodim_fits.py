"""Fits used in the analysis of 2D THz spectra (and of any 1D curve taken from them).

Three families, all fitted with ``scipy.optimize.curve_fit`` and returning the same kind of result dict:

* **Peaks** (line widths): sums of Gaussian, Lorentzian or pseudo-Voigt peaks on an optional constant or linear
  baseline, e.g. a cross section of a 2D spectrum, a projection or a linear absorption spectrum.
  ``guess_peaks`` finds starting values, ``fit_peaks`` fits, ``peak_table`` gives the centre, FWHM, amplitude and
  area of each peak with their errors.
* **Decays** (dynamics): mono- and bi-exponential, stretched exponential and exponentially damped oscillation, e.g.
  the amplitude of a filtered 2D peak against the excitation delay. ``fit_decay`` fits from a start delay on.
* **Trends** (a fit parameter against temperature, field or polarization angle): linear, power laws, order
  parameter, Arrhenius, Bose-Einstein, Curie-Weiss, anharmonic phonon decay, and angular (cos 2θ ...) laws.

Every fit result is a dict with: ``params``, ``errors`` (1σ from the covariance; NaN for fixed parameters or when the
covariance could not be estimated), ``names``, ``fixed``, ``r2``, ``chi2_red``, ``success``, ``message``, and the
model as a callable ``f(x)`` (``result['curve'](x)``).
"""

import warnings

import numpy as np                              # type: ignore
from scipy.optimize import curve_fit            # type: ignore
from scipy.signal import find_peaks, peak_widths  # type: ignore

FWHM_GAUSS = 2.0 * np.sqrt(2.0 * np.log(2.0))   # FWHM / sigma of a Gaussian
KB_MEV = 0.08617333262                          # Boltzmann constant (meV/K)


# ======================================================================================================== generic fit
def _fit(model, x, y, p0, lb, ub, fixed=None, sigma=None, maxfev=20000):
    """curve_fit of model(x, p) with some parameters fixed. Returns the standard result dict."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    p0, lb, ub = (np.asarray(v, float).copy() for v in (p0, lb, ub))
    fixed = np.zeros(len(p0), bool) if fixed is None else np.asarray(fixed, bool)
    ok = np.isfinite(x) & np.isfinite(y)
    if sigma is not None:
        sigma = np.asarray(sigma, float)
        ok &= np.isfinite(sigma) & (sigma > 0)
        sigma = sigma[ok]
    x, y = x[ok], y[ok]
    free = ~fixed
    n_free = int(free.sum())
    if len(x) < n_free + 1:
        raise ValueError(f"Not enough points to fit: {len(x)} points for {n_free} free parameters.")
    # curve_fit needs a starting point strictly inside the bounds
    span = np.where(np.isfinite(ub - lb), ub - lb, np.abs(p0) + 1.0)
    p0 = np.clip(p0, lb + 1e-9 * span, ub - 1e-9 * span)

    def f_free(xx, *pf):
        p = p0.copy()
        p[free] = pf
        return model(xx, p)

    params, errors = p0.copy(), np.full(len(p0), np.nan)
    success, message = True, 'converged'
    if n_free > 0:
        try:
            pf, cov = curve_fit(f_free, x, y, p0=p0[free], bounds=(lb[free], ub[free]), sigma=sigma,
                                absolute_sigma=sigma is not None, maxfev=maxfev)
        except RuntimeError as e:   # no convergence: keep the starting values, report it
            pf, cov, success, message = p0[free], None, False, str(e)
        params[free] = pf
        if cov is not None and np.all(np.isfinite(cov)):
            errors[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
    resid = y - model(x, params)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan
    dof = max(len(x) - n_free, 1)
    chi2 = float(np.sum((resid / sigma) ** 2)) if sigma is not None else float(np.sum(resid ** 2))
    return {'params': params, 'errors': errors, 'fixed': fixed, 'r2': r2, 'chi2_red': chi2 / dof,
            'success': success, 'message': message, 'n_points': int(len(x)),
            'curve': (lambda xx, _p=params.copy(): model(np.asarray(xx, float), _p))}


# ================================================================================================== peaks / widths
LINESHAPES = ['Lorentzian', 'Gaussian', 'Pseudo-Voigt']
PEAK_PARAMS = {'Gaussian': ['A', 'x0', 'fwhm'], 'Lorentzian': ['A', 'x0', 'fwhm'], 'Pseudo-Voigt': ['A', 'x0', 'fwhm', 'eta']}
BASELINES = {'None': [], 'Constant': ['c0'], 'Linear': ['c0', 'c1']}
PEAK_SIGNS = ['Positive', 'Negative', 'Either']
PAR_LABELS = {'A': 'amplitude', 'x0': 'centre', 'fwhm': 'FWHM', 'eta': 'η (Lorentzian fraction)',
              'c0': 'baseline c0', 'c1': 'baseline slope c1'}


def gaussian(x, A, x0, fwhm):
    return A * np.exp(-4.0 * np.log(2.0) * (x - x0) ** 2 / fwhm ** 2)


def lorentzian(x, A, x0, fwhm):
    return A / (1.0 + 4.0 * (x - x0) ** 2 / fwhm ** 2)


def pseudo_voigt(x, A, x0, fwhm, eta):
    """eta·Lorentzian + (1 − eta)·Gaussian with the same amplitude and FWHM."""
    return eta * lorentzian(x, A, x0, fwhm) + (1.0 - eta) * gaussian(x, A, x0, fwhm)


SHAPE_FUNCS = {'Gaussian': gaussian, 'Lorentzian': lorentzian, 'Pseudo-Voigt': pseudo_voigt}


def peak_area(shape, A, fwhm, eta=0.5):
    """Area under one peak."""
    g = A * fwhm * np.sqrt(np.pi / (4.0 * np.log(2.0)))
    lo = A * np.pi * fwhm / 2.0
    return {'Gaussian': g, 'Lorentzian': lo}.get(shape, eta * lo + (1.0 - eta) * g)


def peak_param_names(shape, n_peaks, baseline='None'):
    """Parameter names: P1_A, P1_x0, P1_fwhm (, P1_eta), P2_..., then c0 (, c1)."""
    names = [f"P{i + 1}_{p}" for i in range(int(n_peaks)) for p in PEAK_PARAMS[shape]]
    return names + list(BASELINES[baseline])


def multi_peak(x, params, shape, n_peaks, baseline='None', x_ref=0.0):
    """Sum of n_peaks peaks plus the baseline c0 (+ c1·(x − x_ref))."""
    x = np.asarray(x, float)
    k = len(PEAK_PARAMS[shape])
    f = SHAPE_FUNCS[shape]
    y = np.zeros_like(x)
    for i in range(int(n_peaks)):
        y = y + f(x, *params[i * k:(i + 1) * k])
    nb = int(n_peaks) * k
    if baseline in ('Constant', 'Linear'):
        y = y + params[nb]
    if baseline == 'Linear':
        y = y + params[nb + 1] * (x - x_ref)
    return y


def peak_components(x, params, shape, n_peaks):
    """Each peak on its own (no baseline)."""
    k = len(PEAK_PARAMS[shape])
    return [SHAPE_FUNCS[shape](np.asarray(x, float), *params[i * k:(i + 1) * k]) for i in range(int(n_peaks))]


def guess_peaks(x, y, shape, n_peaks, baseline='None', sign='Positive'):
    """Starting values and bounds for fit_peaks: the n_peaks most prominent peaks (of y, −y or |y − baseline|), their
    heights and half-maximum widths, and a baseline from the lowest values. Returns (p0, lb, ub, names)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    names = peak_param_names(shape, n_peaks, baseline)
    if len(x) < 3:
        raise ValueError("Fewer than 3 points in the fit range.")
    span = float(x[-1] - x[0]) or 1.0
    dx = float(np.median(np.diff(x))) if len(x) > 1 else span
    if baseline == 'None':
        base = 0.0
    elif sign == 'Negative':
        base = float(np.percentile(y, 90))
    elif sign == 'Positive':
        base = float(np.percentile(y, 10))
    else:
        base = float(np.median(y))
    yy = y - base
    work = {'Positive': yy, 'Negative': -yy}.get(sign, np.abs(yy))
    idx, props = find_peaks(work, prominence=0)
    if len(idx):
        good = props['prominences'] > 0
        idx, prom = idx[good], props['prominences'][good]
        idx = np.sort(idx[np.argsort(prom)[::-1][:int(n_peaks)]])
    if not len(idx):
        idx = np.array([int(np.argmax(work))])
    with warnings.catch_warnings():     # a maximum at the edge of the range has no half width: replaced below
        warnings.simplefilter('ignore')
        widths = peak_widths(work, idx, rel_height=0.5)[0] * dx
    centres = list(x[idx])
    amps = list(yy[idx])
    fw = [float(np.clip(w, 2 * dx, span)) if w > 0 else span / (4 * int(n_peaks)) for w in widths]
    while len(centres) < int(n_peaks):            # not enough peaks found: spread the rest over the range
        j = len(centres)
        c = x[0] + span * (j + 1) / (int(n_peaks) + 1)
        centres.append(c)
        amps.append(float(np.interp(c, x, yy)))
        fw.append(span / (2 * int(n_peaks)))
    pairs = sorted(zip(centres, amps, fw))
    p0, lb, ub = [], [], []
    a_lim = 10 * float(np.max(np.abs(yy))) + 1e-30
    for c, a, w in pairs:
        if sign == 'Positive':
            a, alo, ahi = max(a, 1e-12 * a_lim), 0.0, a_lim
        elif sign == 'Negative':
            a, alo, ahi = min(a, -1e-12 * a_lim), -a_lim, 0.0
        else:
            alo, ahi = -a_lim, a_lim
        vals = {'A': (a, alo, ahi), 'x0': (c, x[0], x[-1]), 'fwhm': (w, dx / 4, 4 * span), 'eta': (0.5, 0.0, 1.0)}
        for p in PEAK_PARAMS[shape]:
            v, lo, hi = vals[p]
            p0.append(v); lb.append(lo); ub.append(hi)
    if baseline in ('Constant', 'Linear'):
        p0.append(base); lb.append(-np.inf); ub.append(np.inf)
    if baseline == 'Linear':
        p0.append(0.0); lb.append(-np.inf); ub.append(np.inf)
    return np.array(p0), np.array(lb), np.array(ub), names


def fit_peaks(x, y, shape, n_peaks, baseline='None', p0=None, lb=None, ub=None, fixed=None, sigma=None,
              sign='Positive'):
    """Fits a sum of peaks (see multi_peak). Missing starting values / bounds come from guess_peaks. The linear
    baseline is c0 + c1·(x − x_mid), with x_mid the middle of the fit range. The result dict (see the module) also
    has 'shape', 'n_peaks', 'baseline', 'x_ref', 'names', 'components' (callable: x -> list of peaks) and 'table'."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g0, glb, gub, names = guess_peaks(x, y, shape, n_peaks, baseline, sign)
    p0 = g0 if p0 is None else np.asarray(p0, float)
    lb = glb if lb is None else np.asarray(lb, float)
    ub = gub if ub is None else np.asarray(ub, float)
    x_ref = float(np.nanmean([np.nanmin(x), np.nanmax(x)]))
    model = lambda xx, p: multi_peak(xx, p, shape, n_peaks, baseline, x_ref)
    res = _fit(model, x, y, p0, lb, ub, fixed, sigma)
    res.update(shape=shape, n_peaks=int(n_peaks), baseline=baseline, x_ref=x_ref, names=names, p0=p0)
    res['components'] = lambda xx, _p=res['params'].copy(): peak_components(xx, _p, shape, n_peaks)
    res['table'] = peak_table(res)
    return res


def peak_table(res):
    """One row per peak: centre, FWHM, amplitude, area (and η) with their errors, sorted by centre."""
    shape, n = res['shape'], res['n_peaks']
    k = len(PEAK_PARAMS[shape])
    p, e = res['params'], res['errors']
    rows = []
    for i in range(n):
        v = dict(zip(PEAK_PARAMS[shape], p[i * k:(i + 1) * k]))
        er = dict(zip(PEAK_PARAMS[shape], e[i * k:(i + 1) * k]))
        eta = v.get('eta', 0.5)
        area = peak_area(shape, v['A'], v['fwhm'], eta)
        # relative errors of A and FWHM added in quadrature (correlations neglected)
        rel = np.sqrt(np.nansum([(er['A'] / v['A']) ** 2 if v['A'] else np.nan,
                                 (er['fwhm'] / v['fwhm']) ** 2 if v['fwhm'] else np.nan]))
        row = {'peak': i + 1, 'centre': v['x0'], 'centre_err': er['x0'], 'fwhm': abs(v['fwhm']),
               'fwhm_err': er['fwhm'], 'amplitude': v['A'], 'amplitude_err': er['A'], 'area': area,
               'area_err': abs(area) * rel if np.isfinite(rel) else np.nan}
        if shape == 'Pseudo-Voigt':
            row['eta'], row['eta_err'] = eta, er['eta']
        rows.append(row)
    rows.sort(key=lambda r: r['centre'])
    for j, r in enumerate(rows):
        r['peak'] = j + 1
    return rows


# ========================================================================================================== decays
DECAY_MODELS = {
    'Mono-exponential': ['A1', 'tau1', 'C'],
    'Bi-exponential': ['A1', 'tau1', 'A2', 'tau2', 'C'],
    'Stretched exponential': ['A', 'tau', 'beta', 'C'],
    'Damped oscillation': ['A', 'tau', 'f', 'phi', 'C'],
}
DECAY_FORMULAS = {
    'Mono-exponential': "y = A1·exp(−(τ − τ_s)/τ1) + C",
    'Bi-exponential': "y = A1·exp(−(τ − τ_s)/τ1) + A2·exp(−(τ − τ_s)/τ2) + C   (τ1 < τ2)",
    'Stretched exponential': "y = A·exp(−((τ − τ_s)/τ)^β) + C",
    'Damped oscillation': "y = A·exp(−(τ − τ_s)/τ)·cos(2πf(τ − τ_s) + φ) + C",
}
DECAY_UNITS = {'A1': '', 'A2': '', 'A': '', 'C': '', 'tau1': 'ps', 'tau2': 'ps', 'tau': 'ps', 'beta': '',
               'f': 'THz', 'phi': 'rad'}


def decay_model(model):
    """model(x, p) with x = τ − τ_s."""
    if model == 'Mono-exponential':
        return lambda x, p: p[0] * np.exp(-x / p[1]) + p[2]
    if model == 'Bi-exponential':
        return lambda x, p: p[0] * np.exp(-x / p[1]) + p[2] * np.exp(-x / p[3]) + p[4]
    if model == 'Stretched exponential':
        return lambda x, p: p[0] * np.exp(-np.power(np.clip(x, 0, None) / p[1], p[2])) + p[3]
    if model == 'Damped oscillation':
        return lambda x, p: p[0] * np.exp(-x / p[1]) * np.cos(2 * np.pi * p[2] * x + p[3]) + p[4]
    raise ValueError(f"Unknown decay model {model!r}")


def guess_decay(x, y, model):
    """Starting values and bounds for fit_decay (x = τ − τ_s ≥ 0, sorted)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    span = max(float(x.max() - x.min()), 1e-3)
    n_end = max(1, len(y) // 8)
    C0 = float(np.mean(y[-n_end:]))
    A0 = float(y[0] - C0) or float(np.max(np.abs(y - C0))) or 1.0
    # time at which |y − C| first drops below 1/e of its start
    below = np.where(np.abs(y - C0) < abs(A0) / np.e)[0]
    t_e = float(x[below[0]]) if len(below) and x[below[0]] > 0 else span / 5
    inf = np.inf
    if model == 'Mono-exponential':
        return [A0, t_e, C0], [-inf, 1e-6, -inf], [inf, 100 * span, inf]
    if model == 'Bi-exponential':
        return [A0 / 2, t_e / 4, A0 / 2, 2 * t_e, C0], [-inf, 1e-6, -inf, 1e-6, -inf], [inf, 100 * span, inf, 100 * span, inf]
    if model == 'Stretched exponential':
        return [A0, t_e, 0.8, C0], [-inf, 1e-6, 0.05, -inf], [inf, 100 * span, 3.0, inf]
    # damped oscillation: frequency from the FFT of the detrended data (resampled on a uniform grid)
    xu = np.linspace(x.min(), x.max(), max(len(x), 16))
    yu = np.interp(xu, x, y - C0)
    spec = np.abs(np.fft.rfft(yu * np.hanning(len(yu))))
    fr = np.fft.rfftfreq(len(yu), xu[1] - xu[0])
    f0 = float(fr[1 + np.argmax(spec[1:])]) if len(fr) > 2 else 1.0 / span
    amp = float(np.max(np.abs(y - C0))) or 1.0
    phi0 = 0.0 if y[0] - C0 >= 0 else np.pi
    return ([amp, span / 2, f0, phi0, C0], [0.0, 1e-6, 0.0, -2 * np.pi, -inf],
            [inf, 100 * span, 0.5 / max(float(np.median(np.diff(x))), 1e-6), 2 * np.pi, inf])


def fit_decay(tau, y, model='Mono-exponential', start=None, end=None, sigma=None, fix_offset=False, p0=None):
    """Fits a decay model for start ≤ τ ≤ end (start: the largest |y| by default). The result dict (see the
    module) also has 'model', 'start', 'end', 'names', 'curve' (callable on τ, not τ − τ_s) and 'linewidths'
    ({name: Γ = 1/(π·τ_i) in THz}, the Lorentzian FWHM of a field decaying as exp(−t/τ_i)).
    """
    tau, y = np.asarray(tau, float), np.asarray(y, float)
    ok = np.isfinite(tau) & np.isfinite(y)
    if start is None:
        start = float(tau[ok][np.argmax(np.abs(y[ok]))])
    end = float(np.nanmax(tau)) if end is None else float(end)
    m = ok & (tau >= start - 1e-12) & (tau <= end + 1e-12)
    names = DECAY_MODELS[model]
    if m.sum() < len(names) + 1:
        raise ValueError(f"Not enough points between τ_s = {start:g} and τ_end = {end:g} ps.")
    order = np.argsort(tau[m])
    xx, yy = tau[m][order] - start, y[m][order]
    ss = None if sigma is None else np.asarray(sigma, float)[m][order]
    g0, lb, ub = guess_decay(xx, yy, model)
    p0 = np.asarray(g0 if p0 is None else p0, float)
    fixed = np.zeros(len(names), bool)
    if fix_offset:
        fixed[-1] = True
        p0[-1] = 0.0
    f = decay_model(model)
    res = _fit(f, xx, yy, p0, lb, ub, fixed, ss)
    p, e = res['params'], res['errors']
    if model == 'Bi-exponential' and p[1] > p[3]:          # τ1 is always the fast component
        perm = [2, 3, 0, 1, 4]
        p, e = p[perm], e[perm]
        res['params'], res['errors'] = p, e
    res['curve'] = lambda t, _p=p.copy(), _s=start: f(np.asarray(t, float) - _s, _p)
    res.update(model=model, start=start, end=end, names=names)
    res['linewidths'] = {}
    for nm in ('tau1', 'tau2', 'tau'):
        if nm in names:
            i = names.index(nm)
            if p[i] > 0:
                res['linewidths'][nm] = (1.0 / (np.pi * p[i]), e[i] / (np.pi * p[i] ** 2) if np.isfinite(e[i]) else np.nan)
    return res


# ========================================================================================================== trends
def _lin_guess(x, y):
    b, a = np.polyfit(x, y, 1) if len(x) > 1 else (0.0, float(np.mean(y)))
    return a, b


def _angle_basis(x, y, n=2):
    """Least squares y = a + b cos(nθ) + c sin(nθ) (θ in degrees): returns (offset, amplitude, θ0 in degrees)."""
    th = np.deg2rad(x)
    M = np.column_stack([np.ones_like(th), np.cos(n * th), np.sin(n * th)])
    (a, b, c), *_ = np.linalg.lstsq(M, y, rcond=None)
    return a, float(np.hypot(b, c)), float(np.rad2deg(np.arctan2(c, b) / n))


def _trend_defs():
    inf = np.inf

    def lin(x, y):
        a, b = _lin_guess(x, y)
        return [a, b], [-inf, -inf], [inf, inf]

    def quad(x, y):
        c = np.polyfit(x, y, 2) if len(x) > 2 else [0.0, 0.0, float(np.mean(y))]
        return [c[2], c[1], c[0]], [-inf] * 3, [inf] * 3

    def power(x, y):
        m = (x > 0) & (y != 0)
        if m.sum() >= 2:
            n, lnA = np.polyfit(np.log(x[m]), np.log(np.abs(y[m])), 1)
            A = np.sign(np.mean(y[m])) * np.exp(lnA)
        else:
            n, A = 1.0, float(np.mean(y))
        return [A, n], [-inf, -20], [inf, 20]

    def power_c(x, y):
        A, n = power(x, y)[0]
        return [A, n, 0.0], [-inf, -20, -inf], [inf, 20, inf]

    def order_par(x, y):
        o = np.argsort(x)
        xs, ys = x[o], y[o]
        rel = np.abs(ys - ys[-1])
        big = np.where(rel > 0.1 * rel.max())[0] if rel.max() > 0 else np.array([len(xs) - 1])
        j = int(big[-1]) if len(big) else len(xs) - 1
        Tc = 0.5 * (xs[j] + xs[j + 1]) if j + 1 < len(xs) else 1.05 * float(xs[-1])
        A = float(ys[0] - ys[-1]) or 1.0
        return [A, Tc, 0.35, float(ys[-1])], [-inf, float(np.min(x)) + 1e-6, 0.01, -inf], [inf, 10 * float(np.max(x)) + 1, 3.0, inf]

    def order_starts(x, y, p0):
        xmax = float(np.max(x))
        return [[p0[0], tc, b, p0[3]] for tc in dict.fromkeys([p0[1], 1.02 * xmax, 0.8 * xmax]) for b in (0.15, 0.35, 0.6)]

    def arrhenius(x, y):
        return [float(np.ptp(y)) or 1.0, 10.0, float(np.min(y))], [-inf, 0.0, -inf], [inf, 1e4, inf]

    def bose(x, y):
        return [float(np.min(y)), float(np.ptp(y)) or 1.0, 10.0], [-inf, -inf, 0.01], [inf, inf, 1e3]

    def anharm(x, y):
        return [float(np.min(y)), (float(np.ptp(y)) or 1.0) / 2, 10.0], [-inf, -inf, 0.01], [inf, inf, 1e3]

    def curie(x, y):
        return [float(np.ptp(y) * np.median(x)) or 1.0, float(np.min(x)) - 1.0, float(np.min(y))], \
               [-inf, -inf, -inf], [inf, float(np.min(x)) - 1e-6, inf]

    def cos2(x, y):
        a, amp, th0 = _angle_basis(x, y, 2)          # cos²(θ−θ0) = (1 + cos 2(θ−θ0))/2
        return [2 * amp, th0, a - amp], [-inf, -180.0, -inf], [inf, 180.0, inf]

    def cos2t(x, y):
        a, amp, th0 = _angle_basis(x, y, 2)
        return [amp, th0, a], [-inf, -180.0, -inf], [inf, 180.0, inf]

    def cos2t4t(x, y):
        a, amp, th0 = _angle_basis(x, y, 2)
        return [amp, 0.0, th0, a], [-inf, -inf, -180.0, -inf], [inf, inf, 180.0, inf]

    def sin22(x, y):
        a, amp, th0 = _angle_basis(x, y, 4)          # sin²(2(θ−θ0)) = (1 − cos 4(θ−θ0))/2
        return [2 * amp, th0 + 45.0, a - amp], [-inf, -180.0, -inf], [inf, 180.0, inf]

    d = np.deg2rad
    return {
        'Linear': dict(f=lambda x, p: p[0] + p[1] * x, names=['a', 'b'], guess=lin, formula="y = a + b·x"),
        'Quadratic': dict(f=lambda x, p: p[0] + p[1] * x + p[2] * x ** 2, names=['a', 'b', 'c'], guess=quad,
                          formula="y = a + b·x + c·x²"),
        'Power law': dict(f=lambda x, p: p[0] * np.power(np.abs(x), p[1]), names=['A', 'n'], guess=power,
                          formula="y = A·xⁿ  (n: order of the response in x)"),
        'Power law + offset': dict(f=lambda x, p: p[0] * np.power(np.abs(x), p[1]) + p[2], names=['A', 'n', 'C'],
                                   guess=power_c, formula="y = A·xⁿ + C"),
        'Order parameter': dict(f=lambda x, p: p[0] * np.power(np.clip(1 - x / p[1], 0, None), p[2]) + p[3],
                                names=['A', 'Tc', 'beta', 'C'], guess=order_par, starts=order_starts,
                                formula="y = A·(1 − T/Tc)^β + C  (zero above Tc)"),
        'Arrhenius': dict(f=lambda x, p: p[0] * np.exp(-p[1] / (KB_MEV * np.clip(x, 1e-9, None))) + p[2],
                          names=['A', 'Ea (meV)', 'C'], guess=arrhenius, formula="y = A·exp(−Ea/k_B·T) + C"),
        'Bose-Einstein': dict(f=lambda x, p: p[0] + p[1] / np.expm1(p[2] / (KB_MEV * np.clip(x, 1e-9, None))),
                              names=['y0', 'A', 'E (meV)'], guess=bose, formula="y = y0 + A / (exp(E/k_B·T) − 1)"),
        'Anharmonic decay': dict(f=lambda x, p: p[0] + p[1] * (1 + 2 / np.expm1(p[2] / (2 * KB_MEV * np.clip(x, 1e-9, None)))),
                                 names=['y0', 'A', 'E (meV)'], guess=anharm,
                                 formula="y = y0 + A·(1 + 2/(exp(E/2k_B·T) − 1))  (Klemens: phonon of energy E "
                                         "decaying into two)"),
        'Curie-Weiss': dict(f=lambda x, p: p[0] / (x - p[1]) + p[2], names=['C', 'θ', 'y0'], guess=curie,
                            formula="y = C/(T − θ) + y0"),
        'cos²(θ − θ0)': dict(f=lambda x, p: p[0] * np.cos(d(x - p[1])) ** 2 + p[2], names=['A', 'θ0 (°)', 'C'],
                             guess=cos2, formula="y = A·cos²(θ − θ0) + C"),
        'cos 2(θ − θ0)': dict(f=lambda x, p: p[0] * np.cos(2 * d(x - p[1])) + p[2], names=['A', 'θ0 (°)', 'C'],
                              guess=cos2t, formula="y = A·cos 2(θ − θ0) + C"),
        'cos 2θ + cos 4θ': dict(f=lambda x, p: p[0] * np.cos(2 * d(x - p[2])) + p[1] * np.cos(4 * d(x - p[2])) + p[3],
                                names=['A2', 'A4', 'θ0 (°)', 'C'], guess=cos2t4t,
                                formula="y = A2·cos 2(θ − θ0) + A4·cos 4(θ − θ0) + C"),
        'sin²(2(θ − θ0))': dict(f=lambda x, p: p[0] * np.sin(2 * d(x - p[1])) ** 2 + p[2], names=['A', 'θ0 (°)', 'C'],
                                guess=sin22, formula="y = A·sin²(2(θ − θ0)) + C"),
    }


TREND_MODELS = _trend_defs()
MODE_TRENDS = {
    'Temperature': ['Linear', 'Quadratic', 'Order parameter', 'Arrhenius', 'Bose-Einstein', 'Anharmonic decay',
                    'Curie-Weiss', 'Power law', 'Power law + offset'],
    'Field': ['Power law', 'Power law + offset', 'Linear', 'Quadratic'],
    'Polarization': ['cos²(θ − θ0)', 'cos 2(θ − θ0)', 'cos 2θ + cos 4θ', 'sin²(2(θ − θ0))', 'Linear'],
}
MODE_TRENDS['Other'] = list(TREND_MODELS)


def fit_trend(x, y, model, sigma=None, p0=None, fixed=None):
    """Fits one of TREND_MODELS. The result dict (see the module) also has 'model', 'names' and 'formula'."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if sigma is not None:
        sigma = np.asarray(sigma, float)
        if not np.any(np.isfinite(sigma[ok]) & (sigma[ok] > 0)):
            sigma = None
        else:   # points without an error get the median error
            med = np.nanmedian(sigma[ok][sigma[ok] > 0])
            sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, med)
    d = TREND_MODELS[model]
    g0, lb, ub = d['guess'](x[ok], y[ok])
    starts = [p0] if p0 is not None else d.get('starts', lambda xx, yy, g: [g])(x[ok], y[ok], g0)
    res = None
    for st in starts:       # several starting points for the models with local minima: keep the best fit
        try:
            r = _fit(d['f'], x, y, st, lb, ub, fixed, sigma)
        except (ValueError, RuntimeError):
            continue
        if res is None or (np.isfinite(r['chi2_red']) and r['chi2_red'] < res['chi2_red']):
            res = r
    if res is None:
        res = _fit(d['f'], x, y, g0, lb, ub, fixed, sigma)
    res.update(model=model, names=d['names'], formula=d['formula'])
    return res
