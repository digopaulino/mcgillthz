"""Reading 2D THz scans written by the new acquisition program (thz2d, the Python program that
replaced the LabVIEW VI).

File layout (see the README of 2DTHzCode):

* one file per channel, ``NAME_A.csv``, ``NAME_B.csv`` and ``NAME_AB.csv``. NAME is ``PREFIX``
  (repetition 1), ``PREFIX_1``, ``PREFIX_2`` ... (later repetitions), ``PREFIX_avg`` (average of the
  complete repetitions), or the name of an export of the post-processing tab
  (default ``PREFIX_avg_cor``, ``PREFIX_cor``, ``PREFIX_2_cor`` ...).
* line 1 is a header of comma-separated ``key:value`` fields (``Notes`` last, it may hold commas);
  every following line is the trace at one delay, one value per pixel in increasing detection time.
* the time axis is ``t = (pixel - Time zero pixel) * |Time axis calibration (ps/px)|``; the delay of a
  line is ``Stage start time (fs) + n * Delay step size (fs)``.
* the traces are already divided by the intensity calibration (header field ``Intensity
  calibration``), so no calibration file is needed. Exports of the post-processing tab also have the
  pulse-A leak removed from AB (header field ``Leak subtraction``, and the removed leak in
  ``NAME_leak.csv``), so no leak subtraction is needed either.
* the values are fractions of (I+ - I-)/(I+ + I-); ``THzExpNew`` converts them to % on loading, the
  unit of the old LabVIEW data.
* leaked background: when it was measured, AB was saved with it subtracted. ``PREFIX_bg.csv``,
  ``PREFIX_1_bg.csv`` ... ``PREFIX_avg_bg.csv`` hold four rows (subtracted background, measured NL,
  A and B of the background block): the raw AB is ``AB + row 1``. Exports moved these files into a
  ``raw_files`` subfolder.

``THzExpNew`` loads such a scan into the same structure as ``THzExp`` (DataFrames ``A``, ``B``,
``AB`` and ``NL`` with a ``time`` column and one column per delay τ in ps), so every analysis and
plotting function of ``twodim_analysis`` works on it unchanged.
"""

import io
import os
import re

import numpy as np                  # type: ignore
import pandas as pd                 # type: ignore
from scipy.signal import hilbert    # type: ignore

from .twodim_analysis import THzExp

CHANNELS = ('A', 'B', 'AB')
RAW_DIR = 'raw_files'
BG_ROWS = ('subtracted', 'NL', 'A', 'B')
# Longest first, so that NAME_AB.csv is not read as NAME_A + "B.csv"
FILE_SUFFIXES = ('_leak.csv', '_AB.csv', '_NL.csv', '_bg.csv', '_A.csv', '_B.csv')


# ----------------------------------------------------------------------------- reading files
def read_thz2d_csv(path):
    """Read one file of a thz2d 2D scan: returns (header dict, data array (n_delays, n_pixels)).

    A last line without its newline (a file still being written) is ignored.
    """
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    lines = text.splitlines()
    if len(lines) > 1 and not text.endswith('\n'):
        lines = lines[:-1]
    head = lines[0].rstrip(',') if lines else ''
    meta = {}
    notes_at = head.find('Notes:')
    if notes_at >= 0:
        meta['Notes'] = head[notes_at + len('Notes:'):].rstrip(',').strip()
        head = head[:notes_at].rstrip(',')
    for part in head.split(','):
        if ':' in part:
            k, v = part.split(':', 1)
            meta[k.strip()] = v.strip()
    body = [l for l in lines[1:] if l.strip()]
    if body:
        data = np.loadtxt(io.StringIO('\n'.join(body)), delimiter=',', ndmin=2)
    else:
        data = np.zeros((0, 0))
    return meta, data


def is_thz2d_file(path):
    """True if the first line of the file looks like a thz2d header (it has 'Time zero pixel')."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return 'Time zero pixel' in f.readline()
    except (OSError, UnicodeDecodeError):
        return False


def thz2d_base(path):
    """The scan path without the channel suffix: '/d/run_avg_cor_AB.csv' -> '/d/run_avg_cor'.
    A path without a known suffix is returned unchanged (minus a trailing '.csv')."""
    path = str(path)
    for suf in FILE_SUFFIXES:
        if path.endswith(suf):
            return path[:-len(suf)]
    return path[:-4] if path.endswith('.csv') else path


def extract_thz2d_bases(file_paths):
    """Unique scan bases of a list of selected files (any channel, background or leak file), sorted."""
    return sorted({thz2d_base(p) for p in file_paths if str(p).endswith('.csv')})


def pick_thz2d_sets(bases):
    """One file set per scan from a list of bases (``extract_thz2d_bases``), for when every file of a
    folder was selected: an export of the average (``PREFIX_avg_cor``) first, then any other export
    (``..._cor``), then the average (``PREFIX_avg``), then the first repetition (``PREFIX``).
    Returns (kept bases sorted, {kept base: [left-out bases]})."""
    bases = list(dict.fromkeys(bases))

    def stem(b):
        n = b[:-len('_cor')] if b.endswith('_cor') else b
        return n[:-len('_avg')] if n.endswith('_avg') else n

    stems = {stem(b) for b in bases}

    def key(b):
        s = stem(b)
        m = re.match(r'^(.+)_(\d+)$', s)
        return m.group(1) if m and m.group(1) in stems else s

    def rank(b):
        if b.endswith('_avg_cor'):
            return 0
        if b.endswith('_cor'):
            return 1
        if b.endswith('_avg'):
            return 2
        return 3 if stem(b) == key(b) else 4        # repetition 1 before the later ones

    groups = {}
    for b in bases:
        groups.setdefault(key(b), []).append(b)
    kept, dropped = [], {}
    for k, g in groups.items():
        g = sorted(g, key=lambda b: (rank(b), len(b), b))
        kept.append(g[0])
        if len(g) > 1:
            dropped[g[0]] = g[1:]
    return sorted(kept), dropped


def _num(header, key, default=np.nan):
    try:
        return float(str(header.get(key, default)).split()[0])
    except (ValueError, IndexError):
        return default


def background_removed_in_file(header):
    """Whether the AB file of a scan was saved with the leaked background subtracted.

    Exports of the post-processing tab say so in 'Measured background' (subtracted / not
    subtracted / none); the scan files themselves have 'Background subtracted' in the AB header."""
    if 'Measured background' in header:
        return str(header['Measured background']).strip().lower().startswith('subtracted')
    return 'Background subtracted' in header


def _bg_names_from_header(header):
    """Candidate background file names from an export header ('Leak subtraction:<method> on <set
    label> of <PREFIX>; ...') and from 'Repetition: n (...)'."""
    names = []
    desc = str(header.get('Leak subtraction', ''))
    prefix, label = None, ''
    if desc:
        desc = desc.split(';')[0].strip()
        if desc.lower().startswith('none (') and desc.endswith(')'):
            rest = desc[len('none ('):-1]
        elif ' on ' in desc:
            rest = desc.split(' on ', 1)[1]
        else:
            rest = ''
        if ' of ' in rest:
            label, prefix = rest.rsplit(' of ', 1)
            prefix = prefix.strip()
    if prefix:
        m = re.match(r'repetition (\d+)', label.strip())
        if m:
            r = int(m.group(1))
            names.append(f'{prefix}_bg.csv' if r == 1 else f'{prefix}_{r - 1}_bg.csv')
        else:                                   # average or corrected average
            names.append(f'{prefix}_avg_bg.csv')
    return names


def find_thz2d_background(base, header=None):
    """Path of the leaked-background file that goes with the scan ``base`` (see ``thz2d_base``), or
    None. Looks for ``base_bg.csv`` (and, for an export ``X_cor``, ``X_bg.csv``, or the set named in
    its header), in the scan's folder, in its ``raw_files`` subfolder, and in the parent folder when
    the scan itself is in ``raw_files``."""
    folder, name = os.path.split(str(base))
    names = [f'{name}_bg.csv']
    if name.endswith('_cor'):
        names.append(f'{name[:-4]}_bg.csv')
    if header:
        names += _bg_names_from_header(header)
    dirs = [folder, os.path.join(folder, RAW_DIR)]
    if os.path.basename(os.path.normpath(folder)) == RAW_DIR:
        dirs.append(os.path.dirname(os.path.normpath(folder)))
    for n in dict.fromkeys(names):
        for d in dirs:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                return p
    return None


def _a_peak_slope(A, t, delays):
    """Slope d(t of A's envelope peak)/d(delay), from the rows whose peak is not at the window edges."""
    if A.shape[0] < 3:
        return np.nan
    env = np.abs(hilbert(A, axis=1))
    pk = np.argmax(env, axis=1)
    L = A.shape[1]
    ok = (pk > 0.05 * L) & (pk < 0.95 * L)
    if ok.sum() < 3 or np.ptp(delays[ok]) == 0:
        return np.nan
    return np.polyfit(delays[ok], t[pk[ok]], 1)[0]


# ----------------------------------------------------------------------------- the experiment class
PERCENT = 100.0

TIME_CONVENTIONS = {
    'steady': 'Steady nonlinearity: a larger tau moves pulse A back in time, away from pulse B; t = lab probe time',
    'moving': 'Moving nonlinearity: a larger tau moves pulse A (and the nonlinearity) to later probe times; '
              't = lab probe time - tau, so pulse A and the nonlinearity stay put',
}


def moving_frame_axis(t, taus):
    """The probe-time axis t' = t - tau that holds every delay: the lab axis t (uniform), extended with its own
    step so that t - tau fits for the largest and smallest tau."""
    dt = float(t[1] - t[0])
    n_before = int(np.ceil(max(float(np.max(taus)), 0.0) / dt - 1e-9))
    n_after = int(np.ceil(max(-float(np.min(taus)), 0.0) / dt - 1e-9))
    return t[0] + dt * np.arange(-n_before, len(t) + n_after)


def to_moving_frame(arr, t, taus, t_new):
    """Rows of ``arr`` (one per tau, on the lab axis t) moved to t' = t - tau on ``t_new``: the value at t' is
    the measured value at t = t' + tau (linear interpolation; 0 outside the measured window)."""
    out = np.zeros((arr.shape[0], len(t_new)))
    for i, tau in enumerate(taus):
        out[i] = np.interp(t_new + tau, t, arr[i], left=0.0, right=0.0)
    return out     # the program saves fractions of (I+ - I-)/(I+ + I-); the analysis works in % (as the old data)


class THzExpNew(THzExp):
    """A 2D THz scan from the thz2d acquisition program, with the attributes of ``THzExp``.

    Everything that is available is loaded: the A, B and AB files, the leaked-background file and,
    for an export of the post-processing tab, the leak it removed (``NAME_leak.csv``). The values are
    converted from fractions to % (as in the old LabVIEW data). ``A``, ``B``, ``AB`` and ``NL`` start
    as the *processed* data, with the leaked background and the leak removed; ``set_view`` puts
    either of them back, and ``channel_view`` returns any combination without changing the scan.

    Parameters
    ----------
    name : str
        Any file of the scan (``NAME_AB.csv``, ``NAME_A.csv`` ...) or its base path ``NAME``.
    background_file : str, optional
        The ``_bg.csv`` file to use; by default it is found with ``find_thz2d_background``.
    zero : 'AB max' (default) or 'header'
        'AB max': t and τ zeroed at the largest |AB| (as ``THzExp`` does for the old data).
        'header': t = 0 at the header's time-zero pixel, τ = 0 at the stage's Δτ = 0.
    tau_sign : 'auto', 'file' or 'flipped'
        'file': τ is the delay of the file ('Stage start time' + n · step). 'flipped': τ = -delay.
        'auto': the sign for which pulse A arrives at t ≈ -τ, as in the old (LabVIEW) data, so the
        defaults and sign conventions of the analysis are the same for both.
    time_convention : 'steady' or 'moving'
        'steady' (steady nonlinearity): τ as given by ``tau_sign``; with 'auto', a larger τ moves
        pulse A back in time (t ≈ -τ), away from pulse B, and the probe time t is the lab time.
        'moving' (moving nonlinearity): τ is flipped, so a larger τ moves pulse A (and the nonlinear
        signal) to later probe times (t ≈ +τ), and the probe time becomes t' = t - τ, which keeps
        pulse A and the nonlinearity at the same t' for every τ (pulse B then moves, to t' = -τ).
        Each delay's trace is shifted onto a longer t' grid with the same step (linear interpolation;
        zero where that delay was not measured). The leaked background, a single trace in lab time,
        is shifted the same way for every delay; ``bg_df`` keeps it in lab time.
    """

    def __init__(self, name, background_file=None, zero='AB max', tau_sign='auto', time_convention='steady',
                 time_window_pct=0.75, verbose=True):
        if time_convention not in TIME_CONVENTIONS:
            raise ValueError(f"time_convention must be one of {list(TIME_CONVENTIONS)}, not {time_convention!r}")
        self.base = thz2d_base(name)
        self.name = self.base
        self.calibration_file = None
        self.units = '%'

        headers, data = {}, {}
        for ch in CHANNELS:
            path = f'{self.base}_{ch}.csv'
            if not os.path.isfile(path):
                raise FileNotFoundError(f'{os.path.basename(path)} not found in {os.path.dirname(path) or "."}')
            headers[ch], data[ch] = read_thz2d_csv(path)
            if data[ch].size == 0:
                raise ValueError(f'{os.path.basename(path)} has no data rows')
        widths = {d.shape[1] for d in data.values()}
        if len(widths) != 1:
            raise ValueError(f'the A, B and AB files have different numbers of pixels: {sorted(widths)}')
        n = min(d.shape[0] for d in data.values())       # a stopped repetition may differ by a row
        A, B, AB = (PERCENT * data[ch][:n].astype(float) for ch in CHANNELS)
        L = AB.shape[1]
        self.header = headers['AB']
        if 'Time zero pixel' not in self.header:
            raise ValueError(f'{os.path.basename(self.base)}_AB.csv does not have a thz2d header '
                             '(no "Time zero pixel"): use the old-data GUIs / THzExp for it')

        # --- leaked background: the processed AB has it removed
        self.bg_removed_in_file = background_removed_in_file(self.header)
        self.background_file = background_file or find_thz2d_background(self.base, self.header)
        self.bg_header, self.bg_rows = {}, None
        if self.background_file:
            self.bg_header, rows = read_thz2d_csv(self.background_file)
            if rows.ndim == 2 and rows.shape[0] >= 1 and rows.shape[1] == L:
                self.bg_rows = PERCENT * rows
        self.bg_profile = self.bg_rows[0].copy() if self.bg_rows is not None else None
        self.has_background = self.bg_profile is not None
        if self.has_background and not self.bg_removed_in_file:
            AB = AB - self.bg_profile                       # saved with it in: remove it here
        if self.has_background:
            self.background_note = ('removed (as saved)' if self.bg_removed_in_file
                                    else 'removed here (the file was saved with it in)')
        elif self.bg_removed_in_file:
            self.background_note = 'removed (as saved); its file was not found, so it cannot be shown'
        else:
            self.background_note = 'none measured for this scan'

        # --- leak removed by the post-processing export (already out of the AB file)
        self.leak_file = f'{self.base}_leak.csv' if os.path.isfile(f'{self.base}_leak.csv') else None
        leak = None
        if self.leak_file:
            _, lk = read_thz2d_csv(self.leak_file)
            if lk.ndim == 2 and lk.shape[1] == L and lk.shape[0] >= n:
                leak = PERCENT * lk[:n]
        self.has_leak = leak is not None
        self.leak_method = str(self.header.get('Leak subtraction', '')).split(';')[0].strip()
        if self.has_leak:
            self.leak_note = f'removed by the export ({self.leak_method or "leak subtraction"})'
        elif self.leak_method and not self.leak_method.lower().startswith('none'):
            self.leak_note = 'removed by the export; its leak file was not found, so it cannot be shown'
        else:
            self.leak_note = 'not removed (no leak subtraction in this file)'

        # --- axes
        ps_px = _num(self.header, 'Time axis calibration (ps/px)', 0.01)
        t0_px = _num(self.header, 'Time zero pixel', 0.0)
        if not np.isfinite(ps_px) or ps_px == 0:
            ps_px = 0.01
        if ps_px < 0:                   # the rows were reversed when saved: pixel L-1-t0 is time zero
            t0_px = L - 1 - t0_px
        t = (np.arange(L) - t0_px) * abs(ps_px)
        start_fs = _num(self.header, 'Stage start time (fs)', 0.0)
        step_fs = _num(self.header, 'Delay step size (fs)', 1.0)
        delays_ps = (start_fs + step_fs * np.arange(n)) / 1000.0
        self.delay_ps = delays_ps

        if tau_sign == 'flipped':
            sign = -1.0
        elif tau_sign == 'file':
            sign = 1.0
        else:
            slope = _a_peak_slope(A, t, delays_ps)
            sign = -1.0 if np.isfinite(slope) and slope > 0 else 1.0
        self.tau_sign = sign
        taus = sign * delays_ps
        order = np.argsort(taus, kind='stable')
        taus = taus[order]
        A, B, AB = A[order], B[order], AB[order]
        if leak is not None:
            leak = leak[order]
        self.base_tau_step = abs(step_fs) / 1000.0
        self.tau_step = self.base_tau_step

        def to_df(arr, tt, tau_vals):
            df = pd.DataFrame(arr.T, columns=list(np.round(tau_vals, 3) + 0.0))   # + 0.0: no '-0.0' label
            df.insert(0, 'time', tt)
            return df

        if zero == 'AB max':
            r_start = int(max(0, (L * (1 - time_window_pct)) // 2))
            r_end = int(min(L, (L * (1 + time_window_pct)) // 2))
            sub = np.abs(AB.T[r_start:r_end, :])
            local_t0, self.tau0_index = np.unravel_index(np.argmax(sub), sub.shape)
            self.t0_index = int(r_start + local_t0)
            t = t - t[self.t0_index]
            taus = taus - taus[self.tau0_index]
        else:
            self.t0_index = int(np.argmin(np.abs(t)))
            self.tau0_index = int(np.argmin(np.abs(taus)))
        self.zero = zero
        t_lab = t
        bg_2d = np.tile(self.bg_profile, (len(taus), 1)) if self.has_background else None    # (n_tau, n_time)
        # The lab frame (lab probe time, steady-convention tau), kept for the still-background removal
        self._lab = {'t': t_lab.copy(), 'taus': taus.copy(), 'A': A.copy(), 'B': B.copy(), 'AB': AB.copy(),
                     'leak': None if leak is None else leak.copy()}

        # --- time convention: moving nonlinearity = flip τ and follow pulse A (t' = t - τ)
        self.time_convention = time_convention
        if time_convention == 'moving':
            taus = -taus[::-1]
            A, B, AB = A[::-1], B[::-1], AB[::-1]
            leak = leak[::-1] if leak is not None else None
            bg_2d = bg_2d[::-1] if bg_2d is not None else None
            t_new = moving_frame_axis(t, taus)
            A, B, AB = (to_moving_frame(arr, t, taus, t_new) for arr in (A, B, AB))
            leak = to_moving_frame(leak, t, taus, t_new) if leak is not None else None
            bg_2d = to_moving_frame(bg_2d, t, taus, t_new) if bg_2d is not None else None
            t = t_new
            self.t0_index = int(np.argmin(np.abs(t)))
            self.tau0_index = int(np.argmin(np.abs(taus)))
            self.tau_sign = -self.tau_sign

        self.A, self.B = to_df(A, t, taus), to_df(B, t, taus)
        self._AB_processed = to_df(AB, t, taus)
        self._leak_tt = leak.T if leak is not None else None          # (n_time, n_tau), like the DataFrames
        self._bg_tt = bg_2d.T if bg_2d is not None else None
        self.leak_df = to_df(leak, t, taus) if leak is not None else None
        self.bg_df = None
        if self.bg_rows is not None:
            self.bg_df = pd.DataFrame({'time': t_lab})                # the background block, in lab time
            for i, r in enumerate(self.bg_rows[:len(BG_ROWS)]):
                self.bg_df[BG_ROWS[i]] = r

        self.view = {'background': False, 'leak': False}
        self.AB = self.channel_view('AB')
        self.NL = self.channel_view('NL')
        self.metadata = self._make_metadata(n)

        self.ft_data = None
        self.freq_t = None
        self.freq_tau = None

        if verbose:
            self.summary()

    def _make_metadata(self, n):
        h = self.header
        return {
            'scans': n,
            'step': _num(h, 'Delay step size (fs)') / 1000.0,
            'time_cal': _num(h, 'Time axis calibration (ps/px)'),
            'stage1': _num(h, 'Stage 1'),
            'stage2': _num(h, 'Stage 2'),
            'notes': h.get('Notes', ''),
            'units': '% of (I+ - I-)/(I+ + I-) (the files hold fractions; x100 on loading)',
            'time convention': TIME_CONVENTIONS[self.time_convention],
            'tau = ': '-(stage delay)' if self.tau_sign < 0 else '+(stage delay)',
            't = ': 'lab probe time' if self.time_convention == 'steady' else 'lab probe time - tau',
            'zero': 'file header (time-zero pixel, stage dtau = 0)' if self.zero != 'AB max' else 'largest |AB|',
            'leaked background': self.background_note,
            'background file': os.path.basename(self.background_file) if self.background_file else 'none',
            'pulse-A leak': self.leak_note,
            'leak file': os.path.basename(self.leak_file) if self.leak_file else 'none',
            'data shown': self.view_note(),
        }

    def channel_view(self, ch='NL', background=False, leak=False):
        """A copy of A, B, AB or NL, processed (default) or with the leaked background and/or the export's
        leak put back (only those that are available; A and B never change)."""
        if ch in ('A', 'B'):
            return getattr(self, ch).copy()
        df = self._AB_processed.copy()
        cols = df.columns[1:]
        vals = df[cols].values
        if ch == 'NL':
            vals = vals - self.A[cols].values - self.B[cols].values
        if background and self.has_background:
            vals = vals + self._bg_tt
        if leak and self.has_leak:
            vals = vals + self._leak_tt
        df[cols] = vals
        return df

    @property
    def lab_time_range(self):
        """(min, max) of the lab probe time t (as measured; the moving convention shows t - tau instead)."""
        return float(self._lab['t'].min()), float(self._lab['t'].max())

    @property
    def lab_tau_range(self):
        """(min, max) of tau in the steady convention (the moving convention shows -tau)."""
        return float(self._lab['taus'].min()), float(self._lab['taus'].max())

    def still_background(self, t_min, t_max, tau_min, tau_max, background=None, leak=None):
        """A background that is still in the lab frame (does not move with tau in the lab probe time), as the
        B2 window of the old GUIs: the NL of the current view (or of the given one), averaged over tau inside
        the rectangle t_min <= t <= t_max (lab probe time), tau_min <= tau <= tau_max (steady convention).
        That average trace, zero outside [t_min, t_max], is the background at every tau. Returns
        (background, n, profile): the background as a DataFrame on the grid of ``self.NL`` (so in t - tau
        for the moving convention), the number of delays averaged, and the trace against the lab probe
        time (DataFrame: time, still background); (None, 0, None) if the rectangle holds no data."""
        background = self.view['background'] if background is None else background
        leak = self.view['leak'] if leak is None else leak
        lab = self._lab
        t, taus = lab['t'], lab['taus']
        nl = lab['AB'] - lab['A'] - lab['B']                     # (n_tau, n_time), lab frame
        if background and self.has_background:
            nl = nl + self.bg_profile[np.newaxis, :]
        if leak and self.has_leak and lab['leak'] is not None:
            nl = nl + lab['leak']
        lo_t, hi_t = sorted((float(t_min), float(t_max)))
        lo_tau, hi_tau = sorted((float(tau_min), float(tau_max)))
        in_tau = (taus >= lo_tau - 1e-9) & (taus <= hi_tau + 1e-9)
        in_t = (t >= lo_t - 1e-9) & (t <= hi_t + 1e-9)
        if not in_tau.any() or not in_t.any():
            return None, 0, None
        profile = np.where(in_t, nl[in_tau].mean(axis=0), 0.0)
        still = np.tile(profile, (len(taus), 1))                  # (n_tau, n_time)
        if self.time_convention == 'moving':
            taus_m = -taus[::-1]
            still = to_moving_frame(still[::-1], t, taus_m, self.NL['time'].values)
        df = self.NL.copy()
        df[df.columns[1:]] = still.T
        return df, int(in_tau.sum()), pd.DataFrame({'time': t, 'still background': profile})

    def set_view(self, background=False, leak=False):
        """Switch AB and NL in place: processed (default), or with the leaked background and/or the leak
        present again. A component that is not available stays out."""
        self.view = {'background': bool(background) and self.has_background, 'leak': bool(leak) and self.has_leak}
        self.AB = self.channel_view('AB', **self.view)
        self.NL = self.channel_view('NL', **self.view)
        if hasattr(self, 'metadata'):
            self.metadata['data shown'] = self.view_note()

    @property
    def is_processed(self):
        return not (self.view['background'] or self.view['leak'])

    def view_note(self):
        present = [n for k, n in (('background', 'leaked background'), ('leak', 'pulse-A leak')) if self.view[k]]
        return 'processed' if not present else ' and '.join(present) + ' present'

    def summary(self):
        print(f"Experiment: {self.name}")
        print(f"Notes: {self.metadata.get('notes', '')}")
        print(f"Channels (%): AB ({self.AB.shape}), A ({self.A.shape}), B ({self.B.shape}), NL ({self.NL.shape})")
        print(f"Leaked background: {self.background_note}; pulse-A leak: {self.leak_note}")


def load_thz2d_scan(name, config=None, **kwargs):
    """Processed ``THzExpNew`` with the loading options of an analysis config dict (keys ``zero_reference``,
    ``time_convention`` and ``tau_sign``); keyword arguments override them."""
    cfg = dict(config or {})
    opts = dict(zero=cfg.get('zero_reference', 'AB max'), tau_sign=cfg.get('tau_sign', 'auto'),
                time_convention=cfg.get('time_convention', 'steady'), verbose=False)
    opts.update(kwargs)
    return THzExpNew(name, **opts)


# ----------------------------------------------------------------------------- single blocks (.npz)
def is_thz2d_block(path):
    """True for a block saved by the acquisition program (Save current / autosave, ``.npz``). Calibration scans
    (``*_scan.npz``) are not blocks."""
    p = str(path).lower()
    return p.endswith('.npz') and not p.endswith('_scan.npz')


class THzBlockNPZ:
    """One block saved by the thz2d acquisition program (``.npz``: Save current / autosave), with the structure of
    ``THzExp``: DataFrames ``A``, ``B``, ``AB`` and ``NL`` with a ``time`` column and a single delay column, τ = 0.
    Meant as a reference scan (linear THz-TDS), which only needs the A and B traces at one delay.

    The block holds, per channel, its time axis ``t_<ch>_ps``, the balanced signal ``S_<ch>`` (fractions of
    (I+ - I-)/(I+ + I-), already divided by the intensity calibration in use, if any) and its standard error
    ``S_<ch>_sem``. The values are converted to % (as ``THzExpNew``).

    zero : 'AB max' (default) or 'header'
        'AB max': t = 0 at the largest |AB| in the central ``time_window_pct`` of the trace (as ``THzExpNew``).
        'header': t as saved by the program (its time-zero pixel).
    """

    def __init__(self, path, zero='AB max', time_window_pct=0.75, verbose=False):
        self.base = str(path)
        self.name = os.path.splitext(self.base)[0]
        self.calibration_file = None
        self.units = '%'
        self.time_convention = 'steady'
        self.warnings = []
        with np.load(self.base, allow_pickle=False) as z:
            missing = [c for c in CHANNELS if f'S_{c}' not in z.files or f't_{c}_ps' not in z.files]
            if missing:
                raise ValueError(f'{os.path.basename(self.base)} is not a block saved by the acquisition program '
                                 f'(no S_{missing[0]} / t_{missing[0]}_ps; a calibration scan cannot be a reference)')
            t = np.asarray(z['t_AB_ps'], float)
            sig, sem = {}, {}
            for c in CHANNELS:
                tc = np.asarray(z[f't_{c}_ps'], float)
                s = PERCENT * np.asarray(z[f'S_{c}'], float)
                e = PERCENT * np.asarray(z[f'S_{c}_sem'], float) if f'S_{c}_sem' in z.files else np.full_like(s, np.nan)
                if tc.shape != t.shape or not np.allclose(tc, t):      # not expected: one time axis for all channels
                    order = np.argsort(tc)
                    s, e = np.interp(t, tc[order], s[order]), np.interp(t, tc[order], e[order])
                sig[c], sem[c] = s, e
            cal = str(z['intensity_calibration']) if 'intensity_calibration' in z.files else ''
            n_cycles = int(z['n_cycles']) if 'n_cycles' in z.files else None
            stage = [float(v) for v in z['stage_mm']] if 'stage_mm' in z.files else [np.nan, np.nan]
            stamp = str(z['timestamp']) if 'timestamp' in z.files else ''
        if t.size < 2:
            raise ValueError(f'{os.path.basename(self.base)} holds no trace')
        order = np.argsort(t)
        t = t[order]
        sig = {c: v[order] for c, v in sig.items()}
        sem = {c: v[order] for c, v in sem.items()}
        if not cal:
            self.warnings.append(f'{os.path.basename(self.base)} was saved without the intensity calibration '
                                 '(none was in use in the acquisition program).')

        L = len(t)
        if zero == 'AB max':
            r_start = int(max(0, (L * (1 - time_window_pct)) // 2))
            r_end = int(min(L, (L * (1 + time_window_pct)) // 2))
            self.t0_index = int(r_start + np.argmax(np.abs(sig['AB'][r_start:r_end])))
            t = t - t[self.t0_index]
        else:
            self.t0_index = int(np.argmin(np.abs(t)))
        self.zero = zero
        self.tau0_index = 0
        self.delay_ps = np.array([0.0])
        self.tau_step = self.base_tau_step = 0.0
        self.tau_sign = 1.0

        def to_df(v):
            return pd.DataFrame({'time': t, 0.0: v})

        self.A, self.B, self.AB = to_df(sig['A']), to_df(sig['B']), to_df(sig['AB'])
        self.NL = to_df(sig['AB'] - sig['A'] - sig['B'])
        self.sem = {c: to_df(v) for c, v in sem.items()}
        self.has_background = self.has_leak = False
        self.bg_df = self.leak_df = None
        self.ft_data = self.freq_t = self.freq_tau = None
        self.metadata = {
            'scans': 1,
            'file': os.path.basename(self.base),
            'program': 'thz2d acquisition program, single block (.npz)',
            'units': '% of (I+ - I-)/(I+ + I-) (the file holds fractions; x100 on loading)',
            'intensity calibration': cal or 'none (not in use when it was measured)',
            'cycles': n_cycles,
            'stage1': stage[0],
            'stage2': stage[1] if len(stage) > 1 else np.nan,
            'timestamp': stamp,
            'zero': 'file (time-zero pixel)' if zero != 'AB max' else 'largest |AB|',
        }
        if verbose:
            self.summary()

    def summary(self):
        print(f"Block: {self.base}")
        print(f"Channels (%): AB, A, B, NL ({len(self.A)} points, one delay)")
        for w in self.warnings:
            print(f"Warning: {w}")


def load_reference_scan(path, config=None):
    """A reference scan for the linear THz-TDS of the 2D GUIs, from any of: a block saved by the acquisition
    program (``.npz``), a 2D scan of the acquisition program (``NAME_AB.csv`` ... or its base) or an old (LabVIEW)
    scan. Blocks use the ``zero_reference`` of ``config`` ('AB max' or 'header'); 2D scans all its loading options."""
    if is_thz2d_block(path):
        return THzBlockNPZ(path, zero=dict(config or {}).get('zero_reference', 'AB max'))
    if str(path).lower().endswith('.npz'):
        raise ValueError(f'{os.path.basename(str(path))} is a calibration scan of the acquisition program, '
                         'not a block: it cannot be a reference')
    base = thz2d_base(path)
    try:
        return load_thz2d_scan(base, config=config)
    except ValueError:      # not a file of the new program: read it as old (LabVIEW) data
        return THzExp(base, calibration_file=None, shift_times=True, verbose=False)
