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
class THzExpNew(THzExp):
    """A 2D THz scan from the thz2d acquisition program, with the attributes of ``THzExp``.

    Parameters
    ----------
    name : str
        Any file of the scan (``NAME_AB.csv``, ``NAME_A.csv`` ...) or its base path ``NAME``.
    remove_background : bool
        True: AB and NL with the leaked background removed. False: raw AB and NL (the background
        added back, or left in). Needs the background file when the AB file differs from the choice;
        without it the data are used as saved and ``background_note`` says so.
    background_file : str, optional
        The ``_bg.csv`` file to use; by default it is found with ``find_thz2d_background``.
    add_leak_back : bool
        Add the leak removed by the post-processing export (``NAME_leak.csv``) back to AB and NL.
    zero : 'header' or 'AB max'
        'header': t = 0 at the header's time-zero pixel, τ = 0 at the stage's Δτ = 0.
        'AB max': t and τ zeroed at the largest |AB| (as ``THzExp`` does for the old data).
    tau_sign : 'auto', 'file' or 'flipped'
        'file': τ is the delay of the file ('Stage start time' + n · step). 'flipped': τ = -delay.
        'auto': the sign for which pulse A arrives at t ≈ -τ, as in the old (LabVIEW) data, so the
        defaults and sign conventions of the analysis are the same for both.
    """

    def __init__(self, name, remove_background=True, background_file=None, add_leak_back=False,
                 zero='header', tau_sign='auto', time_window_pct=0.75, verbose=True):
        self.base = thz2d_base(name)
        self.name = self.base
        self.calibration_file = None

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
        A, B, AB = (data[ch][:n].astype(float) for ch in CHANNELS)
        L = AB.shape[1]
        self.header = headers['AB']
        if 'Time zero pixel' not in self.header:
            raise ValueError(f'{os.path.basename(self.base)}_AB.csv does not have a thz2d header '
                             '(no "Time zero pixel"): use the old-data GUIs / THzExp for it')

        # --- leaked background
        self.bg_removed_in_file = background_removed_in_file(self.header)
        self.background_file = background_file or find_thz2d_background(self.base, self.header)
        self.bg_header, self.bg_rows = {}, None
        if self.background_file:
            self.bg_header, rows = read_thz2d_csv(self.background_file)
            if rows.ndim == 2 and rows.shape[0] >= 1 and rows.shape[1] == L:
                self.bg_rows = rows
        self.bg_profile = self.bg_rows[0].copy() if self.bg_rows is not None else None
        self.has_background = self.bg_profile is not None
        self.background_removed = self.bg_removed_in_file
        if remove_background != self.bg_removed_in_file:
            if self.has_background:
                AB = AB + (self.bg_profile if not remove_background else -self.bg_profile)
                self.background_removed = bool(remove_background)
                self.background_note = ('background added back (raw data)' if not remove_background
                                        else 'background subtracted here (the file had it in)')
            elif self.bg_removed_in_file:
                self.background_note = 'background removed (as saved); its file was not found, so it cannot be added back'
            else:
                self.background_note = 'no leaked background was measured for this scan'
        elif not self.bg_removed_in_file and not self.has_background:
            self.background_note = 'no leaked background was measured for this scan'
        else:
            self.background_note = ('background removed (as saved)' if remove_background
                                    else 'raw data (as saved)')

        # --- leak removed by the post-processing export
        self.leak_file = f'{self.base}_leak.csv' if os.path.isfile(f'{self.base}_leak.csv') else None
        self.leak_added_back = False
        if add_leak_back and self.leak_file:
            _, leak = read_thz2d_csv(self.leak_file)
            if leak.shape[1] == L and leak.shape[0] >= n:
                AB = AB + leak[:n]
                self.leak_added_back = True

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

        self.A, self.B, self.AB = to_df(A, t, taus), to_df(B, t, taus), to_df(AB, t, taus)
        self.NL = to_df(AB - A - B, t, taus)
        self.bg_df = None
        if self.bg_rows is not None:
            self.bg_df = pd.DataFrame({'time': t})
            for i, r in enumerate(self.bg_rows[:len(BG_ROWS)]):
                self.bg_df[BG_ROWS[i]] = r

        self.metadata = self._make_metadata(n)

        self.ft_data = None
        self.freq_t = None
        self.freq_tau = None

        if verbose:
            self.summary()

    def _make_metadata(self, n):
        h = self.header
        md = {
            'scans': n,
            'step': _num(h, 'Delay step size (fs)') / 1000.0,
            'time_cal': _num(h, 'Time axis calibration (ps/px)'),
            'stage1': _num(h, 'Stage 1'),
            'stage2': _num(h, 'Stage 2'),
            'notes': h.get('Notes', ''),
            'tau = ': '-(stage delay)' if self.tau_sign < 0 else '+(stage delay)',
            'zero': 'file header (time-zero pixel, stage dtau = 0)' if self.zero != 'AB max' else 'largest |AB|',
            'leaked background': self.background_note,
            'background file': os.path.basename(self.background_file) if self.background_file else 'none',
        }
        if self.leak_file:
            md['export leak'] = ('added back from ' if self.leak_added_back else 'removed (as saved); file ') \
                + os.path.basename(self.leak_file)
        return md

    def channel_with_background(self, ch='NL', removed=True):
        """A copy of AB or NL with the leaked background removed (True) or in (False), whatever the
        loaded choice; A and B are returned unchanged. Without a background file: the loaded data."""
        df = getattr(self, ch).copy()
        if ch not in ('AB', 'NL') or not self.has_background or removed == self.background_removed:
            return df
        cols = df.columns[1:]
        delta = self.bg_profile if not removed else -self.bg_profile
        df[cols] = df[cols].values + delta[:, np.newaxis]
        return df

    def set_background(self, removed):
        """Switch AB and NL in place between background removed (True) and raw (False). Returns False
        (and changes nothing) when there is no background file to do it with."""
        removed = bool(removed)
        if removed == self.background_removed:
            return True
        if not self.has_background:
            return False
        self.AB = self.channel_with_background('AB', removed)
        self.NL = self.channel_with_background('NL', removed)
        self.background_removed = removed
        if removed == self.bg_removed_in_file:
            self.background_note = 'background removed (as saved)' if removed else 'raw data (as saved)'
        else:
            self.background_note = ('background added back (raw data)' if not removed
                                    else 'background subtracted here (the file had it in)')
        self.metadata['leaked background'] = self.background_note
        return True

    def summary(self):
        print(f"Experiment: {self.name}")
        print(f"Notes: {self.metadata.get('notes', '')}")
        print(f"Channels: AB ({self.AB.shape}), A ({self.A.shape}), B ({self.B.shape}), NL ({self.NL.shape})")
        print(f"Leaked background: {self.background_note}")


def load_thz2d_scan(name, config=None, **kwargs):
    """``THzExpNew`` with the loading options of an analysis config dict (keys ``bg_removed``,
    ``add_leak_back``, ``zero_reference``, ``tau_sign``); keyword arguments override them."""
    cfg = dict(config or {})
    opts = dict(remove_background=bool(cfg.get('bg_removed', True)),
                add_leak_back=bool(cfg.get('add_leak_back', False)),
                zero=cfg.get('zero_reference', 'header'),
                tau_sign=cfg.get('tau_sign', 'auto'),
                verbose=False)
    opts.update(kwargs)
    return THzExpNew(name, **opts)
