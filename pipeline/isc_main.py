# -*- coding: utf-8 -*-
"""
Step 4, pilot analysis (exploration sample): does physiological synchrony between viewers (ISC) reflect video-induced arousal?

Signals (all from the same amplifier, so timing is reliable; the time-misaligned eye-tracker data are not used):
  EEG      PREPROCESSED; CorrCA extracts the 3 most synchronised components (cross-fitted over two participant folds to avoid overfitting)
  HEOG     horizontal eye movements: CURATED raw EEG, F8 - F7
  VEOG     vertical eye movements: CURATED raw EEG, (Fp1+Fp2)/2 - (O1+O2)/2
  Blinks   blinks detected in the vertical EOG, converted to a "blink density" curve
  HR       PREPROCESSED ECG; R peaks detected over the whole recording give the instantaneous heart rate
  EDA      PREPROCESSED, in microsiemens (uS)
  Resp     PREPROCESSED (negative control: the literature expects no synchrony)

Analyses:
  1. Does each signal synchronise? Correlation with the mean response of the other viewers of the same clip (matched) vs of a different clip (mismatched)
      The reference group is fixed at K_REF random viewers, avoiding the bias that "more viewers give a cleaner reference"
  2. Reliability of clip-level ISC (viewers split randomly into two halves)
  3. H1 clip level: do clips with higher mean ISC have higher mean arousal? (control: valence)
  4. H2 individual level: within the same clip and the same person, do trials with higher ISC show arousal further above that of others?
  5. Control: "response magnitude" features (band power, blink count, heart-rate change, EDA response amplitude, etc.)
  6. Cross-validated prediction (grouped by participant, ridge regression): synchrony features vs magnitude features vs both combined
  7. Do the ISCs of different signals rise and fall together?
  8. Feasibility verdict

Requires: trials.csv (generated in step 2) and bdf_loader.py in the same folder
Outputs: isc_main_summary.txt, isc_main_figure.png (shareable)
      isc_main_trials.csv, isc_main_cache.pkl (trial-level data, keep local)
Usage:
    python isc_main.py                 (default: a random sample of 120 participants)
    More participants: first "set ISC_N_PART=200", then run; all participants: "set ISC_N_PART=0"
"""
import os
import sys
import io
import json
import time
import pickle
import hashlib
import contextlib
import traceback
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\multimodal-eeg-emotion"
HERE = os.path.dirname(os.path.abspath(__file__))
N_PART = int(os.environ.get("ISC_N_PART", 120))
N_WORKERS = int(os.environ.get("ISC_WORKERS", 8))
K_REF = int(os.environ.get("ISC_KREF", 15))      # reference group size
MIN_VIEWERS = K_REF + 1
SEED = 0
WIN = 10.0
FS_EEG, FS_SLOW, FS_HR, FS_BLINK, FS_POW = 50, 20, 4, 10, 100
N_COMP = 3
N_BOOT = 1000
CANON_EEG = ["Fp1", "Fp2", "F9", "F7", "F3", "Fz", "F4", "F8", "F10", "FC5", "FC1", "FC2", "FC6", "T9",
             "T7", "C3", "C4", "T8", "T10", "CP5", "CP1", "CP2", "CP6", "P9", "P7", "P3", "Pz", "P4", "P8",
             "P10", "O1", "O2", "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6", "FC3", "FCz", "FC4",
             "C5", "C1", "C2", "C6", "CP3", "CP4", "P5", "P1", "P2", "P6", "PO5", "PO3", "PO4", "PO6",
             "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "POz"]
MODS = ["eeg", "heog", "veog", "blink", "hr", "eda", "resp"]
NAMES = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "Blinks", "hr": "Heart rate", "eda": "EDA", "resp": "Respiration"}
EN = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "blink", "hr": "HR", "eda": "EDA", "resp": "Resp"}
MAG = {"theta": "theta power", "alpha": "alpha power", "beta": "beta power", "blinks": "blink count", "heog_sd": "HEOG amplitude",
       "hr_change": "heart-rate change", "scr": "SCR amplitude", "resp_sd": "respiration amplitude"}

OUT_TXT = os.path.join(HERE, "isc_main_summary.txt")
OUT_PNG = os.path.join(HERE, "isc_main_figure.png")
OUT_CSV = os.path.join(HERE, "isc_main_trials.csv")
OUT_CACHE = os.path.join(HERE, "isc_main_cache.pkl")


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.console = sys.stdout

    def write(self, s):
        self.f.write(s)
        try:
            self.console.write(s)
        except UnicodeEncodeError:
            enc = self.console.encoding or "utf-8"
            self.console.write(s.encode(enc, errors="replace").decode(enc, errors="replace"))

    def flush(self):
        self.f.flush()
        self.console.flush()


def section(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ======================================================================
# Loading and preprocessing (runs in worker processes)
# ======================================================================
def bin_mean(x, fs_in, fs_out):
    """Average within time bins (NaN ignored); works for any sampling rate (including 999 Hz)."""
    x = np.asarray(x, dtype=float)
    n_out = int(len(x) * fs_out / fs_in)
    idx = (np.arange(len(x)) * fs_out / fs_in).astype(np.int64)
    keep = (idx < n_out) & np.isfinite(x)
    s = np.bincount(idx[keep], weights=x[keep], minlength=n_out)
    c = np.bincount(idx[keep], minlength=n_out)
    with np.errstate(all="ignore"):
        return np.where(c > 0, s / c, np.nan)


def filt(x, lo, hi, fs, order=2):
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 10 * fs:
        return np.full_like(x, np.nan)
    idx = np.arange(len(x))
    filled = np.interp(idx, idx[ok], x[ok])
    if lo and hi:
        sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    elif hi:
        sos = butter(order, hi, btype="low", fs=fs, output="sos")
    else:
        sos = butter(order, lo, btype="high", fs=fs, output="sos")
    y = sosfiltfilt(sos, filled)
    y[~ok] = np.nan
    return y


def record_map_channels(bdf_path):
    """Read {modality: [(channel index, channel name), ...]} from the record_map."""
    with open(os.path.splitext(bdf_path)[0] + ".record_map", encoding="utf-8") as f:
        rm = json.load(f)
    out = {}
    for stream in (rm.get("stream_map") or {}).values():
        for gname, spec in stream.items():
            if not isinstance(spec, dict) or "correction" not in spec:
                continue
            corr = spec["correction"]
            if "channel_ranges" in spec:
                a, b = spec["channel_ranges"]
                idx = list(range(int(a), int(b) + 1))
            else:
                idx = list(spec.get("channel_indices", []))
            names = [c.get("name", "") for c in corr.get("Channels", [])]
            mod = str(corr.get("RecordType", gname)).lower()
            out.setdefault(mod, []).extend(zip(idx, names))
    return out


def read_by_index(reader, idx):
    return reader.readSignal(idx), reader.getSampleFrequency(idx)


def hr_continuous(ecg, fs):
    """Detect R peaks over the whole ECG; return a 4 Hz instantaneous heart-rate curve and the valid fraction."""
    from scipy.signal import butter, sosfiltfilt, find_peaks
    x = np.nan_to_num(np.asarray(ecg, dtype=float))
    if x.std() == 0:
        return None, 0.0
    sos = butter(3, [5, 25], btype="band", fs=fs, output="sos")
    s = sosfiltfilt(sos, x)
    if np.percentile(s, 99.5) < -np.percentile(s, 0.5):
        s = -s
    blk = int(10 * fs)
    thr = np.empty_like(s)
    for i in range(0, len(s), blk):
        thr[i:i + blk] = 0.4 * np.percentile(s[i:i + blk], 99)
    pk, _ = find_peaks(s, distance=int(0.33 * fs), height=thr)
    if len(pk) < 20:
        return None, 0.0
    t = pk / fs
    rr = np.diff(t)
    tm = t[1:]
    hr = 60.0 / np.where(rr > 0, rr, np.nan)
    med = pd.Series(hr).rolling(9, center=True, min_periods=1).median().to_numpy()
    ok = (rr > 0.33) & (rr < 1.5) & (np.abs(hr - med) < 0.2 * med)
    if ok.sum() < 20:
        return None, 0.0
    grid = np.arange(0, len(x) / fs, 1 / FS_HR)
    return np.interp(grid, tm[ok], hr[ok]), float(ok.mean())


def blinks_from_veog(veog100):
    """Detect blinks in the 100 Hz vertical EOG (large positive spikes after a 1-10 Hz band-pass). Returns blink times (s)."""
    from scipy.signal import find_peaks
    v = filt(veog100, 1.0, 10.0, FS_POW)
    ok = np.isfinite(v)
    if ok.sum() < 30 * FS_POW:
        return np.array([])
    v = np.where(ok, v, 0.0)
    med = np.median(v[ok])
    mad = np.median(np.abs(v[ok] - med)) * 1.4826 + 1e-9
    if np.percentile(v[ok], 0.5) < -np.percentile(v[ok], 99.5):   # flip the signal if the polarity is reversed
        v = -v
    pk, _ = find_peaks(v, prominence=6 * mad, width=(5, 50), distance=15)
    return pk / FS_POW


def blink_density(times, dur):
    grid = np.arange(0, dur, 1 / FS_BLINK)
    d = np.zeros(len(grid))
    idx = (times * FS_BLINK).astype(int)
    idx = idx[(idx >= 0) & (idx < len(d))]
    np.add.at(d, idx, 1.0)
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(d, sigma=0.25 * FS_BLINK) * FS_BLINK      # blinks per second


def cut(x, fs, t0, dur=WIN):
    i0 = int(round(t0 * fs))
    n = int(round(dur * fs))
    if x is None or i0 < 0 or i0 + n > (x.shape[-1]):
        return None
    return x[..., i0:i0 + n]


def band_power(seg100):
    """Welch power spectrum per channel -> log power in theta/alpha/beta (averaged over channels)."""
    from scipy.signal import welch
    ok = np.all(np.isfinite(seg100), axis=1)
    if ok.sum() < 5:
        return {}
    f, p = welch(seg100[ok], fs=FS_POW, nperseg=200, axis=-1)
    out = {}
    for name, (a, b) in {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}.items():
        sel = (f >= a) & (f < b)
        out[name] = float(np.mean(np.log(p[:, sel].mean(axis=1) + 1e-12)))
    return out


def process_session(job):
    """job: (pid, day, preprocessed file path, raw file path or None, [(trial_id, preprocessed onset, raw onset), ...])"""
    pid, day, pre_path, cur_path, trials = job
    sys.path.insert(0, HERE)
    out, info = {}, {"pid": pid, "day": day, "error": None}
    try:
        import pyedflib
        with contextlib.redirect_stdout(io.StringIO()):
            from bdf_loader import uV_to_uS
        chans = record_map_channels(pre_path)
        pos = {n.lower(): i for i, n in enumerate(CANON_EEG)}
        with pyedflib.EdfReader(pre_path) as r:
            eeg_idx = chans.get("eeg", [])
            fs = None
            eeg100 = np.full((len(CANON_EEG), 0), np.nan)
            rows = {}
            for idx, name in eeg_idx:
                key = name.strip().lower()
                if key not in pos:
                    continue
                sig, fs = read_by_index(r, idx)
                b = bin_mean(sig, fs, FS_POW)
                rows[pos[key]] = b
            info["fs"] = float(fs) if fs else None
            info["n_eeg"] = len(rows)
            if rows:
                n = min(len(v) for v in rows.values())
                eeg100 = np.full((len(CANON_EEG), n), np.nan, dtype=np.float32)
                for k, v in rows.items():
                    eeg100[k] = v[:n]
            def one(mod):
                lst = chans.get(mod, [])
                return read_by_index(r, lst[0][0]) if lst else (None, None)
            ecg, fs_ecg = one("ecg")
            gsr, fs_gsr = one("gsr")
            resp, fs_resp = one("respiration")
        eeg50 = None
        if eeg100.shape[1] > 0:
            n50 = eeg100.shape[1] // 2
            eeg50 = eeg100[:, :n50 * 2].reshape(len(CANON_EEG), n50, 2).mean(axis=2).astype(np.float32)
        hr, hr_q = hr_continuous(ecg, fs_ecg) if ecg is not None else (None, 0.0)
        eda = bin_mean(uV_to_uS(gsr), fs_gsr, FS_SLOW) if gsr is not None else None
        rsp = bin_mean(resp, fs_resp, FS_SLOW) if resp is not None else None
        info["hr_quality"] = hr_q
        # EOG from the raw data
        heog20 = veog20 = bl_times = bl_dens = None
        if cur_path and os.path.exists(cur_path):
            cch = record_map_channels(cur_path)
            want = {"f7", "f8", "fp1", "fp2", "o1", "o2"}
            got = {}
            with pyedflib.EdfReader(cur_path) as r:
                for idx, name in cch.get("eeg", []):
                    if name.strip().lower() in want:
                        sig, fs_c = read_by_index(r, idx)
                        got[name.strip().lower()] = bin_mean(sig, fs_c, FS_POW)
            if {"f7", "f8"} <= set(got):
                n = min(len(got["f7"]), len(got["f8"]))
                h = filt(got["f8"][:n] - got["f7"][:n], 0.1, 5.0, FS_POW)
                heog20 = bin_mean(h, FS_POW, FS_SLOW)
            if {"fp1", "fp2", "o1", "o2"} <= set(got):
                n = min(len(got[k]) for k in ["fp1", "fp2", "o1", "o2"])
                v_raw = (got["fp1"][:n] + got["fp2"][:n]) / 2 - (got["o1"][:n] + got["o2"][:n]) / 2
                veog20 = bin_mean(filt(v_raw, 0.1, 5.0, FS_POW), FS_POW, FS_SLOW)
                bl_times = blinks_from_veog(v_raw)
                bl_dens = blink_density(bl_times, n / FS_POW)
                info["blink_rate"] = float(len(bl_times) / (n / FS_POW) * 60)
            info["has_eog"] = heog20 is not None
        else:
            info["has_eog"] = False
        # cut the trials
        for tid, t_pre, t_cur in trials:
            d = {}
            seg = cut(eeg50, FS_EEG, t_pre)
            if seg is not None and np.isfinite(seg).mean() > 0.5:
                d["eeg"] = seg.astype(np.float32)
            seg100 = cut(eeg100, FS_POW, t_pre) if eeg100.shape[1] else None
            mag = band_power(seg100) if seg100 is not None else {}
            if hr is not None:
                w = cut(hr, FS_HR, t_pre)
                base = cut(hr, FS_HR, t_pre - 2.0, 2.0)
                if w is not None:
                    d["hr"] = w.astype(np.float32)
                    if base is not None:
                        mag["hr_change"] = float(np.mean(w) - np.mean(base))
            if eda is not None:
                w = cut(eda, FS_SLOW, t_pre)
                base = cut(eda, FS_SLOW, t_pre - 1.0, 1.0)
                if w is not None and np.isfinite(w).mean() > 0.9:
                    d["eda"] = w.astype(np.float32)
                    if base is not None:
                        mag["scr"] = float(np.nanmax(w[FS_SLOW:]) - np.nanmean(base))
            if rsp is not None:
                w = cut(rsp, FS_SLOW, t_pre)
                if w is not None and np.isfinite(w).mean() > 0.9:
                    d["resp"] = w.astype(np.float32)
                    mag["resp_sd"] = float(np.nanstd(w))
            if t_cur is not None and np.isfinite(t_cur):
                for key, arr, fs_ in [("heog", heog20, FS_SLOW), ("veog", veog20, FS_SLOW), ("blink", bl_dens, FS_BLINK)]:
                    w = cut(arr, fs_, t_cur)
                    if w is not None and np.isfinite(w).mean() > 0.9:
                        d[key] = w.astype(np.float32)
                if heog20 is not None:
                    w = cut(heog20, FS_SLOW, t_cur)
                    if w is not None:
                        mag["heog_sd"] = float(np.nanstd(w))
                if bl_times is not None:
                    mag["blinks"] = float(np.sum((bl_times >= t_cur) & (bl_times < t_cur + WIN)))
            d["mag"] = mag
            out[tid] = d
        return out, info
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return out, info


# ======================================================================
# ISC computation
# ======================================================================
def rowcorr(a, b):
    """Row-wise Pearson correlation (last axis is time), ignoring NaN."""
    m = np.isfinite(a) & np.isfinite(b)
    a = np.where(m, a, np.nan)
    b = np.where(m, b, np.nan)
    with np.errstate(all="ignore"):
        a = a - np.nanmean(a, axis=-1, keepdims=True)
        b = b - np.nanmean(b, axis=-1, keepdims=True)
        r = np.nansum(a * b, axis=-1) / np.sqrt(np.nansum(a * a, axis=-1) * np.nansum(b * b, axis=-1))
    return np.where(m.sum(axis=-1) >= 10, r, np.nan)


def corrca_fit(groups):
    """groups: one array per clip (viewers, channels, time). Returns the first N_COMP CorrCA spatial filters (channels, N_COMP)."""
    from scipy.linalg import eigh
    C = groups[0].shape[1]
    Rw = np.zeros((C, C))
    Rt = np.zeros((C, C))
    for X in groups:
        Xc = X - X.mean(axis=2, keepdims=True)
        S = Xc.sum(axis=0)
        Rt += S @ S.T
        Rw += np.einsum("nct,ndt->cd", Xc, Xc)
    Rb = Rt - Rw
    g = 0.2
    Rw = (1 - g) * Rw + g * np.mean(np.diag(Rw)) * np.eye(C)
    w, V = eigh(Rb, Rw)
    return V[:, np.argsort(w)[::-1][:N_COMP]]


def eeg_components(T, eeg):
    """Two participant folds: fit CorrCA on one fold and project the trials of the other fold's participants.
    Returns {trial_id: (N_COMP, time)} and which fold's filters each trial used."""
    tids = [t for t in T.trial_id if t in eeg]
    if not tids:
        return {}, {}
    cnt = np.zeros(eeg[tids[0]].shape[0])
    for t in tids:
        cnt += np.isfinite(eeg[t]).all(axis=1)
    ch_ok = cnt >= 0.99 * len(tids)
    rng = np.random.default_rng(SEED + 7)
    pids = sorted(T.pid.unique())
    fold = {p: i % 2 for i, p in enumerate(rng.permutation(pids))}
    info = T.set_index("trial_id")
    proj = {0: {}, 1: {}}
    for f in [0, 1]:
        groups = []
        for v, g in T[T.pid.map(fold) == f].groupby("video"):
            ids = [t for t in g.trial_id if t in eeg]
            if len(ids) >= 2:
                A = np.stack([np.nan_to_num(eeg[t][ch_ok]) for t in ids])
                groups.append(A)
        if not groups:
            continue
        W = corrca_fit(groups)
        for t in tids:
            proj[f][t] = (W.T @ np.nan_to_num(eeg[t][ch_ok])).astype(np.float32)
    # a participant in fold f uses the filters fitted on the other fold
    use = {t: 1 - fold[info.loc[t, "pid"]] for t in tids}
    return proj, use


def isc_table(T, series, rng, eeg_proj=None, eeg_use=None):
    """Matched and mismatched ISC for every trial and signal (reference group fixed at K_REF other viewers)."""
    rows = []
    for m in MODS:
        if m == "eeg":
            if not eeg_proj:
                continue
            S_by_fold = eeg_proj
        else:
            S = series[m]
            if not S:
                continue
        groups = {}
        for v, g in T.groupby("video"):
            if m == "eeg":
                ids = [t for t in g.trial_id if t in eeg_use]
            else:
                ids = [t for t in g.trial_id if t in S]
            p = g.set_index("trial_id").loc[ids, "pid"].to_numpy() if ids else np.array([])
            if len(set(p)) >= MIN_VIEWERS:
                groups[v] = (ids, p)
        vids = list(groups)
        if len(vids) < 3:
            continue

        def arr(ids, f=None):
            if m == "eeg":
                return np.stack([S_by_fold[f][t] for t in ids])
            return np.stack([S[t] for t in ids]).astype(float)

        cache = {}
        for v, (ids, p) in groups.items():
            folds = [0, 1] if m == "eeg" else [None]
            for f in folds:
                cache[(v, f)] = arr(ids, f)
        for v, (ids, p) in groups.items():
            for k, t in enumerate(ids):
                f = eeg_use[t] if m == "eeg" else None
                X = cache[(v, f)]
                others = np.where(p != p[k])[0]
                ref = np.nanmean(X[rng.choice(others, size=min(K_REF, len(others)), replace=False)], axis=0)
                r = rowcorr(X[k], ref)
                isc = float(np.nansum(r)) if m == "eeg" else float(r)
                w = v
                while w == v:
                    w = vids[rng.integers(len(vids))]
                idw, pw = groups[w]
                Xw = cache[(w, f)]
                ow = np.where(pw != p[k])[0]
                refw = np.nanmean(Xw[rng.choice(ow, size=min(K_REF, len(ow)), replace=False)], axis=0)
                rn = rowcorr(X[k], refw)
                null = float(np.nansum(rn)) if m == "eeg" else float(rn)
                rows.append((t, m, isc, null))
    return pd.DataFrame(rows, columns=["trial_id", "modality", "isc", "isc_null"])


# ======================================================================
# Statistics
# ======================================================================
def boot_ci(values, stat=np.mean, n=N_BOOT, seed=0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cluster_boot_r(df, x, y, group="pid", n=N_BOOT, seed=0):
    """Bootstrap CI of a correlation, resampling whole participants."""
    d = df[[group, x, y]].dropna()
    if len(d) < 30:
        return np.nan, np.nan, np.nan
    r0 = float(np.corrcoef(d[x], d[y])[0, 1])
    gs = d[group].unique()
    idx = {g: np.where(d[group].to_numpy() == g)[0] for g in gs}
    rng = np.random.default_rng(seed)
    xs, ys = d[x].to_numpy(), d[y].to_numpy()
    bs = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(gs, size=len(gs), replace=True)])
        if xs[pick].std() > 0 and ys[pick].std() > 0:
            bs.append(np.corrcoef(xs[pick], ys[pick])[0, 1])
    return r0, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def spearman_ci(a, b, n=N_BOOT, seed=0):
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 10:
        return np.nan, np.nan, np.nan
    rho = float(d.corr(method="spearman").iloc[0, 1])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        bs.append(s.corr(method="spearman").iloc[0, 1])
    return rho, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def ridge_cv(df, feats, target, k=5, alpha=10.0, seed=0):
    """k-fold ridge regression cross-validated over participant groups; returns the within-participant correlation of each test participant (Fisher-z averaged, back-transformed to r) with its CI."""
    d = df[["pid", target] + feats].dropna()
    if len(d) < 100 or len(feats) == 0:
        return np.nan, np.nan, np.nan, 0
    pids = d.pid.unique()
    rng = np.random.default_rng(seed)
    fold = {p: i % k for i, p in enumerate(rng.permutation(pids))}
    pred = np.full(len(d), np.nan)
    X, y, f = d[feats].to_numpy(float), d[target].to_numpy(float), d.pid.map(fold).to_numpy()
    for i in range(k):
        tr, te = f != i, f == i
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = Xtr.T @ Xtr + alpha * np.eye(X.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (y[tr] - y[tr].mean()))
        pred[te] = Xte @ w + y[tr].mean()
    d = d.assign(pred=pred)
    zs = []
    for p, g in d.groupby("pid"):
        if len(g) >= 6 and g.pred.std() > 0 and g[target].std() > 0:
            zs.append(np.arctanh(np.clip(np.corrcoef(g.pred, g[target])[0, 1], -0.999, 0.999)))
    if len(zs) < 10:
        return np.nan, np.nan, np.nan, len(zs)
    lo, hi = boot_ci(zs)
    return float(np.tanh(np.mean(zs))), float(np.tanh(lo)), float(np.tanh(hi)), len(zs)


# ======================================================================
# Main program
# ======================================================================
def main():
    sys.stdout = Tee(OUT_TXT)
    t0 = time.time()
    print(f"Data root: {ROOT}")
    for need in ["bdf_loader.py", "trials.csv"]:
        if not os.path.exists(os.path.join(HERE, need)):
            print(f"{need} not found; put it in the script folder.")
            return
    full = pd.read_csv(os.path.join(HERE, "trials.csv"))
    full = full[(full.usable == True)].copy()
    T = full[(full.pre_in_segment == "full") & full.pre_file.notna()].copy()
    T["trial_id"] = np.arange(len(T))
    rng = np.random.default_rng(SEED)
    allp = np.array(sorted(T.pid.unique()))
    chosen = allp if N_PART <= 0 else rng.choice(allp, size=min(N_PART, len(allp)), replace=False)
    T = T[T.pid.isin(set(chosen))].copy()
    print(f"Participants {T.pid.nunique()}, trials {len(T):,}, clips {T.video.nunique()}; reference group fixed at {K_REF} viewers")

    key = hashlib.md5(json.dumps([sorted(map(str, chosen)), FS_EEG, FS_SLOW, FS_HR, FS_BLINK, WIN, 3]).encode()).hexdigest()
    cached = None
    if os.path.exists(OUT_CACHE):
        try:
            with open(OUT_CACHE, "rb") as fh:
                cached = pickle.load(fh)
            if cached.get("key") != key:
                cached = None
        except Exception:
            cached = None
    if cached:
        print("Using signal cache isc_main_cache.pkl (delete it to re-read the recordings)")
        trial_data, infos = cached["trial_data"], cached["infos"]
    else:
        jobs = []
        for (pid, day), g in T.groupby(["pid", "day"]):
            pre = os.path.join(ROOT, "PREPROCESSED", pid, g.pre_file.iloc[0])
            cur = os.path.join(ROOT, "CURATED", pid, g.file.iloc[0]) if isinstance(g.file.iloc[0], str) else None
            trials = list(zip(g.trial_id, g.pre_seg_onset_s,
                              g.seg_onset_s.where(g.in_segment == "full", np.nan)))
            jobs.append((pid, day, pre, cur, trials))
        print(f"Reading {len(jobs)} session days (a preprocessed and a raw file each), {N_WORKERS} at a time...")
        trial_data, infos, done = {}, [], 0
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(process_session, j) for j in jobs]
            for fu in as_completed(futs):
                out, info = fu.result()
                trial_data.update(out)
                infos.append(info)
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(f"  done {done}/{len(jobs)} ({time.time() - t0:.0f} s)")
        try:
            with open(OUT_CACHE, "wb") as fh:
                pickle.dump({"key": key, "trial_data": trial_data, "infos": infos}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"Saving the cache failed (results are unaffected): {e}")

    # ---------------- data overview ----------------
    section("0. Data overview")
    I = pd.DataFrame(infos)
    errs = I[I.error.notna()] if "error" in I else I.iloc[0:0]
    if len(errs):
        print(f"Session days that failed to load: {len(errs)}, e.g. {errs.error.head(3).tolist()}")
    if "fs" in I:
        print("Sampling rates:", dict(Counter(I.fs.dropna().round(3))))
    if "n_eeg" in I:
        print("Number of EEG channels:", dict(Counter(I.n_eeg.dropna().astype(int))))
    if "has_eog" in I:
        print(f"Session days with EOG (raw data): {int(I.has_eog.fillna(False).sum())}/{len(I)}")
    if "hr_quality" in I:
        print(f"Valid fraction of heart-rate detection: median {I.hr_quality.median():.0%}")
    if "blink_rate" in I:
        print(f"Blinks per minute: median {I.blink_rate.median():.1f} (typically 10-20 per minute; a sanity check for the detection)")
    series = {m: {} for m in MODS if m != "eeg"}
    eeg = {}
    mags = []
    for tid, d in trial_data.items():
        for m in series:
            if m in d:
                series[m][tid] = d[m]
        if "eeg" in d:
            eeg[tid] = d["eeg"]
        mags.append({"trial_id": tid, **d.get("mag", {})})
    print("Trials available per signal: " + ", ".join(f"{NAMES[m]} {len(series.get(m, eeg if m == 'eeg' else {})):,}" for m in MODS))

    # ---------------- ISC ----------------
    print("\nComputing EEG CorrCA components...")
    proj, use = eeg_components(T, eeg)
    print("Computing ISC...")
    R = isc_table(T, series, np.random.default_rng(SEED + 1), proj, use)
    if R.empty:
        print(f"Not enough viewers to compute ISC (each clip needs at least {MIN_VIEWERS}); increase the number of participants.")
        return
    R = R.merge(T[["trial_id", "pid", "day", "video", "cohort", "rating_arousal", "rating_valence"]], on="trial_id")
    mods_ok = [m for m in MODS if m in set(R.modality)]

    section("1. Does each signal synchronise? (matched vs mismatched clip; averaged per clip, 95% CI in brackets)")
    print("Note: EEG is the summed ISC of 3 CorrCA components; the others are single-signal ISCs. Only a difference > 0 indicates clip-specific synchrony.")
    sync = {}
    for m in mods_ok:
        pv = R[R.modality == m].groupby("video")[["isc", "isc_null"]].mean()
        diff = pv.isc - pv.isc_null
        lo, hi = boot_ci(diff.values)
        sync[m] = dict(match=pv.isc.mean(), null=pv.isc_null.mean(), diff=diff.mean(), lo=lo, hi=hi, n=len(pv))
        print(f"  {NAMES[m]:11s}: matched {pv.isc.mean():.3f}, mismatched {pv.isc_null.mean():.3f}, difference {diff.mean():.3f} "
              f"[{lo:.3f}, {hi:.3f}] ({len(pv)} clips)")

    section("2. Reliability of clip-level ISC (viewers split randomly into halves, projected to all viewers)")
    rel = {}
    rng2 = np.random.default_rng(SEED + 2)
    for m in mods_ok:
        d = R[R.modality == m]
        rs = []
        for _ in range(50):
            ps = d.pid.unique()
            half = set(rng2.choice(ps, size=len(ps) // 2, replace=False))
            a = d[d.pid.isin(half)].groupby("video").isc.mean()
            b = d[~d.pid.isin(half)].groupby("video").isc.mean()
            j = pd.concat([a, b], axis=1).dropna()
            if len(j) > 5:
                rs.append(j.corr(method="spearman").iloc[0, 1])
        if rs:
            r = float(np.nanmean(rs))
            rel[m] = 2 * r / (1 + r) if r > -1 else np.nan
            print(f"  {NAMES[m]:11s}: split-half rho = {r:.2f}, projected to all viewers ~ {rel[m]:.2f}")

    section("3. H1 clip level: do clips with higher mean ISC have higher mean arousal? (control: valence)")
    vm = full.groupby("video")[["rating_arousal", "rating_valence"]].mean()
    h1 = {}
    print("Note: 'ISC' includes the common response at the start of every clip; 'clip-specific' is ISC minus the mismatched control, keeping only the synchrony unique to that clip.")
    for m in mods_ok:
        d = R[R.modality == m].assign(spec=lambda x: x.isc - x.isc_null)
        pv = d.groupby("video")[["isc", "spec"]].mean().join(vm, how="inner")
        ra = spearman_ci(pv.isc, pv.rating_arousal, seed=3)
        rs = spearman_ci(pv.spec, pv.rating_arousal, seed=5)
        rv = spearman_ci(pv.isc, pv.rating_valence, seed=4)
        h1[m] = dict(arousal=ra, specific=rs, valence=rv, n=len(pv), data=pv)
        print(f"  {NAMES[m]:11s}: with arousal rho = {ra[0]:.2f} [{ra[1]:.2f}, {ra[2]:.2f}]; clip-specific part rho = {rs[0]:.2f} "
              f"[{rs[1]:.2f}, {rs[2]:.2f}]; with valence rho = {rv[0]:.2f} [{rv[1]:.2f}, {rv[2]:.2f}] ({len(pv)} clips)")

    section("4. H2 individual level: within the same clip and person, do trials with higher ISC have arousal further above that of others?")
    # arousal deviation: own rating - mean of the other participants for the same clip (computed from all labelled trials)
    def lopo(df, col):
        s_ = full.groupby("video")[col].agg(["sum", "count"])
        o_ = full.groupby(["pid", "video"])[col].agg(["sum", "count"])
        mi = pd.MultiIndex.from_arrays([df.pid.to_numpy(), df.video.to_numpy()])
        tot = df.video.map(s_["sum"]).to_numpy() - o_["sum"].reindex(mi).to_numpy()
        cnt = df.video.map(s_["count"]).to_numpy() - o_["count"].reindex(mi).to_numpy()
        with np.errstate(all="ignore"):
            return df[col].to_numpy() - np.where(cnt > 0, tot / cnt, np.nan)
    W = R.pivot_table(index="trial_id", columns="modality", values="isc")
    W = W.join(T.set_index("trial_id")[["pid", "video", "rating_arousal", "rating_valence"]], how="inner").reset_index()
    W["aro_dev"] = lopo(W, "rating_arousal")
    W["val_dev"] = lopo(W, "rating_valence")
    for m in mods_ok:
        W[m + "_c"] = W[m] - W.groupby("video")[m].transform("mean")          # remove clip differences
        W[m + "_cc"] = W[m + "_c"] - W.groupby("pid")[m + "_c"].transform("mean")  # then remove individual differences
    for y in ["aro_dev", "val_dev"]:
        W[y + "_cc"] = W[y] - W.groupby("pid")[y].transform("mean")
    print("Reference: earlier, the consistency of arousal deviations when the same person rewatched the same clip was about 0.34, so the ceiling for r here is about 0.5-0.6; "
          "an r of about 0.05-0.10 with a CI excluding 0 would still be a meaningful finding.")
    h2 = {}
    for m in mods_ok:
        ra = cluster_boot_r(W, m + "_cc", "aro_dev_cc", seed=5)
        rv = cluster_boot_r(W, m + "_cc", "val_dev_cc", seed=6)
        h2[m] = dict(arousal=ra, valence=rv)
        print(f"  {NAMES[m]:11s}: with arousal deviation r = {ra[0]:.3f} [{ra[1]:.3f}, {ra[2]:.3f}]; "
              f"with valence deviation r = {rv[0]:.3f} [{rv[1]:.3f}, {rv[2]:.3f}]")

    section("5. Control: response-magnitude features vs arousal deviation (clip and individual differences removed in the same way)")
    M = pd.DataFrame(mags).set_index("trial_id")
    W = W.join(M, on="trial_id")
    magc = []
    for f in MAG:
        if f not in W or W[f].notna().sum() < 100:
            continue
        W[f + "_c"] = W[f] - W.groupby("video")[f].transform("mean")
        W[f + "_cc"] = W[f + "_c"] - W.groupby("pid")[f + "_c"].transform("mean")
        r = cluster_boot_r(W, f + "_cc", "aro_dev_cc", seed=7)
        magc.append((f, r))
        print(f"  {MAG[f]:7s}: r = {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")

    section("6. Cross-validated prediction of arousal deviation (5 participant folds; metric: within-participant correlation in test participants, averaged)")
    sync_f = [m + "_c" for m in mods_ok]
    mag_f = [f + "_c" for f, _ in magc]
    pred = {}
    for name, feats in [("synchrony features", sync_f), ("magnitude features", mag_f), ("both combined", sync_f + mag_f)]:
        r, lo, hi, n = ridge_cv(W, feats, "aro_dev")
        pred[name] = (r, lo, hi, n)
        print(f"  {name}: r = {r:.3f} [{lo:.3f}, {hi:.3f}] ({n} test participants)")

    section("7. Do the ISCs of different signals rise and fall together? (same trial, correlations after removing clip means)")
    cm = W[[m + "_c" for m in mods_ok]].corr()
    cm.index = cm.columns = [NAMES[m] for m in mods_ok]
    print(cm.round(2).to_string())

    # ---------------- feasibility verdict ----------------
    section("8. Feasibility verdict")
    n_sync = sum(1 for m, s in sync.items() if m != "resp" and s["lo"] > 0)
    resp_ok = "resp" not in sync or (sync["resp"]["lo"] <= 0 or sync["resp"]["diff"] < 0.25 * max(
        [s["diff"] for k, s in sync.items() if k != "resp"] + [1e-9]))
    best_rel = max([v for v in rel.values() if np.isfinite(v)] + [np.nan])
    h1_hits = [m for m, v in h1.items() if m != "resp" and np.isfinite(v["arousal"][1]) and
               (v["arousal"][1] > 0 or v["arousal"][2] < 0)]
    h2_hits = [m for m, v in h2.items() if m != "resp" and np.isfinite(v["arousal"][1]) and
               (v["arousal"][1] > 0 or v["arousal"][2] < 0)]
    pr = pred.get("synchrony features", (np.nan,) * 4)
    checks = [
        ("At least 3 signals show clip-specific synchrony (difference CI > 0)", n_sync >= 3, f"{n_sync} signals"),
        ("Respiration (negative control) essentially does not synchronise", resp_ok, ""),
        ("At least 1 signal has a stable enough clip-level ISC (reliability >= 0.5)", np.isfinite(best_rel) and best_rel >= 0.5, f"highest {best_rel:.2f}"),
        ("H1: the clip ISC of at least 1 signal correlates with mean arousal (CI excludes 0)", len(h1_hits) > 0,
         ", ".join(NAMES[m] for m in h1_hits) or "none"),
        ("H2: the individual ISC of at least 1 signal correlates with arousal deviation (CI excludes 0)", len(h2_hits) > 0,
         ", ".join(NAMES[m] for m in h2_hits) or "none"),
        ("Synchrony features predict arousal deviation in new participants (CI > 0)", np.isfinite(pr[1]) and pr[1] > 0, f"r = {pr[0]:.3f}"),
    ]
    for text, ok, note in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}" + (f" ({note})" if note else ""))
    base_ok = checks[0][1] and checks[2][1]
    if base_ok and checks[3][1]:
        verdict = "Project feasible: the synchrony signals are reliable and relate to arousal at the clip level, so they can be the main result; individual-level results can be reported as they are, positive or negative."
    elif base_ok:
        verdict = ("Project partly feasible: the synchrony signals themselves are reliable, but their relation to arousal is not clear in this sample. "
                   "Re-run with all participants (a larger sample gives narrower CIs); if it is still not significant, "
                   "'synchrony reflects attention rather than arousal' can be written up as a well-supported negative result.")
    else:
        verdict = "Basic requirements not met: the synchrony signals themselves are not stable enough. Check signal quality and preprocessing before deciding whether to continue."
    print(f"\n  Conclusion: {verdict}")
    print("  Note: this is a pilot using only part of the participants; the criteria are heuristic, and the formal analysis must pre-specify its primary tests.")

    keep_cols = ["trial_id", "pid", "video", "aro_dev", "val_dev"] + mods_ok + [f for f in MAG if f in W]
    W[[c for c in keep_cols if c in W]].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    try:
        make_figure(sync, rel, h1, h2, magc, pred, mods_ok)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Trial-level results (keep local): {OUT_CSV}")
    print(f"Total time {time.time() - t0:.0f} s. Summary saved to: {OUT_TXT}")


def make_figure(sync, rel, h1, h2, magc, pred, mods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a = ax[0, 0]
    x = np.arange(len(mods))
    d = [sync[m]["diff"] for m in mods]
    err = np.array([[sync[m]["diff"] - sync[m]["lo"], sync[m]["hi"] - sync[m]["diff"]] for m in mods]).T
    a.bar(x, d, yerr=err, color=["tab:gray" if m == "resp" else "tab:blue" for m in mods], capsize=3)
    a.axhline(0, c="k", lw=0.6)
    a.set_xticks(x, [EN[m] for m in mods])
    a.set_ylabel("ISC: matched − mismatched video (95% CI)")
    a.set_title("1. Video-specific synchrony by signal (grey = negative control)")
    a = ax[0, 1]
    a.bar(x, [rel.get(m, np.nan) for m in mods], color="tab:green")
    a.axhline(0.5, c="k", lw=0.6, ls="--")
    a.set_xticks(x, [EN[m] for m in mods])
    a.set_ylabel("split-half reliability of video ISC (Spearman–Brown)")
    a.set_title("2. How stable is each video's synchrony score?")
    a = ax[1, 0]
    best = max([m for m in mods if m != "resp"], key=lambda m: abs(h1[m]["arousal"][0]) if np.isfinite(h1[m]["arousal"][0]) else -1)
    pv = h1[best]["data"]
    a.scatter(pv.isc, pv.rating_arousal, s=14, alpha=0.7)
    ra = h1[best]["arousal"]
    a.set_xlabel(f"mean {EN[best]} ISC of the video")
    a.set_ylabel("mean arousal rating of the video")
    a.set_title(f"3. H1 video level ({EN[best]}): rho = {ra[0]:.2f} [{ra[1]:.2f}, {ra[2]:.2f}]")
    a = ax[1, 1]
    labs, vals, los, his, cols = [], [], [], [], []
    for m in mods:
        r = h2[m]["arousal"]
        labs.append(f"sync: {EN[m]}"); vals.append(r[0]); los.append(r[1]); his.append(r[2]); cols.append("tab:blue")
    en_mag = {"theta": "theta power", "alpha": "alpha power", "beta": "beta power", "blinks": "blink count",
              "heog_sd": "eye-movement size", "hr_change": "HR change", "scr": "SCR amplitude", "resp_sd": "resp size"}
    for f, r in magc:
        labs.append(f"magnitude: {en_mag.get(f, f)}"); vals.append(r[0]); los.append(r[1]); his.append(r[2]); cols.append("tab:orange")
    en_pred = {"synchrony features": "CV model: synchrony", "magnitude features": "CV model: magnitude", "both combined": "CV model: both"}
    for k, (r, lo, hi, n) in pred.items():
        labs.append(en_pred[k]); vals.append(r); los.append(lo); his.append(hi); cols.append("tab:red")
    y = np.arange(len(labs))[::-1]
    for yi, v, lo, hi, c in zip(y, vals, los, his, cols):
        a.plot([lo, hi], [yi, yi], c=c, lw=2)
        a.plot(v, yi, "o", c=c)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, labs, fontsize=8)
    a.set_xlabel("correlation with arousal deviation (95% CI)")
    a.set_title("4. H2 individual level: synchrony vs magnitude features")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
