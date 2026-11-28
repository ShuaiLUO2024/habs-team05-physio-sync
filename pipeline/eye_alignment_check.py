# -*- coding: utf-8 -*-
"""
Step 3: check whether the eye-tracking data are aligned in time with the EEG

Principle: horizontal eye movements produce potential changes between the lateral frontal electrodes F7 and F8
      (the electro-oculogram, EOG). EOG and EEG share one amplifier, so their timing is reliable; the eye tracker is
      a separate device. If its timing is correct, horizontal gaze movements must coincide with EOG changes.
Method: in sliding windows within each recording, find the time shift at which the two agree best.
      Shifts stable around 0 = good alignment; non-zero or drifting shifts = misaligned eye-tracking data.
      Both the CURATED and PREPROCESSED versions of the eye-tracking data are checked.

Requires: trials.csv and bdf_loader.py in the same folder
Outputs: eye_alignment_summary.txt, eye_alignment_figure.png (shareable)
      eye_alignment_windows.csv (per-window results, keep local)
"""
import os
import sys
import io
import json
import time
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
N_REC = int(os.environ.get("EYE_N_REC", 40))          # number of recordings to check
N_WORKERS = int(os.environ.get("ISC_WORKERS", 8))
SEED = 0
FS = 100            # analysis sampling rate (Hz)
WIN = 20.0          # sliding window length (s)
STEP = 10.0         # window step (s)
MAXLAG = 30.0       # maximum time shift searched (s)
MIN_R = 0.3         # a window's best correlation must reach this to count as a reliable shift estimate

OUT_TXT = os.path.join(HERE, "eye_alignment_summary.txt")
OUT_PNG = os.path.join(HERE, "eye_alignment_figure.png")
OUT_CSV = os.path.join(HERE, "eye_alignment_windows.csv")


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


# ---------------- helpers ----------------
def bin_mean(x, fs_in, fs_out):
    """Average within time bins, ignoring NaN; works for any input sampling rate."""
    x = np.asarray(x, dtype=float)
    n_out = int(len(x) * fs_out / fs_in)
    idx = (np.arange(len(x)) * fs_out / fs_in).astype(np.int64)
    keep = (idx < n_out) & np.isfinite(x)
    s = np.bincount(idx[keep], weights=x[keep], minlength=n_out)
    c = np.bincount(idx[keep], minlength=n_out)
    with np.errstate(all="ignore"):
        return np.where(c > 0, s / c, np.nan)


def fill_short_gaps(y, max_gap):
    y = np.asarray(y, dtype=float).copy()
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return y
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[ok], y[ok])
    bad = ~ok
    edges = np.diff(np.concatenate([[0], bad.astype(int), [0]]))
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if e - s > max_gap or s == 0 or e == len(y):
            filled[s:e] = np.nan
    return filled


def band(y, lo=0.1, hi=3.0):
    """Band-pass a position signal at 0.1-3 Hz and standardise it; long gaps are set to 0.
    Positions rather than velocities: more robust to small timing jitter."""
    from scipy.signal import butter, sosfiltfilt
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 10 * FS:
        return np.zeros_like(y)
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[ok], y[ok])
    sos = butter(2, [lo / (FS / 2), hi / (FS / 2)], btype="band", output="sos")
    f = sosfiltfilt(sos, filled)
    med = np.median(f[ok])
    mad = np.median(np.abs(f[ok] - med)) * 1.4826 + 1e-12
    z = np.clip((f - med) / mad, -5, 5)
    return np.where(ok, z, 0.0)


def velocity(y, smooth=3):
    """Smooth, take the first difference (velocity), robust-standardise and clip extremes; NaN set to 0."""
    y = np.asarray(y, dtype=float)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        ok = np.isfinite(y)
        y0 = np.where(ok, y, 0.0)
        num = np.convolve(y0, k, mode="same")
        den = np.convolve(ok.astype(float), k, mode="same")
        with np.errstate(all="ignore"):
            y = np.where(den > 0.5, num / den, np.nan)
    v = np.diff(y, prepend=np.nan)
    ok = np.isfinite(v)
    if ok.sum() < 100:
        return np.zeros_like(v)
    med = np.median(v[ok])
    mad = np.median(np.abs(v[ok] - med)) * 1.4826 + 1e-12
    z = np.clip((v - med) / mad, -5, 5)
    return np.where(np.isfinite(z), z, 0.0)


def window_lags(g, e, fs):
    """g: gaze velocity; e: EOG velocity. Returns per window (centre time, shift, best correlation, zero-lag correlation).
    Shift d = EOG time - gaze time; the eye-tracking time offset = -d (positive = eye data later than reality)."""
    from scipy.signal import correlate
    W, S, L = int(WIN * fs), int(STEP * fs), int(MAXLAG * fs)
    rows = []
    n = min(len(g), len(e))
    for start in range(L, n - W - L, S):
        gw = g[start:start + W]
        if np.count_nonzero(gw) < 0.5 * W:
            continue
        ew = e[start - L:start + W + L]
        c = correlate(ew, gw, mode="valid", method="fft")
        e2 = np.concatenate([[0.0], np.cumsum(ew ** 2)])
        norm_e = np.sqrt(np.maximum(e2[W:W + 2 * L + 1] - e2[0:2 * L + 1], 1e-12))
        r = c / (np.sqrt(np.sum(gw ** 2)) * norm_e + 1e-12)
        k = int(np.argmax(r))
        rows.append(((start + W / 2) / fs, -(k - L) / fs, float(r[k]), float(r[L])))
    return rows


def gaze_info(bdf_path):
    """Read the nominal sampling rate, effective sampling rate and start of the eye stream from the record map."""
    rm_path = os.path.splitext(bdf_path)[0] + ".record_map"
    try:
        with open(rm_path, encoding="utf-8") as f:
            rm = json.load(f)
    except Exception:
        return {}
    for stream in (rm.get("stream_map") or {}).values():
        for spec in stream.values():
            corr = spec.get("correction", {}) if isinstance(spec, dict) else {}
            if str(corr.get("RecordType", "")).lower() == "oculometry":
                return {"nominal": corr.get("SamplingFrequency"), "effective": corr.get("EffectiveSamplingFrequency"),
                        "onset": corr.get("OnsetSeconds")}
    return {}


def load(path):
    sys.path.insert(0, HERE)
    with contextlib.redirect_stdout(io.StringIO()):
        from bdf_loader import load_bdf
        raw, df, ch = load_bdf(path)
    fs = float(raw.info["sfreq"])
    names = dict(zip(ch.map_name.fillna(ch.bdf_label).astype(str).str.lower(), ch.bdf_label))
    return df, fs, names, ch


def gaze_signal(df, fs, names, axis="x"):
    col = names.get(f"gaze_{axis}")
    if col is None or col not in df.columns:
        return None
    x = df[col].to_numpy().astype(float)
    x[(x <= 0) | (x > 5000)] = np.nan
    return fill_short_gaps(bin_mean(x, fs, FS), int(0.3 * FS))


def eog_signal(df, fs, names, pairs):
    for a, b in pairs:
        ca, cb = names.get(a.lower()), names.get(b.lower())
        if ca in df.columns and cb in df.columns:
            return bin_mean(df[ca].to_numpy().astype(float) - df[cb].to_numpy().astype(float), fs, FS), f"{a}-{b}"
    return None, None


# ---------------- worker: check one session day ----------------
def check_session(job):
    pid, day, f_cur, f_pre = job
    out = {"pid": pid, "day": day, "rows": [], "info": {}, "error": None}
    try:
        p_cur = os.path.join(ROOT, "CURATED", pid, f_cur)
        df, fs, names, ch = load(p_cur)
        out["info"]["fs"] = fs
        out["info"]["dur_min"] = len(df) / fs / 60
        out["info"]["cur"] = gaze_info(p_cur)
        heog, used = eog_signal(df, fs, names, [("F8", "F7"), ("FT8", "FT7"), ("AF8", "AF7")])
        veog, _ = eog_signal(df, fs, names, [("Fp1", "O1"), ("Fp2", "O2")])
        gx = gaze_signal(df, fs, names, "x")
        gy = gaze_signal(df, fs, names, "y")
        del df
        if heog is None or gx is None:
            out["error"] = "missing F7/F8 or eye-tracking channels"
            return out
        out["info"]["eog"] = used
        eh, ev = band(heog), band(veog) if veog is not None else None
        for t, d, r, r0 in window_lags(band(gx), eh, FS):
            out["rows"].append(("CURATED", "horizontal", t, d, r, r0))
        if gy is not None and ev is not None:
            for t, d, r, r0 in window_lags(band(gy), ev, FS):
                out["rows"].append(("CURATED", "vertical", t, d, r, r0))
        if isinstance(f_pre, str) and f_pre:
            p_pre = os.path.join(ROOT, "PREPROCESSED", pid, f_pre)
            if os.path.exists(p_pre):
                dfp, fsp, namesp, _ = load(p_pre)
                out["info"]["pre"] = gaze_info(p_pre)
                gxp = gaze_signal(dfp, fsp, namesp, "x")
                del dfp
                if gxp is not None:
                    for t, d, r, r0 in window_lags(band(gxp), eh, FS):
                        out["rows"].append(("PREPROCESSED", "horizontal", t, d, r, r0))
                    # compare the two versions of the eye-tracking data directly
                    for t, d, r, r0 in window_lags(band(gxp), band(gx), FS):
                        out["rows"].append(("PRE vs CUR", "horizontal", t, d, r, r0))
        return out
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out


def summarize_recording(w):
    """w: window table for one session day and one comparison (sorted by time).
    Zero-lag correlation r0: agreement between gaze and EOG without any time adjustment; the most robust measure.
    The best shift is trusted only in windows with a high enough correlation."""
    if len(w) < 3:
        return None
    n = len(w)
    k = max(1, n // 5)
    good = w[w.r >= MIN_R]
    out = dict(n_win=n, frac_aligned0=float((w.r0 >= MIN_R).mean()), r0_median=float(w.r0.median()),
               r_best=float(w.r.median()), r0_first=float(w.r0.iloc[:k].median()), r0_last=float(w.r0.iloc[-k:].median()),
               frac_good=len(good) / n)
    if len(good) >= 3:
        off = good.offset.to_numpy()
        t = good.t.to_numpy() / 60
        out.update(median_offset=float(np.median(off)), range_offset=float(np.ptp(off)),
                   max_abs=float(np.max(np.abs(off))),
                   slope_s_per_10min=float(np.polyfit(t, off, 1)[0] * 10) if np.ptp(t) > 0 else np.nan)
    else:
        out.update(median_offset=np.nan, range_offset=np.nan, max_abs=np.nan, slope_s_per_10min=np.nan)
    return out


def main():
    sys.stdout = Tee(OUT_TXT)
    t0 = time.time()
    print(f"Data root: {ROOT}")
    for need in ["bdf_loader.py", "trials.csv"]:
        if not os.path.exists(os.path.join(HERE, need)):
            print(f"{need} not found; put it in the script folder.")
            return
    T = pd.read_csv(os.path.join(HERE, "trials.csv"))
    S = T[T.has_event == True][["pid", "day", "file", "pre_file"]].drop_duplicates(["pid", "day"])
    S = S.sample(n=min(N_REC, len(S)), random_state=SEED)
    jobs = [tuple(x) for x in S.itertuples(index=False)]
    print(f"Checking emotion-video recordings of {len(jobs)} session days, {N_WORKERS} at a time...")
    print(f"Settings: analysis rate {FS} Hz, signals band-passed 0.1-3 Hz, window {WIN:.0f} s, step {STEP:.0f} s, search +/-{MAXLAG:.0f} s, "
          f"reliable windows need a best correlation >= {MIN_R}")

    results, done = [], 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(check_session, j) for j in jobs]
        for fu in as_completed(futs):
            results.append(fu.result())
            done += 1
            if done % 5 == 0 or done == len(jobs):
                print(f"  done {done}/{len(jobs)} ({time.time() - t0:.0f} s)")

    errs = [(r["pid"], r["day"], r["error"]) for r in results if r["error"]]
    if errs:
        print(f"\nSession days with errors: {len(errs)}, e.g. {errs[:5]}")
    rows = [(r["pid"], r["day"], *row) for r in results for row in r["rows"]]
    W = pd.DataFrame(rows, columns=["pid", "day", "version", "axis", "t", "offset", "r", "r0"])
    W.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("A. Recordings and eye-tracking streams")
    print("=" * 70)
    infos = [r["info"] for r in results if r["info"]]
    print("Main sampling rate:", dict(Counter(round(i.get("fs", 0), 3) for i in infos)))
    print("Recording length (min):", pd.Series([i.get("dur_min", np.nan) for i in infos]).describe().round(1).to_dict())
    for v in ["cur", "pre"]:
        g = [i.get(v, {}) for i in infos if i.get(v)]
        if not g:
            continue
        nom = Counter(str(x.get("nominal")) for x in g)
        eff = pd.Series([x.get("effective") for x in g], dtype=float)
        label = "raw CURATED" if v == "cur" else "PREPROCESSED"
        print(f"[{label}] nominal eye-tracking rate {dict(nom)}; "
              f"recordings with an effective rate in the record map {int(eff.notna().sum())}/{len(g)}; "
              f"effective rate {eff.describe().round(1).to_dict()}")
    miss = {}
    for r in results:
        c = r["info"].get("cur", {})
        if c.get("nominal") and c.get("effective"):
            miss[(r["pid"], r["day"])] = 1 - float(c["effective"]) / float(c["nominal"])
    if miss:
        print("Share of missing eye samples estimated from effective/nominal rate:", pd.Series(miss).describe().round(3).to_dict())

    print("\n" + "=" * 70)
    print("B. Time offset per recording (positive = eye-tracking data later than reality)")
    print("=" * 70)
    print("Reading: median offset ~ 0 with a small range = well aligned; non-zero offset or a large range = misaligned.")
    summ = []
    for (pid, day, ver, ax), w in W.groupby(["pid", "day", "version", "axis"]):
        s = summarize_recording(w.sort_values("t"))
        if s:
            summ.append(dict(pid=pid, day=day, version=ver, axis=ax, missing=miss.get((pid, day), np.nan), **s))
    Sm = pd.DataFrame(summ)
    if Sm.empty:
        print("No sufficiently reliable windows found (all best correlations below threshold).")
        return
    for (ver, ax), g in Sm.groupby(["version", "axis"]):
        print(f"\n[{ver} - {ax}] {len(g)} recordings")
        print(f"  correlation without any adjustment (zero lag): median {g.r0_median.median():.2f}; "
              f"after shifting to the best lag: median {g.r_best.median():.2f}")
        print(f"  share of windows with zero-lag correlation >= {MIN_R}: median over recordings {g.frac_aligned0.median():.0%}")
        cls = pd.cut(g.frac_aligned0, [-0.01, 0.2, 0.8, 1.0], labels=["severely misaligned (<20%)", "partly misaligned (20-80%)", "well aligned (>=80%)"])
        print(f"  recordings by class: {cls.value_counts().reindex(cls.cat.categories).to_dict()}")
        print(f"  zero-lag correlation at the start vs end of recordings (median): {g.r0_first.median():.2f} -> {g.r0_last.median():.2f}")
        gg = g.dropna(subset=["median_offset"])
        if len(gg):
            print(f"  offset estimated in reliable windows (s): median {gg.median_offset.median():.3f}; "
                  f"range within recordings: median {gg.range_offset.median():.2f}, max {gg.range_offset.max():.2f}; "
                  f"maximum absolute offset: median {gg.max_abs.median():.2f}")
    c = Sm[(Sm.version == "CURATED") & (Sm.axis == "horizontal")]
    if c.missing.notna().sum() >= 5:
        rho = c[["missing", "frac_aligned0"]].corr(method="spearman").iloc[0, 1]
        print(f"\nCorrelation between the share of missing eye samples and the share of aligned windows: rho = {rho:.2f} ({c.missing.notna().sum()} recordings, CURATED horizontal)")

    try:
        make_figure(W, Sm)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Per-window results (keep local): {OUT_CSV}")
    print(f"Total time {time.time() - t0:.0f} s. Summary saved to: {OUT_TXT}")


def make_figure(W, Sm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, ver in zip(axes[0], ["CURATED", "PREPROCESSED"]):
        sub = W[(W.version == ver) & (W.axis == "horizontal")]
        for i, k in enumerate(list(sub.groupby(["pid", "day"]).groups)[:10]):
            w = sub[(sub.pid == k[0]) & (sub.day == k[1])].sort_values("t")
            ax.plot(w.t / 60, w.r0, lw=1, label=f"rec {i + 1}")
        ax.axhline(MIN_R, color="k", lw=0.6, ls="--")
        ax.set_ylim(-0.3, 1.05)
        ax.set_xlabel("time in recording (min)")
        ax.set_ylabel("gaze–EOG correlation at zero lag")
        ax.set_title(f"{ver}: alignment over time (10 recordings)")
    ax = axes[1, 0]
    sub = W[(W.version == "CURATED") & (W.axis == "horizontal") & (W.r >= MIN_R)]
    for i, k in enumerate(list(sub.groupby(["pid", "day"]).groups)[:10]):
        w = sub[(sub.pid == k[0]) & (sub.day == k[1])].sort_values("t")
        ax.plot(w.t / 60, w.offset, "-o", ms=2, lw=1)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("time in recording (min)")
    ax.set_ylabel("estimated gaze offset (s)")
    ax.set_title("CURATED: best-lag offset in reliable windows")
    ax = axes[1, 1]
    c = Sm[(Sm.version == "CURATED") & (Sm.axis == "horizontal")]
    ax.scatter(c.missing * 100, c.frac_aligned0 * 100, s=18)
    ax.set_xlabel("missing eye samples (%) from record map")
    ax.set_ylabel("windows aligned at zero lag (%)")
    ax.set_title("alignment vs missing eye samples (CURATED)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
