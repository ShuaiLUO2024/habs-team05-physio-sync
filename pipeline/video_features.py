# -*- coding: utf-8 -*-
"""
Step 7: audiovisual features of the videos + presentation-length check

A. Presentation-length check
    Every video event in the metadata lasts 10 s, but the video files are 10-30 s or longer.
    This checks whether, after a long video, the next event started before the file could have finished playing.
    If so, only the first 10 s were shown (and the 10-s analysis window matches what viewers saw).
B. Audiovisual features (per clip, for the first 10 s and for the full clip)
    luminance (mean, change over time), motion energy (frame differences), optical flow (overall and horizontal),
    cut rate, colourfulness, saturation, edge density (visual complexity), audio loudness (if there is a soundtrack)
    20-Hz time courses are also saved for the stimulus-driven analyses of step 8.

Requires: pip install opencv-python imageio-ffmpeg
      trials.csv (from step 2) in the same folder
Outputs: video_features.csv, video_check_summary.txt, video_features_figure.png (shareable)
      video_timeseries.npz (time courses; keep local)
Usage: python video_features.py
"""
import os
import sys
import time
import subprocess
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\multimodal-eeg-emotion"
HERE = os.path.dirname(os.path.abspath(__file__))
N_WORKERS = int(os.environ.get("ISC_WORKERS", 8))
FS = 20                 # sampling rate of the time courses
W, H = 160, 90          # analysis frame size (downscaled; enough to describe the whole picture)
WIN = 10.0              # window used by the synchrony analyses
OUT_CSV = os.path.join(HERE, "video_features.csv")
OUT_NPZ = os.path.join(HERE, "video_timeseries.npz")
OUT_TXT = os.path.join(HERE, "video_check_summary.txt")
OUT_PNG = os.path.join(HERE, "video_features_figure.png")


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


def section(t):
    print("\n" + "=" * 74 + "\n" + t + "\n" + "=" * 74)


# ======================================================================
# Single video (worker process)
# ======================================================================
def colorfulness(bgr):
    b, g, r = [bgr[..., i].astype(float) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def audio_rms(path, dur):
    """Decode the soundtrack with ffmpeg to 8 kHz mono and return 20-Hz loudness (dB); None if there is no audio."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = "ffmpeg"
    try:
        p = subprocess.run([exe, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                           capture_output=True, timeout=120)
        a = np.frombuffer(p.stdout, dtype=np.int16).astype(float) / 32768.0
    except Exception:
        return None
    if len(a) < 8000 * 0.5:
        return None
    hop = 8000 // FS
    n = len(a) // hop
    rms = np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-6)


def process_video(args):
    name, path = args
    import cv2
    out = {"video": name, "error": None}
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            out["error"] = "cannot open video"
            return out, None
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        step = max(1, int(round(fps / FS)))
        lum, sat, col, edge, mot = [], [], [], [], []
        flow_mag, flow_x, hist_d = [], [], []
        prev_g, prev_h, i = None, None, 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
                h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
                hg = cv2.calcHist([g], [0], None, [32], [0, 256]).ravel()
                h = np.concatenate([h / (h.sum() + 1e-9), hg / (hg.sum() + 1e-9)]).astype(np.float32)
                lum.append(float(g.mean()))
                sat.append(float(hsv[..., 1].mean()))
                col.append(colorfulness(fr))
                edge.append(float((cv2.Canny(g, 60, 150) > 0).mean()))
                if prev_g is None:
                    mot.append(np.nan); flow_mag.append(np.nan); flow_x.append(np.nan); hist_d.append(np.nan)
                else:
                    mot.append(float(np.abs(g.astype(float) - prev_g.astype(float)).mean()))
                    f = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 2, 9, 2, 5, 1.1, 0)
                    flow_mag.append(float(np.hypot(f[..., 0], f[..., 1]).mean()))
                    flow_x.append(float(np.mean(f[..., 0])))           # overall horizontal motion (signed)
                    hist_d.append(float(0.5 * np.abs(prev_h - h).sum()))   # 0 = identical, 1 = completely different
                prev_g, prev_h = g, h
            i += 1
        cap.release()
        n = len(lum)
        if n < FS:
            out["error"] = "too few frames"
            return out, None
        dur = n / FS
        S = {k: np.array(v, dtype=np.float32) for k, v in
             dict(lum=lum, sat=sat, col=col, edge=edge, mot=mot, flow=flow_mag, flow_x=flow_x, histd=hist_d).items()}
        a = audio_rms(path, dur)
        if a is not None:
            m = min(len(a), n)
            S["audio"] = np.full(n, np.nan, np.float32)
            S["audio"][:m] = a[:m]
        # cuts: clear peaks in histogram change + luminance jumps, at least 0.5 s apart
        hd = np.nan_to_num(S["histd"])
        thr = max(0.35, np.median(hd) + 6 * (np.median(np.abs(hd - np.median(hd))) * 1.4826 + 1e-6))
        cuts, last = [], -99
        for k in np.where(hd > thr)[0]:
            if k - last >= FS // 2:
                cuts.append(k / FS)
                last = k
        out.update(fps=fps, n_frames_read=i, dur_read_s=i / fps, has_audio=a is not None)
        for tag, lo, hi in [("10s", 0, int(WIN * FS)), ("full", 0, n)]:
            sl = slice(lo, min(hi, n))
            out[f"lum_mean_{tag}"] = float(np.nanmean(S["lum"][sl]))
            out[f"lum_change_{tag}"] = float(np.nanmean(np.abs(np.diff(S["lum"][sl]))) * FS)
            out[f"lum_sd_{tag}"] = float(np.nanstd(S["lum"][sl]))
            out[f"motion_{tag}"] = float(np.nanmean(S["mot"][sl]))
            out[f"flow_{tag}"] = float(np.nanmean(S["flow"][sl]))
            out[f"flow_x_abs_{tag}"] = float(np.nanmean(np.abs(S["flow_x"][sl])))
            out[f"motion_var_{tag}"] = float(np.nanstd(S["mot"][sl]))
            out[f"cuts_per_10s_{tag}"] = float(sum(lo / FS <= c < (sl.stop / FS) for c in cuts) / (len(S["lum"][sl]) / FS) * 10)
            out[f"colorfulness_{tag}"] = float(np.nanmean(S["col"][sl]))
            out[f"saturation_{tag}"] = float(np.nanmean(S["sat"][sl]))
            out[f"edge_density_{tag}"] = float(np.nanmean(S["edge"][sl]))
            if "audio" in S:
                au = S["audio"][sl]
                out[f"audio_db_{tag}"] = float(np.nanmean(au))
                out[f"audio_change_{tag}"] = float(np.nanmean(np.abs(np.diff(au))) * FS)
        S["cuts"] = np.array(cuts, np.float32)
        return out, S
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out, None


# ======================================================================
def presentation_check(V):
    """Gap after long videos: if a video was played in full, the next event can start only after (duration - 10 s)."""
    p = os.path.join(HERE, "trials.csv")
    if not os.path.exists(p):
        print("trials.csv not found; skipping the presentation-length check.")
        return None
    T = pd.read_csv(p, low_memory=False)
    if "gap_after_s" not in T or "dur_s" not in T:
        print("trials.csv has no gap_after_s / dur_s; skipping the presentation-length check.")
        return None
    T = T[T.gap_after_s.notna() & T.video.notna()]
    T = T.merge(V[["video", "duration_s"]], on="video", how="inner")
    T["needed"] = T.duration_s - T.dur_s          # minimum time needed before the next event if played in full
    T["cut"] = T.gap_after_s < T.needed - 0.5
    print(f"Checkable trials {len(T):,} (event durations: {T.dur_s.round(2).value_counts().head(3).to_dict()})")
    for lo, hi in [(10, 13), (13, 16), (16, 20), (20, 40)]:
        d = T[(T.duration_s >= lo) & (T.duration_s < hi)]
        if len(d):
            print(f"  video files {lo}-{hi} s ({d.video.nunique()} clips, {len(d):,} trials): "
                  f"next event started before the file ended in {d.cut.mean():.0%}; "
                  f"median gap from event end to next event {d.gap_after_s.median():.1f} s")
    long_ = T[T.duration_s >= 16]
    verdict = None
    if len(long_) > 50:
        if long_.cut.mean() > 0.5:
            verdict = "cut"
            print("\n  Conclusion: the gap after long videos is often shorter than the remaining duration, so probably only the first 10 s of each video were shown. "
                  "The 10-s analysis window matches what participants saw; video features use the first 10 s.")
        elif long_.cut.mean() < 0.05:
            verdict = "full"
            print("\n  Conclusion: the gap almost always fits the whole video, so videos may have been played in full and the 10 s in the metadata is a fixed event length. "
                  "The 10-s window then covers only the start of each video; consider a full-length synchrony analysis.")
        else:
            verdict = "mixed"
            print("\n  Conclusion: mixed evidence; check the duration_source field in the metadata or ask HABS.")
    return verdict


def main():
    sys.stdout = Tee(OUT_TXT)
    t0 = time.time()
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("OpenCV is not installed. Run first: pip install opencv-python imageio-ffmpeg")
        return
    vdir = os.path.join(ROOT, "videos")
    V = pd.read_csv(os.path.join(vdir, "videos.csv"))
    print(f"videos.csv: {len(V)} clips, {V.category.nunique()} topics; "
          f"duration {V.duration_s.min():.1f}-{V.duration_s.max():.1f} s (median {V.duration_s.median():.1f}); "
          f"resolution {V.width.mode()[0]}x{V.height.mode()[0]}, {V.fps.mode()[0]:.0f} fps")

    p = os.path.join(HERE, "trials.csv")
    if os.path.exists(p):
        tv = set(pd.read_csv(p, usecols=["video"]).video.dropna())
        print(f"Clips in the trial table: {len(tv)}; found in videos.csv: {len(tv & set(V.video))}; "
              f"missing: {sorted(tv - set(V.video))[:10]}; only in videos.csv: {sorted(set(V.video) - tv)[:10]}")

    section("A. Presentation-length check")
    presentation_check(V)

    section("B. Extracting audiovisual features")
    jobs = [(r.video, os.path.join(ROOT, *str(r.path).replace("\\", "/").split("/"))) for r in V.itertuples()]
    missing = [j for j in jobs if not os.path.exists(j[1])]
    if missing:
        print(f"Video files not found: {len(missing)}, e.g. {missing[:3]}")
    jobs = [j for j in jobs if os.path.exists(j[1])]
    print(f"Processing {len(jobs)} videos, {N_WORKERS} at a time...")
    rows, ts, done = [], {}, 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for fu in as_completed([ex.submit(process_video, j) for j in jobs]):
            r, S = fu.result()
            rows.append(r)
            if S is not None:
                for k, v in S.items():
                    ts[f"{r['video']}|{k}"] = v
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  done {done}/{len(jobs)} ({time.time() - t0:.0f} s)")
    F = pd.DataFrame(rows).merge(V, on="video", how="left")
    errs = F[F.error.notna()]
    if len(errs):
        print(f"Failed: {len(errs)}: {errs[['video', 'error']].head().values.tolist()}")
    F.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT_NPZ, **ts)
    ok = F[F.error.isna()]
    print(f"\nSucceeded: {len(ok)}; with a soundtrack: {int(ok.has_audio.fillna(False).sum())}")
    print("Difference between read duration and videos.csv (s):", (ok.dur_read_s - ok.duration_s).describe().round(2).to_dict())

    section("C. Feature overview (first 10 s)")
    feats = [c for c in ok.columns if c.endswith("_10s")]
    print(ok[feats].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
    print("\nSpearman correlation with clip mean arousal (mean_arousal in videos.csv, all viewers):")
    for c in feats:
        d = ok[[c, "mean_arousal", "mean_valence"]].dropna()
        if len(d) > 10:
            print(f"  {c:24s} arousal rho = {d[c].corr(d.mean_arousal, method='spearman'):+.2f}, "
                  f"valence rho = {d[c].corr(d.mean_valence, method='spearman'):+.2f}")
    try:
        make_figure(ok, feats)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Feature table: {OUT_CSV}\nTime courses (keep local): {OUT_NPZ}\nTotal time {time.time() - t0:.0f} s")


def make_figure(F, feats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [f for f in ["motion_10s", "flow_10s", "cuts_per_10s_10s", "lum_change_10s",
                        "lum_mean_10s", "colorfulness_10s", "edge_density_10s", "audio_db_10s"] if f in F]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for a, f in zip(ax.ravel(), show):
        a.scatter(F[f], F.mean_arousal, s=10, alpha=0.7)
        rho = F[[f, "mean_arousal"]].corr(method="spearman").iloc[0, 1]
        a.set_xlabel(f.replace("_10s", " (first 10 s)"))
        a.set_ylabel("mean arousal")
        a.set_title(f"rho = {rho:.2f}")
    fig.suptitle("Visual / audio features of each clip vs mean arousal")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=100)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
