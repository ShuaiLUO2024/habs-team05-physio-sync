# -*- coding: utf-8 -*-
"""
Step 8: does the synchrony-arousal association survive control for visual features? (exploratory follow-up)

Background: the confirmatory analysis found that more arousing clips produce more synchrony across viewers (H1).
      After controlling emotion category, the effects of horizontal eye movements and blinks weakened, so arousal
      could not be separated from category-specific content. With the video files we can now measure the content
      (motion, cuts, luminance, colour, complexity, sound) and control it as covariates.

Requires (same folder): trials.csv, video_features.csv (step 7),
                    isc_confirm_trials_explore.csv, isc_confirm_trials_confirm.csv (step 5)
Optional: isc_confirm_cache_explore.pkl, isc_confirm_cache_confirm.pkl (step 5 caches, used in part E)

Contents:
  A. Visual features vs clip arousal and valence
  B. Visual features vs clip synchrony of each signal (which features "drive" synchrony)
  C. How much the visual features explain (arousal, synchrony of each signal)
  D. Key test: synchrony ~ arousal controlling (a) visual features, (b) emotion category, (c) both;
      compared with the over-control expectation; residual permutation test (Freedman-Lane, 5000 permutations)
  E. Stimulus-response coupling: does each clip's group-mean response follow the feature time courses? (vs mismatched clips)
Everything runs on the pooled samples; the confirmation sample is listed separately as a check. Rank-based, consistent with Spearman.

Outputs: isc_visual_summary.txt, isc_visual_figure.png, isc_visual_results.csv (shareable)
Usage: python isc_visual.py
"""
import os
import sys
import time
import pickle
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = os.environ.get("VIS_WINDOW", "10s")     # "10s" = first 10 s (matches the synchrony analyses), "full" = whole clip
N_BOOT = 2000
N_PERM = 5000
MODS = ["eeg", "heog", "veog", "blink", "hr", "eda", "resp"]
NAMES = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "Blinks", "hr": "Heart rate", "eda": "EDA", "resp": "Respiration"}
EN = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "blink", "hr": "HR", "eda": "EDA", "resp": "Resp"}
FEATS = ["motion", "flow", "flow_x_abs", "motion_var", "cuts_per_10s", "lum_mean", "lum_change", "lum_sd",
         "colorfulness", "saturation", "edge_density", "audio_db", "audio_change"]
FNAME = {"motion": "motion energy", "flow": "optical flow", "flow_x_abs": "horizontal motion", "motion_var": "motion variability", "cuts_per_10s": "cut rate",
         "lum_mean": "mean luminance", "lum_change": "luminance change", "lum_sd": "luminance SD", "colorfulness": "colourfulness",
         "saturation": "saturation", "edge_density": "edge density", "audio_db": "loudness", "audio_change": "loudness change"}
OUT_TXT = os.path.join(HERE, "isc_visual_summary.txt")
OUT_PNG = os.path.join(HERE, "isc_visual_figure.png")
OUT_RES = os.path.join(HERE, "isc_visual_results.csv")
RESULTS = []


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


# ---------------- rank-based tools ----------------
def rk(x):
    return pd.Series(np.asarray(x, float)).rank().to_numpy()


def design(df, covs, cat=False):
    cols = [np.ones(len(df))] + [rk(df[c]) for c in covs]
    if cat:
        cols.append(pd.get_dummies(df["cat"].astype(str), drop_first=True).to_numpy(float))
    return np.column_stack(cols)


def resid(y, A):
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def adj_r2(y, A):
    r = resid(y, A)
    r2 = 1 - r.var() / y.var()
    n, k = len(y), A.shape[1]
    return float(1 - (1 - r2) * (n - 1) / max(n - k, 1))


def partial(df, x, y, covs, cat=False):
    A = design(df, covs, cat)
    ex, ey = resid(rk(df[x]), A), resid(rk(df[y]), A)
    return float(np.corrcoef(ex, ey)[0, 1])


def expected_partial(rho, r2):
    return rho * np.sqrt(max(1 - r2, 0)) / np.sqrt(max(1 - rho ** 2 * r2, 1e-9))


def boot(df, fn, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        if "cat" in s and s.cat.nunique() < df.cat.nunique():
            continue
        try:
            v = fn(s)
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 100 else (np.nan, np.nan)


def freedman_lane(df, x, y, covs, cat=False, n=N_PERM, seed=0):
    """One-sided: is x positively correlated with y after controlling the covariates? Permutes the residuals of y on the covariates."""
    A = design(df, covs, cat)
    ex, ey = resid(rk(df[x]), A), resid(rk(df[y]), A)
    obs = np.corrcoef(ex, ey)[0, 1]
    rng = np.random.default_rng(seed)
    cnt = sum(np.corrcoef(ex, ey[rng.permutation(len(ey))])[0, 1] >= obs for _ in range(n))
    return float((cnt + 1) / (n + 1))


# ---------------- data ----------------
def video_table(W, full, cats, F, feats):
    pids = set(W.pid)
    vm = full[full.pid.isin(pids)].groupby("video")[["rating_arousal", "rating_valence"]].mean()
    mods = [m for m in MODS if m in W]
    V = W.groupby("video")[mods].mean().join(vm, how="inner").join(cats, how="left")
    V = V.join(F.set_index("video")[feats], how="inner")
    return V.rename(columns={"rating_arousal": "aro", "rating_valence": "val"}).dropna(subset=["aro", "cat"]), mods


def main():
    sys.stdout = Tee(OUT_TXT)
    t0 = time.time()
    need = ["trials.csv", "video_features.csv", "isc_confirm_trials_explore.csv", "isc_confirm_trials_confirm.csv"]
    for f in need:
        if not os.path.exists(os.path.join(HERE, f)):
            print(f"Missing {f}: run the earlier steps first (see README).")
            return
    full = pd.read_csv(os.path.join(HERE, "trials.csv"), low_memory=False)
    full = full[full.usable == True]
    cats = full.groupby("video").default_emotion_label.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "?").rename("cat")
    F = pd.read_csv(os.path.join(HERE, "video_features.csv"))
    F = F[F.error.isna()] if "error" in F else F
    feats = [f for f in FEATS if f"{f}_{WINDOW}" in F and F[f"{f}_{WINDOW}"].notna().mean() > 0.9]
    F = F.rename(columns={f"{f}_{WINDOW}": f for f in feats})
    print(f"Feature window: {'first 10 s (matches the synchrony analyses)' if WINDOW == '10s' else 'whole clip'}; "
          f"features used: {', '.join(FNAME[f] for f in feats)}")
    Wc = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_confirm.csv"))
    We = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_explore.csv"))
    S = {}
    for name, W in [("Pooled sample", pd.concat([Wc, We], ignore_index=True)), ("Confirmation sample", Wc)]:
        V, mods = video_table(W, full, cats, F, feats)
        S[name] = (V, mods)
    V, mods = S["Pooled sample"]
    print(f"Pooled sample: {len(V)} clips (with features and ratings); confirmation sample: {len(S['Confirmation sample'][0])} clips")

    # ---------- A ----------
    section("A. Visual features vs clip arousal and valence (Spearman, pooled sample)")
    for f in feats:
        ra = V[f].corr(V.aro, method="spearman")
        rv = V[f].corr(V.val, method="spearman")
        lo, hi = boot(V, lambda s, f=f: s[f].corr(s.aro, method="spearman"), n=1000, seed=1)
        print(f"  {FNAME[f]:20s}: arousal rho = {ra:+.2f} [{lo:+.2f}, {hi:+.2f}]; valence rho = {rv:+.2f}")
        RESULTS.append(dict(section="feature_vs_rating", feature=f, rho_arousal=ra, lo=lo, hi=hi, rho_valence=rv))

    # ---------- B ----------
    section("B. Visual features vs clip synchrony of each signal (Spearman, pooled sample)")
    M = pd.DataFrame({EN[m]: [V[f].corr(V[m], method="spearman") for f in feats] for m in mods},
                     index=[FNAME[f] for f in feats])
    print(M.round(2).to_string())
    print("(|rho| >= 0.13 corresponds to about p < 0.05, uncorrected)")
    for f in feats:
        for m in mods:
            RESULTS.append(dict(section="feature_vs_isc", feature=f, modality=m, rho=V[f].corr(V[m], method="spearman")))

    # ---------- C ----------
    section("C. How much do the visual features explain? (adjusted R2, rank-based)")
    A_vis = design(V, feats)
    A_cat = design(V, [], cat=True)
    A_both = design(V, feats, cat=True)
    print(f"  Clip arousal: visual features {adj_r2(rk(V.aro), A_vis):.0%}; emotion category {adj_r2(rk(V.aro), A_cat):.0%}; "
          f"both {adj_r2(rk(V.aro), A_both):.0%}")
    for m in mods:
        y = rk(V[m])
        r_vis, r_cat, r_both = adj_r2(y, A_vis), adj_r2(y, A_cat), adj_r2(y, A_both)
        r_aro = adj_r2(y, np.column_stack([A_vis, rk(V.aro)]))
        print(f"  {NAMES[m]:10s} synchrony: visual features {r_vis:.0%}; emotion category {r_cat:.0%}; both {r_both:.0%}; "
              f"visual features + arousal {r_aro:.0%} (increment from arousal {r_aro - r_vis:+.1%})")
        RESULTS.append(dict(section="r2", modality=m, r2_visual=r_vis, r2_category=r_cat, r2_both=r_both,
                            r2_visual_plus_arousal=r_aro))

    # ---------- D ----------
    res4 = {}
    for name, (Vs, ms) in S.items():
        section(f"D. [{name}] synchrony ~ arousal: controlling visual features / emotion category / both")
        print("  Expected = the correlation left after control if synchrony related to the covariates only through arousal (over-control expectation).")
        print("  p = one-sided residual permutation test of whether the controlled correlation is > 0.")
        r2s = {"visual features": adj_r2(rk(Vs.aro), design(Vs, feats)),
               "emotion category": adj_r2(rk(Vs.aro), design(Vs, [], cat=True)),
               "both": adj_r2(rk(Vs.aro), design(Vs, feats, cat=True))}
        res4[name] = {}
        for m in [x for x in ms if x != "resp"] + (["resp"] if "resp" in ms else []):
            rho = float(Vs[m].corr(Vs.aro, method="spearman"))
            line = [f"  {NAMES[m]:10s}: original rho = {rho:+.3f}"]
            res4[name][m] = {"rho": rho}
            for lab, covs, cat in [("visual features", feats, False), ("emotion category", [], True), ("both", feats, True)]:
                pr = partial(Vs, m, "aro", covs, cat)
                lo, hi = boot(Vs, lambda s, covs=covs, cat=cat: partial(s, m, "aro", covs, cat), seed=2)
                p = freedman_lane(Vs, m, "aro", covs, cat, seed=3)
                ex = expected_partial(rho, r2s[lab])
                line.append(f"controlling {lab} {pr:+.3f} [{lo:+.2f}, {hi:+.2f}] p = {p:.3f} (expected {ex:+.3f})")
                res4[name][m][lab] = (pr, lo, hi, p, ex)
                RESULTS.append(dict(section="partial", sample=name, modality=m, control=lab, rho=rho, partial=pr,
                                    lo=lo, hi=hi, p=p, expected=ex, r2_controls_on_arousal=r2s[lab]))
            print(line[0] + "\n      " + "\n      ".join(line[1:]))
        print(f"  (Variance of clip arousal explained by the covariates: visual features {r2s['visual features']:.0%}, emotion category {r2s['emotion category']:.0%}, both {r2s['both']:.0%})")

    # ---------- E ----------
    src = stimulus_response(V, mods, F)

    # ---------- summary ----------
    section("F. Summary (pooled sample; exploratory follow-up)")
    for m in [x for x in mods if x not in ("resp", "eda")]:
        r = res4["Pooled sample"][m]
        pv, pb = r["visual features"], r["both"]
        p0 = freedman_lane(V, m, "aro", [], False, seed=4)
        if p0 >= 0.05:
            print(f"  {NAMES[m]:10s}: original rho = {r['rho']:+.2f} (p = {p0:.3f}); not significant to begin with, not interpreted")
            continue
        txt = ("still significant after controlling visual features" if pv[3] < 0.05 else "no longer significant after controlling visual features")
        txt += ("; still significant when category is added" if pb[3] < 0.05 else "; not significant when category is added")
        print(f"  {NAMES[m]:10s}: original rho = {r['rho']:+.2f} -> controlling visual features {pv[0]:+.2f} (p = {pv[3]:.3f})"
              f" -> also controlling category {pb[0]:+.2f} (p = {pb[3]:.3f}): {txt}")
    print("\n  Reading: if the correlation hardly changes after controlling visual features, the arousal-synchrony link is not caused by low-level "
          "differences in motion, cuts or luminance; if it drops sharply, these features are important mediators or confounders.")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(V, mods, feats, M, res4, src)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Results table (shareable): {OUT_RES}\nTotal time {time.time() - t0:.0f} s. Summary saved to: {OUT_TXT}")


def stimulus_response(V, mods, F):
    """Time course of the group-mean response vs time courses of the visual features (10 Hz, first 10 s, response lag 0-2 s)."""
    section("E. Stimulus-response coupling: does the group-mean response follow the visual changes? (first 10 s, lag 0-2 s)")
    caches = [os.path.join(HERE, f) for f in ["isc_confirm_cache_explore.pkl", "isc_confirm_cache_confirm.pkl"]]
    npz = os.path.join(HERE, "video_timeseries.npz")
    if not all(os.path.exists(c) for c in caches) or not os.path.exists(npz):
        print("  Step 5 signal caches or video_timeseries.npz missing; skipping this part.")
        return None
    Z = np.load(npz)
    fs_in = {"heog": 20, "veog": 20, "blink": 10, "hr": 4, "eda": 20, "resp": 20}
    sig = [m for m in mods if m in fs_in]
    Wt = pd.concat([pd.read_csv(os.path.join(HERE, f), usecols=["trial_id", "video"])
                    for f in ["isc_confirm_trials_explore.csv", "isc_confirm_trials_confirm.csv"]])
    vid_of = dict(zip(Wt.trial_id, Wt.video))
    acc = {}
    print("  Reading the signal caches (may take a minute or two and a lot of memory)...")
    for c in caches:
        with open(c, "rb") as fh:
            data = pickle.load(fh)["trial_data"]
        for tid, d in data.items():
            v = vid_of.get(tid)
            if v is None:
                continue
            for m in sig:
                if m not in d:
                    continue
                x = np.asarray(d[m], float)
                x = np.interp(np.linspace(0, len(x) - 1, 100), np.arange(len(x)), x)
                if not np.isfinite(x).all() or x.std() == 0:
                    continue
                key = (v, m)
                s, n = acc.get(key, (np.zeros(100), 0))
                acc[key] = (s + (x - x.mean()) / x.std(), n + 1)
        del data
    G = {k: s / n for k, (s, n) in acc.items() if n >= 10}

    def feat_ts(v, f):
        k = f"{v}|{f}"
        if f == "cuts":
            imp = np.zeros(100)
            if k in Z:
                for c in Z[k]:
                    if c < 10:
                        imp[int(c * 10)] = 1
            return np.convolve(imp, np.hanning(7), "same")
        if k not in Z:
            return None
        x = np.asarray(Z[k], float)[:200]
        if len(x) < 200:
            return None
        x = x.reshape(100, 2).mean(axis=1)
        if f == "lum":
            x = np.gradient(x)                  # luminance change (pupils and blinks react more to changes)
        return np.nan_to_num(x - np.nanmean(x))

    tsf = ["mot", "flow", "flow_x", "lum", "cuts", "audio"]
    tname = {"mot": "motion energy", "flow": "optical flow", "flow_x": "horizontal motion", "lum": "luminance change", "cuts": "cuts", "audio": "loudness"}
    vids = sorted(set(v for v, _ in G))
    rng = np.random.default_rng(5)

    def best_r(y, x):
        best = 0.0
        for lag in range(0, 21, 2):              # 0-2 s; responses lag the picture
            a, b = y[lag:], x[:100 - lag]
            if b.std() > 0:
                best = max(best, abs(np.corrcoef(a, b)[0, 1]))
        return best

    out = {}
    for m in sig:
        line = []
        for f in tsf:
            mt, nl = [], []
            for v in vids:
                if (v, m) not in G:
                    continue
                x = feat_ts(v, f)
                if x is None or x.std() == 0:
                    continue
                mt.append(best_r(G[(v, m)], x))
                w = vids[rng.integers(len(vids))]
                xw = feat_ts(w, f)
                if w != v and xw is not None and xw.std() > 0:
                    nl.append(best_r(G[(v, m)], xw))
            if len(mt) > 20 and len(nl) > 20:
                d = np.median(mt) - np.median(nl)
                out[(m, f)] = (np.median(mt), np.median(nl), len(mt))
                line.append(f"{tname[f]} {np.median(mt):.2f}/{np.median(nl):.2f}")
                RESULTS.append(dict(section="stimulus_response", modality=m, feature=f, median_matched=np.median(mt),
                                    median_mismatched=np.median(nl), n_videos=len(mt)))
        print(f"  {NAMES[m]:10s}: " + "; ".join(line))
    print("  (Each cell: median |r| for matched clips / median |r| for mismatched clips. Matched clearly above mismatched means the group response follows that visual change.)")
    return out


def make_figure(V, mods, feats, M, res4, src):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.5))
    a = ax[0]
    im = a.imshow(M.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    a.set_xticks(range(M.shape[1]), M.columns)
    en = {"motion energy": "motion", "optical flow": "optic flow", "horizontal motion": "horizontal motion", "motion variability": "motion variability",
          "cut rate": "cuts", "mean luminance": "mean luminance", "luminance change": "luminance change", "luminance SD": "luminance SD",
          "colourfulness": "colourfulness", "saturation": "saturation", "edge density": "edge density", "loudness": "loudness",
          "loudness change": "loudness change"}
    a.set_yticks(range(M.shape[0]), [en.get(i, i) for i in M.index])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=a, fraction=0.04)
    a.set_title("A. Visual features vs clip synchrony (Spearman)")
    a = ax[1]
    ms = [m for m in mods if m != "resp"]
    y = np.arange(len(ms))[::-1]
    r = res4["Pooled sample"]
    for off, lab, col, en_lab in [(0.27, None, "gray", "original"), (0.09, "visual features", "tab:blue", "control visual"),
                                  (-0.09, "emotion category", "tab:orange", "control category"), (-0.27, "both", "tab:red", "control both")]:
        for yi, m in zip(y, ms):
            if lab is None:
                a.plot(r[m]["rho"], yi + off, "o", c=col, label=en_lab if m == ms[0] else None)
            else:
                pr, lo, hi, p, ex = r[m][lab]
                a.plot([lo, hi], [yi + off] * 2, c=col, lw=2)
                a.plot(pr, yi + off, "o", c=col, label=en_lab if m == ms[0] else None)
                a.plot(ex, yi + off, "D", c=col, mfc="none", ms=6)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [EN[m] for m in ms])
    a.set_xlabel("Spearman rho, clip synchrony vs clip arousal (95% CI; diamonds = over-control expectation)")
    a.set_title("B. Does H1 survive controlling visual content? (both samples)")
    a.legend(fontsize=8)
    a = ax[2]
    if src:
        tn = {"mot": "motion", "flow": "flow", "flow_x": "horiz. motion", "lum": "lum. change", "cuts": "cuts", "audio": "loudness"}
        sig = sorted(set(m for m, _ in src), key=lambda m: MODS.index(m))
        fs_ = [f for f in tn if any((m, f) in src for m in sig)]
        D = np.array([[src[(m, f)][0] - src[(m, f)][1] if (m, f) in src else np.nan for f in fs_] for m in sig])
        im = a.imshow(D, cmap="Reds", vmin=0, vmax=max(0.05, np.nanmax(D)), aspect="auto")
        a.set_xticks(range(len(fs_)), [tn[f] for f in fs_], rotation=30)
        a.set_yticks(range(len(sig)), [EN[m] for m in sig])
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                a.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.04)
        a.set_title("C. Stimulus-response: median |r| matched − mismatched")
    else:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
