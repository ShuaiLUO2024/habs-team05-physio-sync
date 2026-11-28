# -*- coding: utf-8 -*-
"""
Step 12: does viewers' physiology carry information beyond the video? (deep-learning test)

Step 11 found that the end-to-end fusion network relies almost only on the stimulus (shuffling physiology barely
lowers rho),
yet physiology alone predicts clip arousal (rho = 0.42) and valence (rho = 0.54).
Question: is what the physiology network learns a "copy" of information already in the video, or something beyond it?

Approach (separately for arousal and valence):
  1. Retrain the stimulus-only, single-modality, all-physiology and end-to-end fusion networks with 3 random seeds;
     every clip's prediction comes from a model that never saw that clip; the 3 seeds are averaged (ensemble)
  2. Late fusion (stacking): leave-one-clip-out linear combination of the stimulus-network and physiology-network
     predictions at the clip level, which avoids the end-to-end network's shortcut of using the stimulus only
  3. Partial correlation of physiology-network predictions with clip ratings, controlling the stimulus network,
     then also 13 hand-crafted audiovisual features, then also emotion category
     p values: one-sided permutation test; 95% CIs: bootstrap over clips
  4. The same partial correlation for each single physiological modality (controlling the stimulus network)
Requires: dl_multimodal.py (step 11), trials.csv, the two caches, video_timeseries.npz, video_features.csv
Outputs: dl_stacking_summary.txt, dl_stacking_figure.png, dl_stacking_results.csv,
      dl_clip_predictions.csv (one row of predictions per clip, no individual data; shareable)
Usage: python dl_stacking.py      (about 30-40 min on an RTX 4070 Ti); quick test: set DL_FAST=1
"""
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

import dl_multimodal as dm

HERE = dm.HERE
SEEDS = [0] if dm.FAST else [0, 1, 2]
N_PERM, N_BOOT = 5000, 2000
FEATS = ["motion", "flow", "flow_x_abs", "motion_var", "cuts_per_10s", "lum_mean", "lum_change", "lum_sd",
         "colorfulness", "saturation", "edge_density", "audio_db", "audio_change"]
OUT_TXT = os.path.join(HERE, "dl_stacking_summary.txt")
OUT_PNG = os.path.join(HERE, "dl_stacking_figure.png")
OUT_RES = os.path.join(HERE, "dl_stacking_results.csv")
OUT_PRED = os.path.join(HERE, "dl_clip_predictions.csv")
RESULTS = []
CONFIGS = {"stim": ["stim"], "eeg": ["eeg"], "eye": ["eye"], "hr": ["hr"], "eda": ["eda"], "resp": ["resp"],
           "phys": dm.PHYS, "fusion": ["stim"] + dm.PHYS}
CN = {"stim": "Stimulus network", "eeg": "EEG network", "eye": "Eye network", "hr": "Heart-rate network", "eda": "EDA network", "resp": "Respiration network",
      "phys": "All-physiology network", "fusion": "End-to-end fusion", "late": "Late fusion (stimulus + physiology)"}
EN = {"stim": "stimulus", "eeg": "EEG", "eye": "eyes", "hr": "HR", "eda": "EDA", "resp": "Resp",
      "phys": "all physiology", "fusion": "end-to-end fusion", "late": "late fusion (stim + phys)"}


def rk(x):
    return pd.Series(np.asarray(x, float)).rank().to_numpy()


def rz(x):
    r = rk(x)
    return (r - r.mean()) / (r.std() + 1e-12)


def rho(a, b):
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def design(df, covs, cat=False):
    cols = [np.ones(len(df))] + [rk(df[c]) for c in covs]
    A = np.column_stack(cols)
    if cat:
        A = np.column_stack([A, pd.get_dummies(df["cat"].astype(str), drop_first=True).to_numpy(float)])
    return A


def resid(y, A):
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def partial(df, x, y, covs, cat=False):
    A = design(df, covs, cat)
    rx, ry = resid(rk(df[x]), A), resid(rk(df[y]), A)
    return float(np.corrcoef(rx, ry)[0, 1]), rx, ry


def partial_test(df, x, y, covs, cat=False, seed=0):
    r, rx, ry = partial(df, x, y, covs, cat)
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rng.permutation(rx), ry)[0, 1] for _ in range(N_PERM)])
    p = (1 + np.sum(null >= r)) / (N_PERM + 1)
    bs = []
    for _ in range(N_BOOT):
        d = df.iloc[rng.integers(0, len(df), len(df))]
        if cat and d.cat.nunique() < df.cat.nunique():
            continue
        try:
            bs.append(partial(d, x, y, covs, cat)[0])
        except Exception:
            pass
    return r, p, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def late_fusion(df, cols, y):
    """Leave-one-clip-out linear combination (ranks) at the clip level; returns out-of-sample predictions per clip."""
    X = np.column_stack([np.ones(len(df))] + [rz(df[c]) for c in cols])
    yy = rk(df[y])
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    e = yy - H @ yy
    return yy - e / (1 - np.diag(H))


def boot_diff(df, a, b, y, seed=0):
    rng = np.random.default_rng(seed)
    d0 = rho(df[a], df[y]) - rho(df[b], df[y])
    bs = []
    for _ in range(N_BOOT):
        d = df.iloc[rng.integers(0, len(df), len(df))]
        bs.append(rho(d[a], d[y]) - rho(d[b], d[y]))
    bs = np.array(bs)
    return d0, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((1 + np.sum(bs <= 0)) / (len(bs) + 1))


def boot_rho(df, a, y, seed=0):
    rng = np.random.default_rng(seed)
    bs = [rho(*df.iloc[rng.integers(0, len(df), len(df))][[a, y]].to_numpy().T) for _ in range(N_BOOT)]
    return rho(df[a], df[y]), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    sys.stdout = dm.Tee(OUT_TXT)
    t0 = time.time()
    import torch
    need = ["trials.csv", "isc_confirm_cache_explore.pkl", "isc_confirm_cache_confirm.pkl",
            "video_timeseries.npz", "video_features.csv"]
    miss = [f for f in need if not os.path.exists(os.path.join(HERE, f))]
    if miss:
        print("Missing: " + ", ".join(miss) + " (run the earlier steps first)")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("No NVIDIA GPU detected; running on CPU (slow).")
    print(f"Random seeds {SEEDS}, up to {dm.EPOCHS} epochs per model" + (" (quick test)" if dm.FAST else ""))
    T, X = dm.load_data()
    D = dm.Data(X, dev)
    del X

    dm.section("1. Training (5 folds grouped by video; each clip's prediction comes from a model that never saw it)")
    preds = {}
    for target in ["aro", "val"]:
        for key, act in CONFIGS.items():
            t1 = time.time()
            vs, rs = [], []
            for s in SEEDS:
                r_, _, V, _ = dm.run_clip_task(D, T, target, act, 100 * s + 7)
                vs.append(V.pred.rename(s))
                rs.append(r_)
                y = V.y
            P = pd.concat(vs, axis=1)
            ens = P.apply(rz).mean(axis=1)                  # rank-standardise, then average across seeds
            preds[(target, key)] = ens
            preds[(target, "y")] = y
            print(f"  [{'arousal' if target == 'aro' else 'valence'}] {CN[key]:36s}: seeds rho = "
                  + " / ".join(f"{v:+.3f}" for v in rs) + f"; ensemble rho = {rho(ens, y.loc[ens.index]):+.3f}"
                  + f" ({time.time() - t1:.0f} s)")
            for s, v in zip(SEEDS, rs):
                RESULTS.append(dict(section="seed", target=target, model=key, seed=s, rho=v))

    full = pd.read_csv(os.path.join(HERE, "trials.csv"), low_memory=False)
    full = full[full.usable == True]
    cats = full.groupby("video").default_emotion_label.agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else "?").rename("cat") \
        if "default_emotion_label" in full else None
    F = pd.read_csv(os.path.join(HERE, "video_features.csv"))
    vcol = "video" if "video" in F else F.columns[0]
    fcols = [f"{f}_10s" for f in FEATS if f"{f}_10s" in F]
    F = F.set_index(vcol)[fcols]

    out_rows = []
    summary = {}
    for target, tname in [("aro", "Arousal"), ("val", "Valence")]:
        df = pd.DataFrame({k: preds[(target, k)] for k in CONFIGS}).join(preds[(target, "y")].rename("y"))
        df = df.join(F, how="left")
        if cats is not None:
            df = df.join(cats, how="left")
        df = df.dropna(subset=list(CONFIGS) + ["y"])
        df["late"] = late_fusion(df, ["stim", "phys"], "y")
        out_rows.append(df[list(CONFIGS) + ["late", "y"]].assign(target=target))
        res = {}
        dm.section(f"2. {tname}: clip level ({len(df)} clips, ensemble predictions)")
        for k in ["stim", "phys", "fusion", "late"]:
            r, lo, hi = boot_rho(df, k, "y")
            res[k] = (r, lo, hi)
            print(f"  {CN[k]:14s}: ρ = {r:+.3f} [{lo:+.2f}, {hi:+.2f}]")
            RESULTS.append(dict(section="clip_rho", target=target, model=k, rho=r, lo=lo, hi=hi))
        print(f"  rho between stimulus-network and physiology-network predictions = {rho(df.stim, df.phys):+.3f} (how much the physiology network copies the video)")
        for a in ["late", "fusion"]:
            d, lo, hi, p = boot_diff(df, a, "stim", "y")
            res[f"{a}_minus_stim"] = (d, lo, hi, p)
            print(f"  {CN[a]} - stimulus network: delta rho = {d:+.3f} [{lo:+.3f}, {hi:+.3f}], one-sided p = {p:.3f}")
            RESULTS.append(dict(section="gain_vs_stim", target=target, model=a, diff=d, lo=lo, hi=hi, p=p))

        dm.section(f"3. {tname}: does the physiology network add information beyond the video? (partial rho, one-sided permutation p, 95% CI)")
        ctrl = [("| stimulus net", ["stim"], False),
                ("+ 13 AV features", ["stim"] + fcols, False)]
        if cats is not None:
            ctrl.append(("+ AV features + category", ["stim"] + fcols, True))
        res["partial"] = {}
        for lab, cv, cat in ctrl:
            d = df.dropna(subset=cv)
            r, p, lo, hi = partial_test(d, "phys", "y", cv, cat)
            res["partial"][lab] = (r, p, lo, hi)
            print(f"  All-physiology network {lab:26s}: partial rho = {r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}")
            RESULTS.append(dict(section="partial_phys", target=target, control=lab, rho=r, p=p, lo=lo, hi=hi))
        print("  Single physiological modalities (controlling the stimulus network):")
        res["single"] = {}
        for k in ["eeg", "eye", "hr", "eda", "resp"]:
            r0 = rho(df[k], df.y)
            r, p, lo, hi = partial_test(df, k, "y", ["stim"])
            res["single"][k] = (r0, r, p, lo, hi)
            print(f"    {CN[k]:20s}: raw rho = {r0:+.3f} -> partial rho = {r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}")
            RESULTS.append(dict(section="partial_single", target=target, model=k, rho_raw=r0, rho=r, p=p, lo=lo, hi=hi))
        summary[target] = res

    pd.concat(out_rows).rename_axis("video").reset_index().to_csv(OUT_PRED, index=False, encoding="utf-8-sig")

    dm.section("4. Summary")
    for target, tname in [("aro", "Arousal"), ("val", "Valence")]:
        s = summary[target]
        pr = s["partial"]["| stimulus net"]
        last = list(s["partial"].values())[-1]
        gl = s["late_minus_stim"]
        print(f"  {tname}: stimulus rho = {s['stim'][0]:.2f}, physiology rho = {s['phys'][0]:.2f}, late fusion rho = {s['late'][0]:.2f} "
              f"({gl[0]:+.2f} vs stimulus, p = {gl[3]:.3f}); physiology | stimulus partial rho = {pr[0]:+.2f} (p = {pr[1]:.4f}); "
              f"strictest control {last[0]:+.2f} (p = {last[1]:.4f})")
    print("  Reading: a significant partial rho means viewers' physiology carries rating-related information beyond the video; "
          "near 0 means the physiology network mainly copies information that is already in the video.")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(summary)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Per-clip predictions (shareable): {OUT_PRED}\nResults table: {OUT_RES}\n"
          f"Total time {(time.time() - t0) / 60:.1f} min. Summary saved to: {OUT_TXT}")


def make_figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    cols = {"aro": "tab:red", "val": "tab:blue"}
    lab = {"aro": "arousal", "val": "valence"}
    a = ax[0]
    ks = ["stim", "phys", "fusion", "late"]
    for j, t in enumerate(["aro", "val"]):
        for i, k in enumerate(ks):
            r, lo, hi = summary[t][k]
            y = len(ks) - i + (0.15 if j == 0 else -0.15)
            a.plot([lo, hi], [y, y], c=cols[t], lw=3)
            a.plot(r, y, "o", c=cols[t], ms=8, label=lab[t] if i == 0 else None)
    a.set_yticks([len(ks) - i for i in range(len(ks))], [EN[k] for k in ks])
    a.axvline(0, c="k", lw=0.6)
    a.legend()
    a.set_xlabel("clip-level Spearman rho (held-out videos, 3-seed ensemble, 95% CI)")
    a.set_title("A. Stimulus vs physiology networks, and their fusion")
    a = ax[1]
    labs = list(summary["aro"]["partial"])
    for j, t in enumerate(["aro", "val"]):
        for i, l in enumerate(labs):
            r, p, lo, hi = summary[t]["partial"][l]
            y = len(labs) - i + (0.12 if j == 0 else -0.12)
            a.plot([lo, hi], [y, y], c=cols[t], lw=3)
            a.plot(r, y, "o", c=cols[t], ms=8, label=lab[t] if i == 0 else None)
    en_l = {"| stimulus net": "| stimulus net", "+ 13 AV features": "+ 13 visual features",
            "+ AV features + category": "+ visual features + category"}
    a.set_yticks([len(labs) - i for i in range(len(labs))], [en_l.get(l, l) for l in labs])
    a.axvline(0, c="k", lw=0.6)
    a.legend()
    a.set_xlabel("partial rho: physiology-network prediction vs clip rating")
    a.set_title("B. Does physiology add information beyond the video?")
    a = ax[2]
    ms = ["eeg", "eye", "hr", "eda", "resp"]
    w = 0.38
    for j, t in enumerate(["aro", "val"]):
        vals = [summary[t]["single"][m][1] for m in ms]
        err = np.array([[summary[t]["single"][m][1] - summary[t]["single"][m][3],
                         summary[t]["single"][m][4] - summary[t]["single"][m][1]] for m in ms]).T
        a.bar(np.arange(len(ms)) + (j - 0.5) * w, vals, w, yerr=err, color=cols[t], alpha=0.8, label=lab[t])
    a.axhline(0, c="k", lw=0.6)
    a.set_xticks(range(len(ms)), [EN[m] for m in ms])
    a.set_ylabel("partial rho controlling the stimulus network")
    a.legend()
    a.set_title("C. Single modalities beyond the stimulus")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
