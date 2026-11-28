# -*- coding: utf-8 -*-
"""
Step 10: multimodal fusion. Does viewers' physiological synchrony add information about clip arousal beyond the video itself?

Question: if the video alone (picture + sound) predicts how arousing a clip is, do we still need to measure the
      audience's brains and bodies? Which modalities add information beyond the video, and are they complementary?

Models (clip level, cross-validated ridge regression, all inputs rank-transformed and standardised):
  video model:              13 audiovisual features
  physiology model:         audience synchrony of 7 modalities (EEG, HEOG, VEOG, blinks, HR, EDA, respiration)
  video + physiology:       both combined (multimodal fusion)
  video + single modality:  how much each modality adds on its own
  leave one modality out:   drop one modality from video + physiology at a time (unique contribution)
  reference:                emotion category (a reference only, not a generalisable prediction)

Avoiding self-prediction:
  - main analysis uses independent people: synchrony from one sample's viewers, ratings from the other sample's
    raters (both directions, averaged)
  - folds grouped by clip (10 folds x 20 repeats); plus leave-one-emotion-category-out CV (stricter: the test category
    is never seen)
  - gain test: shuffle the physiology features across clips (300 times) to test whether video + physiology beats video
    by more than chance
  - valence as a control target

Requires (same folder): isc_visual.py, trials.csv, video_features.csv,
                    isc_confirm_trials_explore.csv, isc_confirm_trials_confirm.csv
Outputs: isc_multimodal_summary.txt, isc_multimodal_figure.png, isc_multimodal_results.csv (shareable)
Usage: python isc_multimodal.py
"""
import os
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isc_visual as iv  # noqa: E402

N_REP = 20
K = 10
N_PERM = 300
ALPHAS = [0.3, 1, 3, 10, 30, 100, 300]
MODS = ["eeg", "heog", "veog", "blink", "hr", "eda", "resp"]
OUT_TXT = os.path.join(HERE, "isc_multimodal_summary.txt")
OUT_PNG = os.path.join(HERE, "isc_multimodal_figure.png")
OUT_RES = os.path.join(HERE, "isc_multimodal_results.csv")
RESULTS = []


# ---------------- ridge regression and cross-validation ----------------
def zrank(X):
    R = np.column_stack([iv.rk(X[:, j]) for j in range(X.shape[1])])
    return (R - R.mean(0)) / (R.std(0) + 1e-9)


def ridge_fit(X, y, a):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def ridge_inner(X, y, rng):
    """Choose the penalty with an inner 5-fold CV, then fit on all training data."""
    if X.shape[1] == 1:
        return ridge_fit(X, y, 1.0)
    f = rng.permutation(len(y)) % 5
    best, ba = np.inf, ALPHAS[0]
    for a in ALPHAS:
        e = 0.0
        for k in range(5):
            tr, te = f != k, f == k
            e += np.sum((ridge_fit(X[tr], y[tr], a)(X[te]) - y[te]) ** 2)
        if e < best:
            best, ba = e, a
    return ridge_fit(X, y, ba)


def cv_predict(X, y, folds, rng):
    p = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        p[te] = ridge_inner(X[tr], y[tr], rng)(X[te])
    return p


def score(p, y):
    r = float(np.corrcoef(iv.rk(p), iv.rk(y))[0, 1])
    r2 = float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
    return r, r2


def repeated(X, y, seed, groups=None):
    """Repeated K-fold CV (or leave-one-group-out); returns (Spearman, R2) per repeat and the mean predictions."""
    rng = np.random.default_rng(seed)
    out, preds = [], []
    reps = 1 if groups is not None else N_REP
    for _ in range(reps):
        folds = groups if groups is not None else rng.permutation(len(y)) % K
        p = cv_predict(X, y, folds, rng)
        out.append(score(p, y))
        preds.append(p)
    return np.array(out), np.mean(preds, axis=0)


# ---------------- data ----------------
def build(full, cats, F, feats):
    """Per clip: synchrony of one sample's viewers + mean arousal / valence of the other sample's raters (both directions)."""
    Wc = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_confirm.csv"))
    We = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_explore.csv"))
    tabs = {}
    for name, Wisc, Wrate in [("Confirmation ISC -> exploration ratings", Wc, We), ("Exploration ISC -> confirmation ratings", We, Wc),
                              ("Pooled (same people)", pd.concat([Wc, We]), pd.concat([Wc, We]))]:
        V, mods = iv.video_table(Wisc, full, cats, F, feats)
        R, _ = iv.video_table(Wrate, full, cats, F, feats)
        V = V.drop(columns=["aro", "val"]).join(R[["aro", "val"]], how="inner").dropna(subset=mods + feats + ["aro"])
        tabs[name] = (V, mods)
    return tabs


def evaluate(V, mods, feats, target, seed, detail):
    y = iv.rk(V[target])
    y = (y - y.mean()) / y.std()
    Xv = zrank(V[feats].to_numpy(float))
    Xp = zrank(V[mods].to_numpy(float))
    Xc = pd.get_dummies(V["cat"].astype(str)).to_numpy(float)
    groups = pd.factorize(V["cat"])[0]
    models = {"Video (picture + sound)": Xv, "Physiology (7 synchrony signals)": Xp, "Video + physiology": np.column_stack([Xv, Xp])}
    if detail:
        models["Emotion category (reference)"] = Xc
        for j, m in enumerate(mods):
            models[f"Single modality: {iv.NAMES[m]}"] = Xp[:, [j]]
            models[f"Video + {iv.NAMES[m]}"] = np.column_stack([Xv, Xp[:, [j]]])
            models[f"Video + physiology - {iv.NAMES[m]}"] = np.column_stack([Xv, np.delete(Xp, j, axis=1)])
    res = {}
    for name, X in models.items():
        sc, pred = repeated(X, y, seed)
        res[name] = (sc[:, 0].mean(), np.percentile(sc[:, 0], 2.5), np.percentile(sc[:, 0], 97.5), sc[:, 1].mean(), pred)
    lcg = {}
    for name in ["Video (picture + sound)", "Physiology (7 synchrony signals)", "Video + physiology"]:
        sc, _ = repeated(models[name], y, seed, groups=groups)
        lcg[name] = sc[0]
    return res, lcg, (Xv, Xp, y)


def perm_gain(Xv, Xp, y, seed, n=N_PERM):
    """Gain test: shuffle the clip-to-physiology mapping and test whether the gain of video + physiology over video beats chance."""
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(y)) % K
    base = score(cv_predict(Xv, y, folds, rng), y)[0]
    obs = score(cv_predict(np.column_stack([Xv, Xp]), y, folds, rng), y)[0] - base
    null = []
    for _ in range(n):
        Xs = Xp[rng.permutation(len(y))]
        null.append(score(cv_predict(np.column_stack([Xv, Xs]), y, folds, rng), y)[0] - base)
    return obs, float((np.sum(np.array(null) >= obs) + 1) / (n + 1)), np.array(null)


def main():
    sys.stdout = iv.Tee(OUT_TXT)
    t0 = time.time()
    for f in ["isc_visual.py", "trials.csv", "video_features.csv", "isc_confirm_trials_explore.csv",
              "isc_confirm_trials_confirm.csv"]:
        if not os.path.exists(os.path.join(HERE, f)):
            print(f"Missing {f}: run the earlier steps first (see README).")
            return
    full = pd.read_csv(os.path.join(HERE, "trials.csv"), low_memory=False)
    full = full[full.usable == True]
    cats = full.groupby("video").default_emotion_label.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "?").rename("cat")
    F = pd.read_csv(os.path.join(HERE, "video_features.csv"))
    F = F[F.error.isna()] if "error" in F else F
    feats = [f for f in iv.FEATS if f"{f}_10s" in F and F[f"{f}_10s"].notna().mean() > 0.9]
    F = F.rename(columns={f"{f}_10s": f for f in feats})
    tabs = build(full, cats, F, feats)
    print(f"Video features: {len(feats)}; cross-validation: {K} folds by clip x {N_REP} repeats; metric = Spearman rho between predicted and observed (plus out-of-sample R2)")

    allres = {}
    for target, tname in [("aro", "arousal"), ("val", "valence (control)")]:
        for i, (name, (V, mods)) in enumerate(tabs.items()):
            detail = target == "aro" and i < 2
            iv.section(f"Predicting clip mean {tname}: {name} ({len(V)} clips)")
            res, lcg, data = evaluate(V, mods, feats, target, seed=10 + i, detail=detail)
            allres[(target, name)] = (res, lcg, data)
            for mname, (r, lo, hi, r2, _) in res.items():
                print(f"  {mname:36s}: rho = {r:+.3f} [{lo:+.3f}, {hi:+.3f}], R2 = {r2:+.3f}")
                RESULTS.append(dict(target=target, setup=name, model=mname, rho=r, lo=lo, hi=hi, r2=r2, cv="10-fold x20"))
            print("  Leave-one-emotion-category-out CV (test category never seen): " +
                  "; ".join(f"{k} rho = {v[0]:+.3f}" for k, v in lcg.items()))
            for k, v in lcg.items():
                RESULTS.append(dict(target=target, setup=name, model=k, rho=v[0], r2=v[1], cv="leave-one-category-out"))
            if target == "aro" and i < 2:
                Xv, Xp, y = data
                g, p, _ = perm_gain(Xv, Xp, y, seed=20 + i)
                print(f"  Gain test: adding synchrony raises rho by {g:+.3f}, permutation p = {p:.3f} ({N_PERM} permutations)")
                RESULTS.append(dict(target=target, setup=name, model="gain physiology over video", rho=g, p=p))
                allres[(target, name)] = (res, lcg, data, g, p)

    iv.section("Summary (average of the two independent directions)")
    names = list(tabs)[:2]

    def avg(target, model):
        return np.mean([allres[(target, n)][0][model][0] for n in names if model in allres[(target, n)][0]])

    v, p_, vp = avg("aro", "Video (picture + sound)"), avg("aro", "Physiology (7 synchrony signals)"), avg("aro", "Video + physiology")
    gains = [allres[("aro", n)][3] for n in names]
    ps = [allres[("aro", n)][4] for n in names]
    print(f"  Arousal: video only rho = {v:.2f}; audience physiology only rho = {p_:.2f}; fusion rho = {vp:.2f}"
          f" (gain {np.mean(gains):+.3f}; permutation p in the two directions = {ps[0]:.3f}, {ps[1]:.3f})")
    vv, pv, vpv = avg("val", "Video (picture + sound)"), avg("val", "Physiology (7 synchrony signals)"), avg("val", "Video + physiology")
    print(f"  Valence (control): video only rho = {vv:.2f}; physiology only rho = {pv:.2f}; fusion rho = {vpv:.2f}")
    print("  Per modality: increment beyond the video (video + modality - video) and unique contribution (full model - model without it):")
    for m in MODS:
        add = np.mean([allres[("aro", n)][0][f"Video + {iv.NAMES[m]}"][0] for n in names]) - v
        uniq = vp - np.mean([allres[("aro", n)][0][f"Video + physiology - {iv.NAMES[m]}"][0] for n in names])
        print(f"    {iv.NAMES[m]:16s}: increment {add:+.3f}; unique {uniq:+.3f}")
        RESULTS.append(dict(target="aro", setup="average of two directions", model=m, increment=add, unique=uniq))
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(allres, names, tabs)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Results table (shareable): {OUT_RES}\nTotal time {time.time() - t0:.0f} s. Summary saved to: {OUT_TXT}")


def make_figure(allres, names, tabs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    a = ax[0]
    labs = [("Video (picture + sound)", "video"), ("Physiology (7 synchrony signals)", "physiology"), ("Video + physiology", "video + physiology")]
    x = np.arange(len(labs))
    for off, (tgt, col, lab) in zip([-0.2, 0.2], [("aro", "tab:red", "arousal"), ("val", "tab:blue", "valence (control)")]):
        vals = [[allres[(tgt, n)][0][k][0] for n in names] for k, _ in labs]
        a.bar(x + off, [np.mean(v) for v in vals], 0.38, color=col, label=lab)
        for xi, v in zip(x, vals):
            a.plot([xi + off] * len(v), v, "k.", ms=5)
    a.set_xticks(x, [e for _, e in labs])
    a.set_ylabel("cross-validated Spearman rho (independent raters)")
    a.set_title("A. Predicting clip ratings: stimulus vs audience physiology")
    a.legend(fontsize=8)
    a = ax[1]
    base = np.mean([allres[("aro", n)][0]["Video (picture + sound)"][0] for n in names])
    full_ = np.mean([allres[("aro", n)][0]["Video + physiology"][0] for n in names])
    inc = [np.mean([allres[("aro", n)][0][f"Video + {iv.NAMES[m]}"][0] for n in names]) - base for m in MODS]
    uni = [full_ - np.mean([allres[("aro", n)][0][f"Video + physiology - {iv.NAMES[m]}"][0] for n in names]) for m in MODS]
    x = np.arange(len(MODS))
    a.bar(x - 0.2, inc, 0.38, color="tab:green", label="added to video alone")
    a.bar(x + 0.2, uni, 0.38, color="tab:purple", label="unique within full model")
    a.axhline(0, c="k", lw=0.6)
    a.set_xticks(x, [iv.EN[m] for m in MODS])
    a.set_ylabel("change in cross-validated rho")
    a.set_title("B. Which modality adds arousal information beyond the video?")
    a.legend(fontsize=8)
    a = ax[2]
    V = tabs[names[0]][0]
    p = allres[("aro", names[0])][0]["Video + physiology"][4]
    y = iv.rk(V["aro"])
    a.scatter(p, (y - y.mean()) / y.std(), s=10, alpha=0.7)
    a.set_xlabel("cross-validated prediction (video + physiology)")
    a.set_ylabel("clip arousal (rank, independent raters)")
    a.set_title(f"C. Fusion model, {len(V)} clips")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
