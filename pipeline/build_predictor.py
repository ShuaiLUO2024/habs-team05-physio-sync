# -*- coding: utf-8 -*-
"""
Step 14a: train the "Video Audience Predictor". Run once; it writes predictor_model.pkl for app.py.

For the 252 dataset clips, it learns a mapping from the video itself to:
    - the clip mean arousal and valence (1-9 scale)
    - for each physiological signal, the mean and between-viewer SD of synchrony (each viewer's correlation
      with the mean of 15 other viewers, the ISC measure of step 5)
Video inputs = CLIP embedding (reduced to 32 dimensions) + 13 low-level audiovisual features (first 10 s).
Model = ridge regression; 10-fold x 5-repeat cross-validation gives each prediction's reliability
(out-of-sample Spearman rho and error SD),
which app.py shows next to every prediction.

Requires (all outputs of earlier steps): clip_embeddings.npz (step 13), video_features.csv (step 7),
      isc_confirm_trials_explore.csv, isc_confirm_trials_confirm.csv (step 5), trials.csv
Outputs: predictor_model.pkl (clip-level aggregates only; can be shared with the app), predictor_summary.txt
Usage: python build_predictor.py
"""
import os
import sys
import pickle
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PKL = os.path.join(HERE, "predictor_model.pkl")
OUT_TXT = os.path.join(HERE, "predictor_summary.txt")
FEATS = ["motion", "flow", "flow_x_abs", "motion_var", "cuts_per_10s", "lum_mean", "lum_change", "lum_sd",
         "colorfulness", "saturation", "edge_density", "audio_db", "audio_change"]
MODS = ["eeg", "heog", "veog", "blink", "hr", "eda", "resp"]
NAMES = {"eeg": "EEG", "heog": "Horizontal EOG", "veog": "Vertical EOG", "blink": "Blinks", "hr": "Heart rate", "eda": "EDA", "resp": "Respiration"}
K_REF = int(os.environ.get("ISC_KREF", 15))
N_PCA = 32
ALPHAS = np.logspace(-1, 4, 11)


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


def qnorm_fit(v):
    return np.sort(np.asarray(v, float)[np.isfinite(v)])


def qnorm(x, ref):
    """Map feature values to their quantile among the training clips, then to normal scores (robust to outliers; works for new videos)."""
    from scipy.stats import norm
    x = np.atleast_1d(np.asarray(x, float))
    p = (np.searchsorted(ref, x, side="left") + np.searchsorted(ref, x, side="right")) / 2
    p = (p + 0.5) / (len(ref) + 1)
    out = norm.ppf(np.clip(p, 1e-3, 1 - 1e-3))
    out[~np.isfinite(x)] = 0.0
    return out


class Featurizer:
    def __init__(self, E, Fdf):
        from sklearn.decomposition import PCA
        self.pca = PCA(n_components=min(N_PCA, len(E) - 1, E.shape[1]), random_state=0).fit(E)
        self.refs = {f: qnorm_fit(Fdf[f].to_numpy()) for f in Fdf}
        self.feats = list(Fdf)

    def transform(self, E, Fdf):
        Pc = self.pca.transform(E) / np.sqrt(self.pca.explained_variance_[None, :])
        Q = np.column_stack([qnorm(Fdf[f].to_numpy(), self.refs[f]) for f in self.feats])
        return np.column_stack([Pc, Q])


def fit_ridge(X, y):
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=ALPHAS).fit(X, y)


def cv_eval(E, Fdf, y, n_rep=5, k=10):
    """10 folds x 5 repeats: out-of-sample predictions -> Spearman rho and error SD (featurisation refitted inside each fold)."""
    from sklearn.model_selection import KFold
    preds = np.zeros((n_rep, len(y)))
    for r in range(n_rep):
        for tr, te in KFold(k, shuffle=True, random_state=r).split(E):
            fz = Featurizer(E[tr], Fdf.iloc[tr])
            m = fit_ridge(fz.transform(E[tr], Fdf.iloc[tr]), y[tr])
            preds[r, te] = m.predict(fz.transform(E[te], Fdf.iloc[te]))
    p = preds.mean(0)
    rho = pd.Series(p).corr(pd.Series(y), method="spearman")
    return float(rho), float(np.std(y - p)), p


def main():
    sys.stdout = Tee(OUT_TXT)
    need = ["clip_embeddings.npz", "video_features.csv", "isc_confirm_trials_explore.csv",
            "isc_confirm_trials_confirm.csv", "trials.csv"]
    miss = [f for f in need if not os.path.exists(os.path.join(HERE, f))]
    if miss:
        print("Missing: " + ", ".join(miss) + " (run steps 5, 7 and 13 first)")
        return
    Z = np.load(os.path.join(HERE, "clip_embeddings.npz"), allow_pickle=True)
    emb = pd.DataFrame(Z["emb"], index=list(Z["names"]))
    F = pd.read_csv(os.path.join(HERE, "video_features.csv"))
    F = F[F.error.isna()] if "error" in F else F
    fcols = [f for f in FEATS if f"{f}_10s" in F]
    F = F.set_index("video")[[f"{f}_10s" for f in fcols]]
    F.columns = fcols
    full = pd.read_csv(os.path.join(HERE, "trials.csv"), low_memory=False)
    full = full[full.usable == True]
    W = pd.concat([pd.read_csv(os.path.join(HERE, f"isc_confirm_trials_{t}.csv")) for t in ["explore", "confirm"]])
    mods = [m for m in MODS if m in W]
    agg = W.groupby("video")[mods].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    R = full.groupby("video")[["rating_arousal", "rating_valence"]].mean().rename(
        columns={"rating_arousal": "aro", "rating_valence": "val"})
    cat = full.groupby("video").default_emotion_label.agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else "?").rename("cat") \
        if "default_emotion_label" in full else pd.Series("?", index=R.index, name="cat")
    vids = [v for v in emb.index if v in F.index and v in R.index and v in agg.index]
    E = emb.loc[vids].to_numpy()
    Fd = F.loc[vids].astype(float)
    Fd = Fd.fillna(Fd.median())
    T = R.loc[vids].join(agg.loc[vids]).join(cat)
    print(f"Training clips: {len(vids)}; CLIP model {Z['model']}; low-level features: {len(fcols)}; synchrony signals: {', '.join(NAMES[m] for m in mods)}")

    targets = ["aro", "val"] + [f"{m}_mean" for m in mods] + [f"{m}_std" for m in mods]
    import build_predictor as _self          # so that pickle records the module name, not __main__ (app.py can then load it)
    fz = _self.Featurizer(E, Fd)
    X = fz.transform(E, Fd)
    models, cv = {}, {}
    print("\nCross-validation (out-of-sample, clip level):")
    for t in targets:
        y = T[t].to_numpy(float)
        ok = np.isfinite(y)
        rho, sd, _ = cv_eval(E[ok], Fd[ok], y[ok])
        models[t] = fit_ridge(X[ok], y[ok])
        cv[t] = dict(rho=rho, resid_sd=sd, mean=float(np.mean(y[ok])), sd=float(np.std(y[ok])))
        lab = {"aro": "Arousal", "val": "Valence"}.get(t) or f"{NAMES[t.split('_')[0]]} synchrony {'mean' if t.endswith('mean') else 'SD across viewers'}"
        print(f"  {lab:30s}: out-of-sample rho = {rho:+.2f}, prediction error SD = {sd:.3f} (SD across clips = {np.std(y[ok]):.3f})")

    bundle = dict(featurizer=fz, models=models, cv=cv, mods=mods, names=NAMES, feats=fcols, k_ref=K_REF,
                  clip_model=str(Z["model"]),
                  text={k[5:]: Z[k] for k in Z.files if k.startswith("text_")},
                  library=dict(videos=vids, emb=E.astype(np.float32), table=T.reset_index().rename(columns={"index": "video"})))
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(bundle, fh)
    print(f"\nSaved: {OUT_PKL} (clip-level aggregates only)\nNext: python app.py")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
