# -*- coding: utf-8 -*-
"""
Step 5, confirmatory analysis: exploration sample (the 120 pilot participants) + an independent confirmation sample (all other participants)

Requires: isc_main.py (pilot script; its loading and computing functions are reused), trials.csv, bdf_loader.py in the same folder

--- Pre-specified analysis plan (written before looking at the confirmation sample; translated from the original Chinese header) ---
  Primary test (H1): in the confirmation sample, clip-level mean horizontal eye-movement (HEOG) ISC correlates positively with clip mean arousal.
                  Spearman rho, one-sided permutation test (10,000 permutations), alpha = 0.05.
                  HEOG was chosen because it was the most reliable signal in the pilot (0.89) with the clearest effect.
  Secondary tests (H1): EEG, vertical eye movements, blinks, heart rate, EDA; same test, Holm correction.
  Specificity: is the arousal correlation larger than the valence correlation (bootstrap CI over clips of the difference)?
  Synchrony itself (H3): is matched minus mismatched ISC > 0 for each signal (Holm); respiration is the negative control, expected n.s.
  Individual level (H2): equivalence test with smallest effect of interest |r| = 0.05: if the 90% CI lies entirely within +/-0.05,
                  there is evidence of essentially no individual-level relation (not merely a failure to find one).
  Robustness (H1 only, confirmation sample):
      (1) exclude the neutral clips seen by everyone; (2) control the clip's default emotion category; (3) control audience size and mean presentation position;
      (4) reference groups of 10 / 20 viewers; (5) cohorts: fully random order (cohorts 1-2) vs blocked by emotion (cohorts 3-5);
      (6) EDA window extended to 15 s.
  Clip mean arousal in each sample uses only that sample's ratings, so the two samples are fully independent.

Outputs: isc_confirm_summary.txt, isc_confirm_figure.png, isc_confirm_results.csv (aggregate results, shareable)
      isc_confirm_cache_*.pkl, isc_confirm_trials_*.csv (trial-level data, keep local)
Usage:
    python isc_confirm.py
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
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isc_main as core  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\multimodal-eeg-emotion"
core.ROOT = ROOT
N_EXPLORE = int(os.environ.get("ISC_N_EXPLORE", 120))   # must equal the number of pilot participants
K_MAIN = int(os.environ.get("ISC_KREF", 15))
N_PERM = 10000
SESOI = 0.05
PRIMARY = "heog"
SECONDARY = ["eeg", "veog", "blink", "hr", "eda"]
N_WORKERS = core.N_WORKERS
OUT_TXT = os.path.join(HERE, "isc_confirm_summary.txt")
OUT_PNG = os.path.join(HERE, "isc_confirm_figure.png")
OUT_RES = os.path.join(HERE, "isc_confirm_results.csv")
RESULTS = []


def note(**kw):
    RESULTS.append(kw)


# ======================================================================
# Loading (worker process): reuse the pilot loader and additionally cut a 15-s EDA window
# ======================================================================
def eda15(job):
    import pyedflib
    pid, day, pre_path, cur_path, trials = job
    out = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from bdf_loader import uV_to_uS
        ch = core.record_map_channels(pre_path).get("gsr", [])
        if not ch:
            return out
        with pyedflib.EdfReader(pre_path) as r:
            sig, fs = r.readSignal(ch[0][0]), r.getSampleFrequency(ch[0][0])
        eda = core.bin_mean(uV_to_uS(sig), fs, core.FS_SLOW)
        for tid, t_pre, _ in trials:
            w = core.cut(eda, core.FS_SLOW, t_pre, 15.0)
            if w is not None and np.isfinite(w).mean() > 0.9:
                out[tid] = w.astype(np.float32)
    except Exception:
        pass
    return out


def process_job(job):
    out, info = core.process_session(job)
    for tid, w in eda15(job).items():
        if tid in out:
            out[tid]["eda15"] = w
    return out, info


def make_jobs(T):
    jobs = []
    for (pid, day), g in T.groupby(["pid", "day"]):
        pre = os.path.join(ROOT, "PREPROCESSED", pid, g.pre_file.iloc[0])
        cur = os.path.join(ROOT, "CURATED", pid, g.file.iloc[0]) if isinstance(g.file.iloc[0], str) else None
        trials = list(zip(g.trial_id, g.pre_seg_onset_s, g.seg_onset_s.where(g.in_segment == "full", np.nan)))
        jobs.append((pid, day, pre, cur, trials))
    return jobs


def extract(name, T, t0):
    key = hashlib.md5(json.dumps([sorted(map(str, T.pid.unique())), core.FS_EEG, core.FS_SLOW, core.FS_HR,
                                  core.FS_BLINK, core.WIN, "confirm-1"]).encode()).hexdigest()
    path = os.path.join(HERE, f"isc_confirm_cache_{name}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as fh:
                c = pickle.load(fh)
            if c.get("key") == key:
                print(f"[{name}] using cache {os.path.basename(path)}")
                return c["trial_data"], c["infos"]
        except Exception:
            pass
    jobs = make_jobs(T)
    print(f"[{name}] reading {len(jobs)} session days, {N_WORKERS} at a time...")
    data, infos, done = {}, [], 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(process_job, j) for j in jobs]
        for fu in as_completed(futs):
            out, info = fu.result()
            data.update(out)
            infos.append(info)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  done {done}/{len(jobs)} ({time.time() - t0:.0f} s)")
    try:
        with open(path, "wb") as fh:
            pickle.dump({"key": key, "trial_data": data, "infos": infos}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        print(f"Saving the cache failed (results are unaffected): {e}")
    return data, infos


# ======================================================================
# Statistics
# ======================================================================
def ranks(x):
    return pd.Series(x).rank().to_numpy()


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def perm_p(a, b, n=N_PERM, seed=0):
    """One-sided permutation test: is rho greater than 0?"""
    ra, rb = ranks(a), ranks(b)
    ra = (ra - ra.mean()) / ra.std()
    rb = (rb - rb.mean()) / rb.std()
    obs = float(np.mean(ra * rb))
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n // 1000):
        P = np.argsort(rng.random((1000, len(rb))), axis=1)
        cnt += int(np.sum((rb[P] * ra).mean(axis=1) >= obs))
    return (cnt + 1) / (n + 1)


def boot_videos(df, fn, n=1000, seed=0, q=(2.5, 97.5)):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        try:
            vals.append(fn(s))
        except Exception:
            pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (float(np.percentile(vals, q[0])), float(np.percentile(vals, q[1]))) if len(vals) > 50 else (np.nan, np.nan)


def partial_spearman(df, x, y, covars):
    """Regress the ranks of x and y on the covariates and correlate the residuals."""
    X = pd.get_dummies(df[covars], drop_first=True).astype(float) if covars else pd.DataFrame(index=df.index)
    A = np.column_stack([np.ones(len(df))] + ([X.to_numpy()] if X.shape[1] else []))
    rx, ry = ranks(df[x]), ranks(df[y])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_r(df, x, y, q=(5, 95), n=1000, seed=0):
    d = df[["pid", x, y]].dropna()
    if len(d) < 50:
        return np.nan, np.nan, np.nan
    r0 = float(np.corrcoef(d[x], d[y])[0, 1])
    gs = d.pid.unique()
    idx = {g: np.where(d.pid.to_numpy() == g)[0] for g in gs}
    xs, ys = d[x].to_numpy(), d[y].to_numpy()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(gs, len(gs))])
        bs.append(np.corrcoef(xs[pick], ys[pick])[0, 1])
    return r0, float(np.percentile(bs, q[0])), float(np.percentile(bs, q[1]))


def ridge_zs(df, feats, target, k=5, alpha=10.0, seed=0):
    d = df[["pid", target] + feats].dropna()
    if len(d) < 100 or not feats:
        return []
    rng = np.random.default_rng(seed)
    pids = d.pid.unique()
    fold = {p: i % k for i, p in enumerate(rng.permutation(pids))}
    X, y, f = d[feats].to_numpy(float), d[target].to_numpy(float), d.pid.map(fold).to_numpy()
    pred = np.full(len(d), np.nan)
    for i in range(k):
        tr, te = f != i, f == i
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = ((X[tr] - mu) / sd)
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
        pred[te] = ((X[te] - mu) / sd) @ w + y[tr].mean()
    d = d.assign(pred=pred)
    zs = []
    for _, g in d.groupby("pid"):
        if len(g) >= 6 and g.pred.std() > 0 and g[target].std() > 0:
            zs.append(np.arctanh(np.clip(np.corrcoef(g.pred, g[target])[0, 1], -0.999, 0.999)))
    return zs


# ======================================================================
# Full analysis of one sample
# ======================================================================
def analyse(name, T, full_s, data, infos, detailed):
    series = {m: {} for m in core.MODS if m != "eeg"}
    eeg, eda_15, mags = {}, {}, []
    for tid, d in data.items():
        for m in series:
            if m in d:
                series[m][tid] = d[m]
        if "eeg" in d:
            eeg[tid] = d["eeg"]
        if "eda15" in d:
            eda_15[tid] = d["eda15"]
        mags.append({"trial_id": tid, **d.get("mag", {})})
    I = pd.DataFrame(infos)
    print(f"[{name}] participants {T.pid.nunique()}, trials {len(T):,}, clips {T.video.nunique()}; "
          f"session days that failed to load {int(I.error.notna().sum()) if 'error' in I else 0}")
    proj, use = core.eeg_components(T, eeg)
    core.K_REF, core.MIN_VIEWERS = K_MAIN, K_MAIN + 1
    R = core.isc_table(T, series, np.random.default_rng(1), proj, use)
    R = R.merge(T[["trial_id", "pid", "video", "cohort"]], on="trial_id")
    vm = full_s.groupby("video")[["rating_arousal", "rating_valence"]].mean()
    vinfo = T.groupby("video").agg(category=("default_emotion_label", lambda s: s.mode().iloc[0] if len(s.mode()) else "?"),
                                   n_view=("pid", "nunique"), order=("order_in_session", "mean"))
    mods = [m for m in core.MODS if m in set(R.modality)]
    out = {"R": R, "mods": mods, "vm": vm, "vinfo": vinfo}

    # ---------- H3 synchrony ----------
    core.section(f"[{name}] A. Does each signal synchronise? (matched - mismatched, averaged per clip; one-sided, Holm-corrected)")
    sync, pv_sync = {}, []
    for m in mods:
        pvv = R[R.modality == m].groupby("video")[["isc", "isc_null"]].mean()
        diff = (pvv.isc - pvv.isc_null).to_numpy()
        lo, hi = core.boot_ci(diff)
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        from scipy.stats import t as tdist
        p = float(tdist.sf(t, len(diff) - 1))
        sync[m] = dict(diff=diff.mean(), lo=lo, hi=hi, p=p, match=pvv.isc.mean(), null=pvv.isc_null.mean())
        pv_sync.append(p)
    adj = holm([sync[m]["p"] for m in mods])
    for m, pa in zip(mods, adj):
        s = sync[m]
        print(f"  {core.NAMES[m]:10s}: matched {s['match']:.3f}, mismatched {s['null']:.3f}, difference {s['diff']:.3f} "
              f"[{s['lo']:.3f}, {s['hi']:.3f}], corrected p = {pa:.2g}")
        note(sample=name, section="synchrony", modality=m, estimate=s["diff"], lo=s["lo"], hi=s["hi"], p_holm=pa)
    out["sync"] = sync

    # ---------- reliability ----------
    rel = {}
    rng2 = np.random.default_rng(2)
    for m in mods:
        d = R[R.modality == m]
        rs = []
        for _ in range(50):
            ps = d.pid.unique()
            half = set(rng2.choice(ps, len(ps) // 2, replace=False))
            j = pd.concat([d[d.pid.isin(half)].groupby("video").isc.mean(),
                           d[~d.pid.isin(half)].groupby("video").isc.mean()], axis=1).dropna()
            if len(j) > 5:
                rs.append(j.corr(method="spearman").iloc[0, 1])
        r = float(np.nanmean(rs)) if rs else np.nan
        rel[m] = 2 * r / (1 + r) if np.isfinite(r) else np.nan
    print("  Clip-level reliability (projected to all viewers): " + ", ".join(f"{core.NAMES[m]} {rel[m]:.2f}" for m in mods))
    out["rel"] = rel

    # ---------- H1 ----------
    core.section(f"[{name}] B. H1 clip level: do clips with stronger synchrony have higher mean arousal? (one-sided permutation test)")
    V = {}
    h1 = {}
    for m in mods:
        d = R[R.modality == m].assign(spec=lambda x: x.isc - x.isc_null)
        pvv = d.groupby("video")[["isc", "spec"]].mean().join(vm, how="inner").join(vinfo, how="left").dropna(
            subset=["isc", "rating_arousal"])
        V[m] = pvv
        rho = spearman(pvv.isc, pvv.rating_arousal)
        ci = boot_videos(pvv, lambda s: spearman(s.isc, s.rating_arousal), seed=3)
        p = perm_p(pvv.isc, pvv.rating_arousal, seed=4)
        rho_v = spearman(pvv.isc, pvv.rating_valence)
        ci_d = boot_videos(pvv, lambda s: spearman(s.isc, s.rating_arousal) - spearman(s.isc, s.rating_valence), seed=5)
        rho_s = spearman(pvv.spec, pvv.rating_arousal)
        h1[m] = dict(rho=rho, lo=ci[0], hi=ci[1], p=p, rho_val=rho_v, d_lo=ci_d[0], d_hi=ci_d[1], rho_spec=rho_s, n=len(pvv))
    sec = [m for m in SECONDARY if m in h1]
    adj = dict(zip(sec, holm([h1[m]["p"] for m in sec])))
    for m in mods:
        h = h1[m]
        tag = "primary test" if m == PRIMARY else ("secondary, Holm-corrected p = %.2g" % adj[m] if m in adj else "control")
        print(f"  {core.NAMES[m]:10s}: rho = {h['rho']:.3f} [{h['lo']:.3f}, {h['hi']:.3f}], p = {h['p']:.2g} ({tag}); "
              f"clip-specific part rho = {h['rho_spec']:.3f}; with valence rho = {h['rho_val']:.3f}; "
              f"arousal - valence difference [{h['d_lo']:.3f}, {h['d_hi']:.3f}] ({h['n']} clips)")
        note(sample=name, section="H1", modality=m, estimate=h["rho"], lo=h["lo"], hi=h["hi"], p=h["p"],
             p_holm=adj.get(m, np.nan), rho_valence=h["rho_val"], diff_lo=h["d_lo"], diff_hi=h["d_hi"], rho_specific=h["rho_spec"])
    out["h1"], out["V"], out["h1_adj"] = h1, V, adj

    # ---------- H2 ----------
    core.section(f"[{name}] C. H2 individual level: equivalence test (does the 90% CI lie entirely within +/-{SESOI}?)")
    W = R.pivot_table(index="trial_id", columns="modality", values="isc")
    W = W.join(T.set_index("trial_id")[["pid", "video", "rating_arousal", "rating_valence"]], how="inner").reset_index()
    for col in ["rating_arousal", "rating_valence"]:
        s_ = full_s.groupby("video")[col].agg(["sum", "count"])
        o_ = full_s.groupby(["pid", "video"])[col].agg(["sum", "count"])
        mi = pd.MultiIndex.from_arrays([W.pid.to_numpy(), W.video.to_numpy()])
        tot = W.video.map(s_["sum"]).to_numpy() - o_["sum"].reindex(mi).to_numpy()
        cnt = W.video.map(s_["count"]).to_numpy() - o_["count"].reindex(mi).to_numpy()
        with np.errstate(all="ignore"):
            W[col + "_dev"] = W[col].to_numpy() - np.where(cnt > 0, tot / cnt, np.nan)
        W[col + "_dev_cc"] = W[col + "_dev"] - W.groupby("pid")[col + "_dev"].transform("mean")
    M = pd.DataFrame(mags).set_index("trial_id")
    W = W.join(M, on="trial_id")
    feats_s, feats_m = [], []
    for m in mods:
        W[m + "_c"] = W[m] - W.groupby("video")[m].transform("mean")
        W[m + "_cc"] = W[m + "_c"] - W.groupby("pid")[m + "_c"].transform("mean")
        feats_s.append(m)
    for f in core.MAG:
        if f in W and W[f].notna().sum() > 100:
            W[f + "_c"] = W[f] - W.groupby("video")[f].transform("mean")
            W[f + "_cc"] = W[f + "_c"] - W.groupby("pid")[f + "_c"].transform("mean")
            feats_m.append(f)
    h2 = []
    for kind, lst, lab in [("sync", feats_s, core.NAMES), ("magnitude", feats_m, core.MAG)]:
        for f in lst:
            r, lo, hi = cluster_r(W, f + "_cc", "rating_arousal_dev_cc", seed=6)
            eq = (lo > -SESOI) and (hi < SESOI)
            h2.append((kind, f, r, lo, hi, eq))
            print(f"  {'synchrony' if kind == 'sync' else 'magnitude'} - {lab[f]:20s}: r = {r:.3f}, 90% CI [{lo:.3f}, {hi:.3f}] -> "
                  f"{'equivalent to 0 (|r| < %.2f)' % SESOI if eq else 'equivalence not established'}")
            note(sample=name, section="H2", modality=f, kind=kind, estimate=r, lo=lo, hi=hi, equivalent=eq)
    for lab, feats in [("synchrony features", [m + "_c" for m in feats_s]), ("magnitude features", [f + "_c" for f in feats_m]),
                       ("both combined", [m + "_c" for m in feats_s] + [f + "_c" for f in feats_m])]:
        zs = ridge_zs(W, feats, "rating_arousal_dev")
        if len(zs) >= 10:
            rng = np.random.default_rng(8)
            bs = [np.mean(np.array(zs)[rng.integers(0, len(zs), len(zs))]) for _ in range(1000)]
            r, lo, hi = np.tanh(np.mean(zs)), np.tanh(np.percentile(bs, 5)), np.tanh(np.percentile(bs, 95))
            eq = (lo > -SESOI) and (hi < SESOI)
            print(f"  cross-validated prediction - {lab}: r = {r:.3f}, 90% CI [{lo:.3f}, {hi:.3f}] -> {'equivalent to 0' if eq else 'equivalence not established'}"
                  f" ({len(zs)} test participants)")
            h2.append(("cv", lab, r, lo, hi, eq))
            note(sample=name, section="H2", modality=lab, kind="cv", estimate=r, lo=lo, hi=hi, equivalent=eq)
    out["h2"], out["W"] = h2, W

    if not detailed:
        return out

    # ---------- robustness ----------
    core.section(f"[{name}] D. H1 robustness checks (each row: clip-level Spearman rho with 95% CI)")
    rob = []

    def add(label, m, df, fn):
        if df is None or len(df) < 20:
            print(f"  {label:44s} - {core.NAMES[m]}: too few clips, skipped")
            return
        rho = fn(df)
        lo, hi = boot_videos(df, fn, seed=9)
        rob.append((label, m, rho, lo, hi, len(df)))
        print(f"  {label:44s} - {core.NAMES[m]:10s}: rho = {rho:.3f} [{lo:.3f}, {hi:.3f}] ({len(df)} clips)")
        note(sample=name, section="robustness", check=label, modality=m, estimate=rho, lo=lo, hi=hi, n_videos=len(df))

    focus = [PRIMARY] + [m for m in SECONDARY if m in h1 and adj.get(m, 1) < 0.05]
    for m in focus:
        df = V[m]
        sp = lambda s: spearman(s.isc, s.rating_arousal)
        add("original result", m, df, sp)
        add("(1) without neutral clips", m, df[df.category.astype(str).str.lower() != "neutral"], sp)
        add("(2) controlling emotion category", m, df, lambda s: partial_spearman(s, "isc", "rating_arousal", ["category"]))
        add("(3) controlling audience size and position", m, df.dropna(subset=["n_view", "order"]),
            lambda s: _partial_cont(s, ["n_view", "order"]))
    # (4) reference group size
    for k in [max(5, K_MAIN - 5), K_MAIN + 5]:
        core.K_REF, core.MIN_VIEWERS = k, k + 1
        series_k = {m: series[m] for m in series}
        Rk = with_video(core.isc_table(T, series_k, np.random.default_rng(11), proj, use), T)
        for m in focus:
            d = Rk[Rk.modality == m].groupby("video").isc.mean().to_frame().join(vm, how="inner").dropna()
            add(f"(4) reference group {k} viewers", m, d, lambda s: spearman(s.isc, s.rating_arousal))
    # (5) cohorts
    core.K_REF, core.MIN_VIEWERS = max(5, K_MAIN - 5), max(5, K_MAIN - 5) + 1
    for lab, cohorts in [("(5) cohorts 1-2 (random order)", [1, 2]), ("(5) cohorts 3-5 (blocked order)", [3, 4, 5])]:
        Ts = T[T.cohort.isin(cohorts)]
        if Ts.pid.nunique() < 20:
            print(f"  {lab}: too few participants, skipped")
            continue
        Rs = with_video(core.isc_table(Ts, {m: {t: v for t, v in series[m].items()} for m in series},
                                       np.random.default_rng(12), proj, use), Ts)
        vms = full_s[full_s.cohort.isin(cohorts)].groupby("video")[["rating_arousal"]].mean()
        for m in focus:
            d = Rs[Rs.modality == m].groupby("video").isc.mean().to_frame().join(vms, how="inner").dropna()
            add(lab, m, d, lambda s: spearman(s.isc, s.rating_arousal))
    # (6) 15-s EDA window
    core.K_REF, core.MIN_VIEWERS = K_MAIN, K_MAIN + 1
    if len(eda_15) > 100:
        mods_bak = core.MODS
        core.MODS = ["eda"]
        Re = with_video(core.isc_table(T, {"eda": eda_15}, np.random.default_rng(13), None, None), T)
        core.MODS = mods_bak
        d = Re.groupby("video")[["isc", "isc_null"]].mean()
        diff = (d.isc - d.isc_null).to_numpy()
        if len(diff):
            lo, hi = core.boot_ci(diff)
            print(f"  (6) EDA 15-s window: clip-specific synchrony {diff.mean():.3f} [{lo:.3f}, {hi:.3f}]")
        d = d.join(vm, how="inner").dropna()
        add("(6) EDA 15-s window", "eda", d, lambda s: spearman(s.isc, s.rating_arousal))
    out["rob"] = rob
    return out


def with_video(Rx, T):
    """isc_table results carry only trial_id; add the clip name (returns an empty table if there are no results)."""
    if Rx is None or Rx.empty:
        return pd.DataFrame(columns=["trial_id", "modality", "isc", "isc_null", "video"])
    return Rx.merge(T[["trial_id", "video"]], on="trial_id")


def _partial_cont(df, covs):
    A = np.column_stack([np.ones(len(df))] + [ranks(df[c]) for c in covs])
    rx, ry = ranks(df["isc"]), ranks(df["rating_arousal"])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


# ======================================================================
def main():
    sys.stdout = core.Tee(OUT_TXT)
    t0 = time.time()
    print(f"Data root: {ROOT}")
    for need in ["bdf_loader.py", "trials.csv", "isc_main.py"]:
        if not os.path.exists(os.path.join(HERE, need)):
            print(f"{need} not found; put it in the script folder.")
            return
    plan = __doc__.split("--- Pre-specified analysis plan")[1].split("Outputs:")[0]
    print("--- Pre-specified analysis plan" + plan.rstrip())
    full = pd.read_csv(os.path.join(HERE, "trials.csv"))
    full = full[full.usable == True].copy()
    T = full[(full.pre_in_segment == "full") & full.pre_file.notna()].copy()
    T["trial_id"] = np.arange(len(T))
    # identical sampling to the pilot, so the exploration sample is exactly the same 120 participants
    allp = np.array(sorted(T.pid.unique()))
    explore = set(np.random.default_rng(core.SEED).choice(allp, size=min(N_EXPLORE, len(allp)), replace=False))
    confirm = set(allp) - explore
    print(f"Exploration sample {len(explore)} participants (the pilot), confirmation sample {len(confirm)}; no overlap.")

    res = {}
    for name, ps, detailed in [("Exploration sample", explore, False), ("Confirmation sample", confirm, True)]:
        Ts = T[T.pid.isin(ps)].copy()
        data, infos = extract("explore" if name == "Exploration sample" else "confirm", Ts, t0)
        res[name] = analyse(name, Ts, full[full.pid.isin(ps)], data, infos, detailed)

    # ---------- conclusions ----------
    core.section("E. Conclusions (based on the confirmation sample)")
    c, e = res["Confirmation sample"], res["Exploration sample"]
    h = c["h1"].get(PRIMARY)
    if h:
        ok = h["p"] < 0.05
        print(f"  Primary test (HEOG, confirmation sample): rho = {h['rho']:.3f} [{h['lo']:.3f}, {h['hi']:.3f}], one-sided p = {h['p']:.2g} -> "
              f"{'replicated in an independent sample' if ok else 'not replicated in an independent sample'}"
              f" (exploration sample rho = {e['h1'][PRIMARY]['rho']:.3f})")
    sig2 = [core.NAMES[m] for m, p in c["h1_adj"].items() if p < 0.05]
    print(f"  Secondary tests significant after Holm correction: {', '.join(sig2) if sig2 else 'none'}")
    spec = [core.NAMES[m] for m in c["mods"] if m != "resp" and c["h1"][m]["d_lo"] > 0]
    print(f"  Arousal correlation clearly larger than valence correlation (specificity): {', '.join(spec) if spec else 'none'}")
    eqs = [x for x in c["h2"] if x[5]]
    print(f"  Individual level: {len(eqs)}/{len(c['h2'])} tests equivalent to 0 (|r| < {SESOI})")
    rs = c["sync"].get("resp")
    if rs:
        print(f"  Respiration (negative control) clip-specific synchrony {rs['diff']:.3f} [{rs['lo']:.3f}, {rs['hi']:.3f}]")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    for name, r in res.items():
        tag = "explore" if name == "Exploration sample" else "confirm"
        keep = ["trial_id", "pid", "video"] + [m for m in r["mods"]] + ["rating_arousal_dev", "rating_valence_dev"]
        r["W"][[k for k in keep if k in r["W"]]].to_csv(os.path.join(HERE, f"isc_confirm_trials_{tag}.csv"),
                                                        index=False, encoding="utf-8-sig")
    try:
        make_figure(res)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as ex:
        print(f"\nPlotting failed (results are unaffected): {ex}")
    print(f"Aggregate results table (shareable): {OUT_RES}")
    print(f"Total time {time.time() - t0:.0f} s. Summary saved to: {OUT_TXT}")


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    EN = core.EN
    c, e = res["Confirmation sample"], res["Exploration sample"]
    mods = c["mods"]
    fig, ax = plt.subplots(2, 3, figsize=(19, 10.5))
    # A synchrony
    a = ax[0, 0]
    x = np.arange(len(mods))
    for off, rr, col, lab in [(-0.18, e, "lightgray", "exploration"), (0.18, c, "tab:blue", "confirmation")]:
        s = rr["sync"]
        a.bar(x + off, [s[m]["diff"] for m in mods], 0.36, color=col, label=lab,
              yerr=np.array([[s[m]["diff"] - s[m]["lo"], s[m]["hi"] - s[m]["diff"]] for m in mods]).T, capsize=2)
    a.axhline(0, c="k", lw=0.6)
    a.set_xticks(x, [EN[m] for m in mods])
    a.set_ylabel("ISC: matched − mismatched (95% CI)")
    a.set_title("A. Video-specific synchrony (Resp = negative control)")
    a.legend(fontsize=8)
    # B reliability
    a = ax[0, 1]
    a.bar(x - 0.18, [e["rel"][m] for m in mods], 0.36, color="lightgray", label="exploration")
    a.bar(x + 0.18, [c["rel"][m] for m in mods], 0.36, color="tab:green", label="confirmation")
    a.axhline(0.5, c="k", lw=0.6, ls="--")
    a.set_xticks(x, [EN[m] for m in mods])
    a.set_ylabel("split-half reliability (Spearman–Brown)")
    a.set_title("B. Reliability of each video's synchrony score")
    a.legend(fontsize=8)
    # C primary test scatter
    a = ax[0, 2]
    pv = c["V"][PRIMARY]
    a.scatter(pv.isc, pv.rating_arousal, s=12, alpha=0.7)
    h = c["h1"][PRIMARY]
    a.set_xlabel(f"mean {EN[PRIMARY]} ISC of the video (confirmation sample)")
    a.set_ylabel("mean arousal rating of the video")
    a.set_title(f"C. Primary test: rho = {h['rho']:.2f} [{h['lo']:.2f}, {h['hi']:.2f}], one-sided p = {h['p']:.2g}")
    # D H1 forest plot (arousal vs valence)
    a = ax[1, 0]
    y = np.arange(len(mods))[::-1]
    for off, rr, col, lab in [(0.15, e, "gray", "exploration · arousal"), (-0.15, c, "tab:blue", "confirmation · arousal")]:
        for yi, m in zip(y, mods):
            hh = rr["h1"][m]
            a.plot([hh["lo"], hh["hi"]], [yi + off] * 2, c=col, lw=2)
            a.plot(hh["rho"], yi + off, "o", c=col, label=lab if m == mods[0] else None)
    for yi, m in zip(y, mods):
        a.plot(c["h1"][m]["rho_val"], yi - 0.15, "x", c="tab:red", label="confirmation · valence" if m == mods[0] else None)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [EN[m] for m in mods])
    a.set_xlabel("Spearman rho with video mean rating (95% CI)")
    a.set_title("D. H1 by signal: arousal (o) vs valence (x)")
    a.legend(fontsize=7, loc="lower right")
    # E robustness
    a = ax[1, 1]
    rob = c.get("rob", [])
    en_lab = {"original result": "original", "(1) without neutral clips": "no neutral videos", "(2) controlling emotion category": "control category",
              "(3) controlling audience size and position": "control n viewers + order", "(5) cohorts 1-2 (random order)": "cohorts 1-2 (random order)",
              "(5) cohorts 3-5 (blocked order)": "cohorts 3-5 (blocked)", "(6) EDA 15-s window": "EDA 15-s window"}
    yy = np.arange(len(rob))[::-1]
    cols = {m: plt.cm.tab10(i) for i, m in enumerate(core.MODS)}
    for yi, (lab, m, rho, lo, hi, n) in zip(yy, rob):
        a.plot([lo, hi], [yi, yi], c=cols[m], lw=2)
        a.plot(rho, yi, "o", c=cols[m])
    a.axvline(0, c="k", lw=0.6)
    def lab_en(l):
        if l.startswith("(4) reference group"):
            return "reference K=" + l.replace("(4) reference group", "").replace("viewers", "").strip()
        return en_lab.get(l, l)
    a.set_yticks(yy, [f"{EN[m]} · {lab_en(l)}" for l, m, *_ in rob], fontsize=7)
    a.set_xlabel("Spearman rho with video mean arousal (95% CI)")
    a.set_title("E. Robustness of H1 (confirmation sample)")
    # F H2 equivalence
    a = ax[1, 2]
    h2 = c["h2"]
    yy = np.arange(len(h2))[::-1]
    en_mag = {"theta": "theta power", "alpha": "alpha power", "beta": "beta power", "blinks": "blink count",
              "heog_sd": "eye-movement size", "hr_change": "HR change", "scr": "SCR amplitude", "resp_sd": "resp size"}
    labs = []
    for yi, (kind, f, r, lo, hi, eq) in zip(yy, h2):
        col = {"sync": "tab:blue", "magnitude": "tab:orange", "cv": "tab:red"}[kind]
        a.plot([lo, hi], [yi, yi], c=col, lw=2)
        a.plot(r, yi, "o", c=col)
        labs.append({"sync": f"sync: {EN.get(f, f)}", "magnitude": f"magnitude: {en_mag.get(f, f)}",
                     "cv": {"synchrony features": "CV: synchrony", "magnitude features": "CV: magnitude", "both combined": "CV: both"}.get(f, f)}[kind])
    a.axvspan(-SESOI, SESOI, color="green", alpha=0.08)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(yy, labs, fontsize=7)
    a.set_xlabel(f"r with arousal deviation (90% CI); green band = ±{SESOI} equivalence bounds")
    a.set_title("F. H2 individual level (confirmation sample)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
