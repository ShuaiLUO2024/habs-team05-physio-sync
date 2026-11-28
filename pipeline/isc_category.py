# -*- coding: utf-8 -*-
"""
Step 6, follow-up analysis: the effects weaken after controlling emotion category; is that confounding or over-control?

Uses only results already saved by the confirmatory analysis; no recordings are re-read and it runs in seconds.
Requires (same folder): trials.csv, isc_confirm_trials_confirm.csv, isc_confirm_trials_explore.csv

Three questions:
  A. How much of the clip mean arousal does emotion category explain? (the more it explains, the more arousal
     variance is removed together with category)
  B. A quantitative test of over-control:
      if synchrony relates to category only through arousal (category -> arousal -> synchrony), then after
      controlling category the expected partial correlation = rho x sqrt(1 - R2) / sqrt(1 - rho2 x R2), where rho is the
      original correlation and R2 the share of arousal variance explained by category.
      observed partial ~ expected -> the drop is explained by over-control;
      observed partial clearly smaller -> category also affects synchrony through routes other than arousal (confounding).
      Also checked: whether category explains more synchrony variance than expected through arousal alone (rho2 x R2).
  C. Correlations within each emotion category, pooled with a random-effects model (with between-category heterogeneity).
  The main results use the pooled sample (both samples' viewers together, more precise clip estimates); the
  confirmation and exploration samples are listed separately as checks.
Everything is rank-based (consistent with the Spearman tests); CIs are bootstrapped over clips (2000 resamples).

Outputs: isc_category_summary.txt, isc_category_figure.png, isc_category_results.csv (aggregate results, shareable)
Usage: python isc_category.py
"""
import os
import sys
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
N_BOOT = 2000
MIN_VIDEOS_PER_CAT = 8
MODS = ["eeg", "heog", "veog", "blink", "hr", "eda", "resp"]
NAMES = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "Blinks", "hr": "Heart rate", "eda": "EDA", "resp": "Respiration"}
EN = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "blink", "hr": "HR", "eda": "EDA", "resp": "Resp"}
OUT_TXT = os.path.join(HERE, "isc_category_summary.txt")
OUT_PNG = os.path.join(HERE, "isc_category_figure.png")
OUT_RES = os.path.join(HERE, "isc_category_results.csv")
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


# ---------------- rank-based statistics ----------------
def rk(x):
    return pd.Series(np.asarray(x)).rank().to_numpy()


def spearman(a, b):
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def dummies(cat):
    return pd.get_dummies(pd.Series(np.asarray(cat)), drop_first=True).to_numpy(float)


def r2_cat(y, cat):
    """Share of the variance of rank(y) explained by category (one factor; adjusted R2 removes what many categories explain by chance; chance level about 0)."""
    r = rk(y)
    A = np.column_stack([np.ones(len(r)), dummies(cat)])
    res = r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
    r2 = 1 - res.var() / r.var()
    n, k = len(r), A.shape[1]
    return float(1 - (1 - r2) * (n - 1) / max(n - k, 1))


def partial(a, b, cat):
    A = np.column_stack([np.ones(len(a)), dummies(cat)])
    ra, rb = rk(a), rk(b)
    ea = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    eb = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    return float(np.corrcoef(ea, eb)[0, 1])


def expected_partial(rho, r2):
    return rho * np.sqrt(max(1 - r2, 0)) / np.sqrt(max(1 - rho ** 2 * r2, 1e-9))


def quantities(df):
    rho = spearman(df.isc, df.aro)
    r2a = r2_cat(df.aro, df.cat)
    r2i = r2_cat(df.isc, df.cat)
    par = partial(df.isc, df.aro, df.cat)
    exp = expected_partial(rho, r2a)
    return dict(rho=rho, r2_aro=r2a, r2_isc=r2i, r2_isc_exp=rho ** 2 * r2a, partial=par, expected=exp, gap=par - exp)


def boot(df, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        if s.cat.nunique() < df.cat.nunique():
            continue
        try:
            rows.append(quantities(s))
        except Exception:
            pass
    B = pd.DataFrame(rows)
    return {k: (float(B[k].quantile(0.025)), float(B[k].quantile(0.975))) for k in B}


def meta(df, min_n=MIN_VIDEOS_PER_CAT):
    """Spearman rho within each category -> Fisher z (variance 1.06/(n-3)) -> fixed- and random-effects (DerSimonian-Laird) pooling."""
    rows = []
    for c, g in df.groupby("cat"):
        if len(g) >= min_n and g.isc.nunique() > 2 and g.aro.nunique() > 2:
            r = spearman(g.isc, g.aro)
            rows.append(dict(cat=c, n=len(g), rho=r, z=np.arctanh(np.clip(r, -0.999, 0.999)), v=1.06 / (len(g) - 3),
                             sd_aro=float(g.aro.std())))
    C = pd.DataFrame(rows)
    if len(C) < 2:
        return C, None
    w = 1 / C.v
    z_fe = float((w * C.z).sum() / w.sum())
    Q = float((w * (C.z - z_fe) ** 2).sum())
    k = len(C)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (C.v + tau2)
    z_re = float((ws * C.z).sum() / ws.sum())
    se_re = float(1 / np.sqrt(ws.sum()))
    se_fe = float(1 / np.sqrt(w.sum()))
    from scipy.stats import norm
    out = dict(k=k, n_videos=int(C.n.sum()),
               fe=np.tanh(z_fe), fe_lo=np.tanh(z_fe - 1.96 * se_fe), fe_hi=np.tanh(z_fe + 1.96 * se_fe),
               re=np.tanh(z_re), re_lo=np.tanh(z_re - 1.96 * se_re), re_hi=np.tanh(z_re + 1.96 * se_re),
               p_re=float(norm.sf(z_re / se_re)), Q=Q, I2=max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0, tau2=tau2,
               mde=float(np.tanh(2.49 * se_re)))
    return C, out


def video_table(W, full, cats):
    pids = set(W.pid)
    vm = full[full.pid.isin(pids)].groupby("video")[["rating_arousal", "rating_valence"]].mean()
    mods = [m for m in MODS if m in W]
    V = W.groupby("video")[mods].mean().join(vm, how="inner").join(cats, how="left")
    return V.rename(columns={"rating_arousal": "aro", "rating_valence": "val"}), mods, len(pids)


def main():
    sys.stdout = Tee(OUT_TXT)
    need = ["trials.csv", "isc_confirm_trials_confirm.csv", "isc_confirm_trials_explore.csv"]
    for f in need:
        if not os.path.exists(os.path.join(HERE, f)):
            print(f"Missing {f}: run isc_confirm.py first and keep this script in the same folder.")
            return
    full = pd.read_csv(os.path.join(HERE, "trials.csv"))
    full = full[full.usable == True]
    cats = full.groupby("video").default_emotion_label.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "?").rename("cat")
    Wc = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_confirm.csv"))
    We = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_explore.csv"))
    samples = {}
    # pooled sample: the two samples' viewers do not overlap; pooling their trials gives more precise clip-level estimates.
    # This is an exploratory follow-up to the formal test: conclusions use the pooled sample, the two samples are checks.
    for name, W in [("Pooled sample", pd.concat([Wc, We], ignore_index=True)), ("Confirmation sample", Wc), ("Exploration sample", We)]:
        V, mods, n = video_table(W, full, cats)
        samples[name] = (V.dropna(subset=["aro", "cat"]), mods, n)
    V, mods, n = samples["Pooled sample"]

    section("0. Emotion categories (pooled sample, by clip)")
    g = V.groupby("cat").aro.agg(["count", "mean", "std"])
    print("  Category: number of clips, mean arousal, SD of arousal within category")
    for c, r in g.sort_values("mean").iterrows():
        print(f"    {str(c):12s}: {int(r['count']):3d} clips, mean {r['mean']:.2f}, SD {r['std']:.2f}")
    print(f"  SD of arousal across all clips: {V.aro.std():.2f}")

    res = {}
    for name, (Vs, mods_s, n_s) in samples.items():
        section(f"A-B [{name}, {n_s} participants, {len(Vs)} clips] How much does category explain? Does the drop match over-control?")
        print("  Expected partial = the correlation that should remain after controlling category if synchrony relates to category only through arousal.")
        print("  Gap = observed partial - expected partial; a CI containing 0 means the drop is fully explained by over-control.")
        r2a = r2_cat(Vs.aro, Vs.cat)
        r2v = r2_cat(Vs.val, Vs.cat)
        ci_a = boot(Vs.assign(isc=Vs.aro), seed=1)["r2_aro"]
        print(f"  Emotion category explains {r2a:.0%} of clip mean arousal (95% CI {ci_a[0]:.0%}-{ci_a[1]:.0%}) and {r2v:.0%} of mean valence"
              f" (adjusted R2; chance level about 0)")
        RESULTS.append(dict(sample=name, section="R2_category", modality="arousal", estimate=r2a, lo=ci_a[0], hi=ci_a[1]))
        RESULTS.append(dict(sample=name, section="R2_category", modality="valence", estimate=r2v))
        res[name] = {"r2a": r2a, "ci_a": ci_a, "q": {}, "meta": {}}
        for m in mods_s:
            df = Vs[[m, "aro", "cat"]].rename(columns={m: "isc"}).dropna()
            q = quantities(df)
            ci = boot(df, seed=2)
            res[name]["q"][m] = (q, ci)
            verdict = ("consistent with over-control" if ci["gap"][0] <= 0 <= ci["gap"][1] else
                       ("partial smaller than expected: possible category confounding" if ci["gap"][1] < 0 else "partial larger than expected"))
            print(f"  {NAMES[m]:10s}: original rho = {q['rho']:.3f}; controlling category {q['partial']:.3f} [{ci['partial'][0]:.3f}, {ci['partial'][1]:.3f}]; "
                  f"expected {q['expected']:.3f}; gap {q['gap']:+.3f} [{ci['gap'][0]:+.3f}, {ci['gap'][1]:+.3f}] -> {verdict}")
            print(f"         synchrony variance explained by category {q['r2_isc']:.1%} [{ci['r2_isc'][0]:.1%}, {ci['r2_isc'][1]:.1%}], "
                  f"expected through arousal alone {q['r2_isc_exp']:.1%}")
            RESULTS.append(dict(sample=name, section="overcontrol", modality=m, rho=q["rho"], partial=q["partial"],
                                partial_lo=ci["partial"][0], partial_hi=ci["partial"][1], expected=q["expected"],
                                gap=q["gap"], gap_lo=ci["gap"][0], gap_hi=ci["gap"][1], r2_isc=q["r2_isc"],
                                r2_isc_lo=ci["r2_isc"][0], r2_isc_hi=ci["r2_isc"][1], r2_isc_expected=q["r2_isc_exp"]))

        section(f"C [{name}] correlations within each emotion category, pooled (random effects; at least {MIN_VIDEOS_PER_CAT} clips per category)")
        for m in mods_s:
            df = Vs[[m, "aro", "cat"]].rename(columns={m: "isc"}).dropna()
            C, out = meta(df)
            res[name]["meta"][m] = (C, out)
            if out is None:
                print(f"  {NAMES[m]}: too few eligible categories")
                continue
            per = ", ".join(f"{c} {r:+.2f}" for c, r in zip(C.cat, C.rho))
            print(f"  {NAMES[m]:10s}: pooled rho = {out['re']:.3f} [{out['re_lo']:.3f}, {out['re_hi']:.3f}], one-sided p = {out['p_re']:.2g}; "
                  f"between-category heterogeneity I2 = {out['I2']:.0%}; minimum detectable effect ~ {out['mde']:.2f}"
                  f" ({out['k']} categories, {out['n_videos']} clips)")
            print(f"         per category: {per}")
            RESULTS.append(dict(sample=name, section="within_category_meta", modality=m, estimate=out["re"], lo=out["re_lo"],
                                hi=out["re_hi"], p=out["p_re"], I2=out["I2"], k=out["k"], fixed=out["fe"]))

    section("D. Summary (pooled sample; exploratory follow-up)")
    rv = res["Pooled sample"]
    print(f"  Emotion category explains {rv['r2a']:.0%} of clip arousal. Controlling category removes this part of the arousal differences,")
    print(f"  so even if synchrony were driven purely by arousal, the correlation would drop from rho to about rho x {np.sqrt(1 - rv['r2a']):.2f}.")
    for m, (q, ci) in rv["q"].items():
        if m in ("resp", "eda"):
            continue
        consistent = ci["gap"][0] <= 0 <= ci["gap"][1]
        mt = rv["meta"].get(m, (None, None))[1]
        within = mt is not None and mt["re_lo"] > 0
        if not consistent and ci["gap"][1] < 0:
            txt = "drop larger than expected from over-control -> evidence of category confounding"
        elif consistent and within:
            txt = "drop consistent with over-control and a significant positive correlation within categories -> supports a link between arousal itself and synchrony"
        elif consistent:
            txt = ("drop consistent with over-control, but the within-category effect is too small to confirm on its own -> "
                   "consistent with over-control, confounding not excluded")
        else:
            txt = "partial larger than expected"
        wtxt = f" (within-category pooled rho = {mt['re']:.2f} [{mt['re_lo']:.2f}, {mt['re_hi']:.2f}], minimum detectable effect ~ {mt['mde']:.2f})" if mt else ""
        print(f"  {NAMES[m]:5s}: {txt}{wtxt}")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(samples, res)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Aggregate results table (shareable): {OUT_RES}\nSummary saved to: {OUT_TXT}")


def make_figure(samples, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V, mods, _ = samples["Pooled sample"]
    rv = res["Pooled sample"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    # A scatter: horizontal eye movements, coloured by category
    a = ax[0, 0]
    cats = sorted(V.cat.unique())
    cmap = plt.cm.tab10
    for i, c in enumerate(cats):
        g = V[V.cat == c]
        a.scatter(g.heog, g.aro, s=14, color=cmap(i % 10), label=str(c), alpha=0.8)
    a.set_xlabel("mean HEOG ISC of the video (both samples)")
    a.set_ylabel("mean arousal rating of the video")
    a.set_title(f"A. Category explains {rv['r2a']:.0%} of video arousal (colours = default emotion category)")
    a.legend(fontsize=7, ncol=2)
    # B observed vs expected partial correlations
    a = ax[0, 1]
    y = np.arange(len(mods))[::-1]
    for yi, m in zip(y, mods):
        q, ci = rv["q"][m]
        a.plot([ci["partial"][0], ci["partial"][1]], [yi, yi], c="tab:blue", lw=2)
        a.plot(q["partial"], yi, "o", c="tab:blue", label="observed after controlling category" if m == mods[0] else None)
        a.plot(q["expected"], yi, "D", c="tab:red", mfc="none", ms=8, label="expected if over-control only" if m == mods[0] else None)
        a.plot(q["rho"], yi, "|", c="gray", ms=14, mew=2, label="original rho" if m == mods[0] else None)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [EN[m] for m in mods])
    a.set_xlabel("Spearman rho with video mean arousal")
    a.set_title("B. Is the drop explained by over-control? (95% CI)")
    a.legend(fontsize=8, loc="lower right")
    # C within-category correlations: horizontal eye movements
    a = ax[1, 0]
    C, out = rv["meta"].get("heog", (None, None))
    if C is not None and out is not None:
        C = C.sort_values("rho")
        yy = np.arange(len(C) + 1)[::-1]
        for yi, (_, r) in zip(yy[:-1], C.iterrows()):
            se = np.sqrt(r.v)
            a.plot([np.tanh(r.z - 1.96 * se), np.tanh(r.z + 1.96 * se)], [yi, yi], c="gray", lw=1.5)
            a.plot(r.rho, yi, "s", c="gray", ms=4 + r.n / 6)
        a.plot([out["re_lo"], out["re_hi"]], [yy[-1]] * 2, c="tab:red", lw=3)
        a.plot(out["re"], yy[-1], "D", c="tab:red", ms=9)
        a.set_yticks(yy, [f"{c} (n={n})" for c, n in zip(C.cat, C.n)] + ["pooled (random effects)"], fontsize=8)
        a.axvline(0, c="k", lw=0.6)
        a.set_xlabel("Spearman rho within category (95% CI)")
        a.set_title(f"C. HEOG within each category; I² = {out['I2']:.0%}")
    # D pooled within-category correlation per signal: both samples
    a = ax[1, 1]
    y = np.arange(len(mods))[::-1]
    for off, rr, col, lab in [(0.22, res["Exploration sample"], "lightgray", "exploration"), (0.0, res["Confirmation sample"], "tab:blue", "confirmation"),
                              (-0.22, rv, "tab:red", "both samples")]:
        for yi, m in zip(y, mods):
            out = rr["meta"].get(m, (None, None))[1]
            if out is None:
                continue
            a.plot([out["re_lo"], out["re_hi"]], [yi + off] * 2, c=col, lw=2)
            a.plot(out["re"], yi + off, "o", c=col, label=lab if m == mods[0] else None)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [EN[m] for m in mods])
    a.set_xlabel("pooled within-category rho with arousal (random effects, 95% CI)")
    a.set_title("D. Pooled within-category association by sample")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
