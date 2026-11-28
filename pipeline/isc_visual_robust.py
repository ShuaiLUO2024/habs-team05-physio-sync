# -*- coding: utf-8 -*-
"""
Step 9: robustness checks. Is "eye-movement synchrony loses its arousal link after controlling visual features" reliable?

Concerns:
  (1) controlling 13 highly correlated features at once may over-control, lowering correlations just because there
      are many covariates;
  (2) the conclusion may hinge on a single feature;
  (3) direction: is it "visual dynamics -> synchrony" or "arousal -> synchrony"?

Checks (mainly on the pooled sample; the confirmation sample is listed separately):
  A. Different control sets:
       all 13 features (as in step 8)
       3 core features: optical flow, cut rate, luminance change
       1 summary index: the first principal component of visual dynamics (motion, optical flow, horizontal motion,
       motion variability, luminance change, luminance SD, cut rate)
       random-noise control: control 13 randomly generated "fake features" to see how much adding covariates alone
       lowers the correlation (200 repeats)
  B. One feature at a time: which feature matters most
  C. Reverse direction: do visual dynamics still predict synchrony after controlling arousal (and emotion category)?
All checks are rank-based (consistent with Spearman); CIs are bootstrapped over clips; p values come from a one-sided
residual permutation test.

Requires (same folder): isc_visual.py (its functions are reused), trials.csv, video_features.csv,
                    isc_confirm_trials_explore.csv, isc_confirm_trials_confirm.csv
Outputs: isc_visual_robust_summary.txt, isc_visual_robust_figure.png, isc_visual_robust_results.csv (shareable)
Usage: python isc_visual_robust.py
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

N_NOISE = 200
CORE = ["flow", "cuts_per_10s", "lum_change"]
DYN = ["motion", "flow", "flow_x_abs", "motion_var", "lum_change", "lum_sd", "cuts_per_10s"]
FOCUS = ["eeg", "heog", "veog", "blink", "hr", "eda", "resp"]
OUT_TXT = os.path.join(HERE, "isc_visual_robust_summary.txt")
OUT_PNG = os.path.join(HERE, "isc_visual_robust_figure.png")
OUT_RES = os.path.join(HERE, "isc_visual_robust_results.csv")
RESULTS = []


def add_pc(V, feats):
    """Visual dynamics PC: first principal component of the rank-standardised features, signed to agree with optical flow."""
    Z = np.column_stack([(iv.rk(V[f]) - iv.rk(V[f]).mean()) / iv.rk(V[f]).std() for f in feats])
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    pc = Z @ vt[0]
    if np.corrcoef(pc, iv.rk(V["flow"]))[0, 1] < 0:
        pc, vt0 = -pc, -vt[0]
    else:
        vt0 = vt[0]
    V = V.copy()
    V["dyn_pc"] = pc
    return V, float(s[0] ** 2 / (s ** 2).sum()), dict(zip(feats, vt0))


def noise_drop(V, m, k, rng, n=N_NOISE):
    """Distribution of partial correlations after controlling k random-noise covariates (the drop caused by many covariates per se)."""
    vals = []
    for _ in range(n):
        D = V[[m, "aro"]].copy()
        covs = []
        for j in range(k):
            D[f"z{j}"] = rng.normal(size=len(D))
            covs.append(f"z{j}")
        vals.append(iv.partial(D, m, "aro", covs))
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run(name, V, mods, feats, detailed):
    iv.section(f"[{name}] A. synchrony ~ arousal under different control sets ({len(V)} clips)")
    V, ev, load = add_pc(V, [f for f in DYN if f in V])
    print(f"  The visual dynamics PC explains {ev:.0%} of the variance of these {len([f for f in DYN if f in V])} features; loadings: "
          + ", ".join(f"{iv.FNAME[f]} {w:+.2f}" for f, w in load.items()))
    r2 = {lab: iv.adj_r2(iv.rk(V.aro), iv.design(V, covs)) for lab, covs in
          [("all 13", feats), ("3 core", CORE), ("dynamics PC", ["dyn_pc"])]}
    print("  Variance of clip arousal explained by these covariates: " + ", ".join(f"{k} {v:.0%}" for k, v in r2.items()))
    rng = np.random.default_rng(11)
    out = {}
    for m in [x for x in FOCUS if x in mods]:
        rho = float(V[m].corr(V.aro, method="spearman"))
        p0 = iv.freedman_lane(V, m, "aro", [], seed=1)
        out[m] = {"original": (rho, *iv.boot(V, lambda s: s[m].corr(s.aro, method="spearman"), seed=2), p0, rho)}
        lines = [f"  {iv.NAMES[m]:10s}: original rho = {rho:+.3f} (p = {p0:.3f})"]
        for lab, covs in [("all 13", feats), ("3 core", CORE), ("dynamics PC", ["dyn_pc"])]:
            pr = iv.partial(V, m, "aro", covs)
            lo, hi = iv.boot(V, lambda s, covs=covs: iv.partial(s, m, "aro", covs), seed=3)
            p = iv.freedman_lane(V, m, "aro", covs, seed=4)
            ex = iv.expected_partial(rho, r2[lab])
            out[m][lab] = (pr, lo, hi, p, ex)
            lines.append(f"controlling {lab:12s} {pr:+.3f} [{lo:+.2f}, {hi:+.2f}] p = {p:.3f} (over-control expectation {ex:+.3f})")
            RESULTS.append(dict(sample=name, check="A_control_set", modality=m, control=lab, rho=rho, partial=pr,
                                lo=lo, hi=hi, p=p, expected=ex))
        nm, nlo, nhi = noise_drop(V, m, len(feats), rng)
        out[m]["noise"] = (nm, nlo, nhi, np.nan, np.nan)
        lines.append(f"controlling {len(feats)} random-noise covariates: mean {nm:+.3f} [{nlo:+.2f}, {nhi:+.2f}] (change caused by adding covariates alone)")
        RESULTS.append(dict(sample=name, check="A_noise", modality=m, rho=rho, partial=nm, lo=nlo, hi=nhi))
        print(lines[0] + "\n      " + "\n      ".join(lines[1:]))
    if not detailed:
        return out, None, None

    iv.section(f"[{name}] B. One feature at a time: partial rho after control (p in brackets)")
    single = {}
    ms = [x for x in ["eeg", "heog", "veog", "blink", "hr"] if x in mods]
    print("  " + " " * 8 + "".join(f"{iv.EN[m]:>16s}" for m in ms))
    for f in feats + ["dyn_pc"]:
        row = []
        for m in ms:
            pr = iv.partial(V, m, "aro", [f])
            p = iv.freedman_lane(V, m, "aro", [f], n=2000, seed=5)
            single[(f, m)] = (pr, p)
            row.append(f"{pr:+.3f} ({p:.3f})")
            RESULTS.append(dict(sample=name, check="B_single", modality=m, control=f, partial=pr, p=p))
        lab = iv.FNAME.get(f, "dynamics PC")
        print(f"  {lab:8s}" + "".join(f"{r:>16s}" for r in row))

    iv.section(f"[{name}] C. Reverse direction: do visual dynamics still predict synchrony after controlling arousal (and category)?")
    print("  If visual dynamics -> synchrony holds, the partial correlation of the dynamics PC with synchrony stays significant after controlling arousal.")
    rev = {}
    for m in ms:
        r0 = float(np.corrcoef(iv.rk(V.dyn_pc), iv.rk(V[m]))[0, 1])
        pa = iv.partial(V, m, "dyn_pc", ["aro"])
        lo, hi = iv.boot(V, lambda s: iv.partial(s, m, "dyn_pc", ["aro"]), seed=6)
        p = iv.freedman_lane(V, m, "dyn_pc", ["aro"], seed=7)
        pb = iv.partial(V, m, "dyn_pc", ["aro"], cat=True)
        lob, hib = iv.boot(V, lambda s: iv.partial(s, m, "dyn_pc", ["aro"], cat=True), seed=8)
        pbp = iv.freedman_lane(V, m, "dyn_pc", ["aro"], cat=True, seed=9)
        rev[m] = (r0, pa, lo, hi, p, pb, lob, hib, pbp)
        print(f"  {iv.NAMES[m]:10s}: dynamics PC vs synchrony rho = {r0:+.3f}; controlling arousal {pa:+.3f} [{lo:+.2f}, {hi:+.2f}] p = {p:.3f}; "
              f"also controlling category {pb:+.3f} [{lob:+.2f}, {hib:+.2f}] p = {pbp:.3f}")
        RESULTS.append(dict(sample=name, check="C_reverse", modality=m, rho=r0, partial=pa, lo=lo, hi=hi, p=p,
                            partial_with_category=pb, lo_cat=lob, hi_cat=hib, p_cat=pbp))
    return out, single, rev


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
    Wc = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_confirm.csv"))
    We = pd.read_csv(os.path.join(HERE, "isc_confirm_trials_explore.csv"))
    res = {}
    for name, W, det in [("Pooled sample", pd.concat([Wc, We], ignore_index=True), True), ("Confirmation sample", Wc, False)]:
        V, mods = iv.video_table(W, full, cats, F, feats)
        res[name] = run(name, V, mods, feats, det)

    iv.section("D. Summary (pooled sample)")
    out, single, rev = res["Pooled sample"]
    for m in ["eeg", "heog", "veog", "blink", "hr"]:
        if m not in out:
            continue
        o = out[m]
        same = all(o[k][3] >= 0.05 for k in ["all 13", "3 core", "dynamics PC"])
        survive = all(o[k][3] < 0.05 for k in ["all 13", "3 core", "dynamics PC"])
        noise_ok = o["noise"][0] > 0.8 * o["original"][0]
        r = rev.get(m)
        if o["original"][3] >= 0.05:
            print(f"  {iv.NAMES[m]:10s}: original correlation not significant (p = {o['original'][3]:.3f}); not interpreted")
            continue
        tag = ("no longer significant under all three control sets" if same else ("still significant under all three control sets" if survive else "depends on the control set"))
        rv = (f"; reverse direction: visual dynamics still predict synchrony after controlling arousal ({r[1]:+.2f}, p = {r[4]:.3f})" if r and r[4] < 0.05
              else (f"; reverse direction: visual dynamics no longer predict synchrony after controlling arousal (p = {r[4]:.3f})" if r else ""))
        print(f"  {iv.NAMES[m]:10s}: {tag}; random-noise control: rho {o['original'][0]:+.2f} -> {o['noise'][0]:+.2f}"
              f"{' (almost unchanged: adding covariates alone does not lower the correlation)' if noise_ok else ' (noise also lowered the correlation clearly: interpret with caution)'}{rv}")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(res)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Results table (shareable): {OUT_RES}\nTotal time {time.time() - t0:.0f} s. Summary saved to: {OUT_TXT}")


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, single, rev = res["Pooled sample"]
    outc = res["Confirmation sample"][0]
    ms = [m for m in ["eeg", "heog", "veog", "blink", "hr"] if m in out]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    a = ax[0]
    keys = [("original", "original", "gray"), ("noise", "13 random covariates", "lightgray"),
            ("all 13", "all 13 features", "tab:blue"), ("3 core", "3 core features", "tab:green"),
            ("dynamics PC", "1 dynamics PC", "tab:red")]
    y0 = np.arange(len(ms))[::-1] * (len(keys) + 1.5)
    for k, (key, lab, col) in enumerate(keys):
        for yi, m in zip(y0, ms):
            for dd, o, mk in [(0, out, "o"), (0.35, outc, "s")]:
                v = o[m][key]
                y = yi - k - dd
                if np.isfinite(v[1]):
                    a.plot([v[1], v[2]], [y, y], c=col, lw=2 if dd == 0 else 1, alpha=1 if dd == 0 else 0.6)
                a.plot(v[0], y, mk, c=col, ms=6 if dd == 0 else 4, mfc=col if dd == 0 else "none",
                       label=lab if (m == ms[0] and dd == 0) else None)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y0 - 2, [iv.EN[m] for m in ms])
    a.set_xlabel("Spearman rho, clip synchrony vs clip arousal (95% CI); filled = both samples, open = confirmation")
    a.set_title("A. Effect of arousal under different controls")
    a.legend(fontsize=8, loc="lower right")
    a = ax[1]
    y = np.arange(len(ms))[::-1]
    for yi, m in zip(y, ms):
        r0, pa, lo, hi, p, pb, lob, hib, pbp = rev[m]
        a.plot(r0, yi + 0.2, "o", c="gray", label="dynamics PC vs synchrony" if m == ms[0] else None)
        a.plot([lo, hi], [yi, yi], c="tab:red", lw=2)
        a.plot(pa, yi, "o", c="tab:red", label="controlling arousal" if m == ms[0] else None)
        a.plot([lob, hib], [yi - 0.2] * 2, c="tab:purple", lw=2)
        a.plot(pb, yi - 0.2, "o", c="tab:purple", label="controlling arousal + category" if m == ms[0] else None)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [iv.EN[m] for m in ms])
    a.set_xlabel("Spearman rho, clip synchrony vs visual dynamics (95% CI)")
    a.set_title("C. Reverse direction: does visual dynamics predict synchrony beyond arousal?")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
