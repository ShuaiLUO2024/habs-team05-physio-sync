# -*- coding: utf-8 -*-
"""
Step 13: semantic video features (CLIP). Does viewers' physiology go beyond the semantic content of the video?

Step 12 found that the physiology networks (EEG, EOG) carry information beyond low-level audiovisual features
(luminance, motion, optical flow, loudness), but most of it disappears once emotion category is controlled:
physiology seems to read out what the video is about. Step 12's stimulus network only had low-level features, so this
step uses the pretrained vision-language model CLIP as a stronger "video itself" baseline and asks what is left.

A. Extraction (cached in clip_embeddings.npz; later runs reuse it)
    10 frames from the first 10 s of each clip (what viewers saw), one per second, CLIP-encoded and averaged
    zero-shot scores (no training): similarity between the frames and text prompts
        arousal = sim(exciting / intense prompts) - sim(calm / relaxing prompts)
        valence = sim(pleasant prompts) - sim(unpleasant prompts)
B. Analysis (arousal and valence, clip level, 252 clips)
    - correlation of CLIP zero-shot scores with clip ratings
    - CLIP ridge regression: CLIP embeddings predict clip ratings (10 folds x 20 repeats, out-of-sample)
    - late fusion: CLIP + stimulus network vs CLIP + stimulus network + physiology network (leave-one-out, bootstrap)
    - partial rho of physiology-network predictions with ratings, controlling CLIP / + stimulus net + 13 features /
      + emotion category
    - each single physiological modality (controlling CLIP + stimulus network)
    - whether CLIP predictions carry information beyond emotion category
Requires: pip install transformers scikit-learn (PyTorch already installed)
      the first run downloads the CLIP model from Hugging Face (about 1.7 GB; ViT-L/14)
      dl_clip_predictions.csv (step 12), video_features.csv, trials.csv, dl_stacking.py, dl_multimodal.py in the same folder
Outputs: clip_summary.txt, clip_figure.png, clip_results.csv, clip_video_scores.csv (clip level, shareable)
Usage: python clip_semantic.py               (video root folder defaults to D:\\multimodal-eeg-emotion)
      smaller, faster model: set CLIP_MODEL=openai/clip-vit-base-patch32
"""
import os
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

import dl_stacking as ds
import dl_multimodal as dm

warnings.filterwarnings("ignore")
ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\multimodal-eeg-emotion"
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("CLIP_MODEL", "openai/clip-vit-large-patch14")
N_FRAMES, WIN = 10, 10.0
N_REP, K = 20, 10
ALPHAS = np.logspace(-1, 5, 13)
OUT_NPZ = os.path.join(HERE, "clip_embeddings.npz")
OUT_TXT = os.path.join(HERE, "clip_summary.txt")
OUT_PNG = os.path.join(HERE, "clip_figure.png")
OUT_RES = os.path.join(HERE, "clip_results.csv")
OUT_SCORES = os.path.join(HERE, "clip_video_scores.csv")
PROMPTS = {
    "high_arousal": ["an exciting, intense video", "a thrilling, action-packed scene", "a frightening, alarming scene",
                     "a loud, chaotic, energetic scene"],
    "low_arousal": ["a calm, relaxing video", "a peaceful, quiet scene", "a boring, uneventful scene",
                    "a slow, soothing scene"],
    "pos_valence": ["a happy, pleasant video", "a funny, joyful scene", "a cute, heart-warming scene",
                    "a beautiful, uplifting scene"],
    "neg_valence": ["a sad, unpleasant video", "a disgusting, repulsive scene", "a violent, disturbing scene",
                    "an angry, upsetting scene"],
}
RESULTS = []
rk, rz, rho = ds.rk, ds.rz, ds.rho


# ======================================================================
# A. CLIP extraction
# ======================================================================
def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = min(WIN, n / fps) if n > 0 else WIN
    frames = []
    for t in (np.arange(N_FRAMES) + 0.5) * dur / N_FRAMES:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(cv2.resize(f, (448, 252)), cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def extract(videos):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model {MODEL} (downloaded on first use)... device: {dev}")
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
    if dev == "cuda":
        model = model.half()

    def img_emb(frames):
        px = proc(images=frames, return_tensors="pt")["pixel_values"].to(dev, model.dtype)
        with torch.no_grad():
            e = model.visual_projection(model.vision_model(pixel_values=px).pooler_output).float()
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    def txt_emb(texts):
        tok = proc(text=texts, return_tensors="pt", padding=True)
        tok = {k: v.to(dev) for k, v in tok.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            e = model.text_projection(model.text_model(**tok).pooler_output).float()
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    T = {k: txt_emb(v).mean(0) for k, v in PROMPTS.items()}
    T = {k: v / np.linalg.norm(v) for k, v in T.items()}
    names, embs, bad = [], [], []
    t0 = time.time()
    for i, (v, path) in enumerate(videos):
        try:
            fr = read_frames(path)
            if not fr:
                bad.append(v)
                continue
            e = img_emb(fr).mean(0)
            names.append(v)
            embs.append(e / np.linalg.norm(e))
        except Exception as ex:
            print(f"  {v}: failed to read ({ex})")
            bad.append(v)
        if (i + 1) % 25 == 0:
            print(f"  processed {i + 1}/{len(videos)} clips ({time.time() - t0:.0f} s)")
    E = np.array(embs, np.float32)
    np.savez(OUT_NPZ, names=np.array(names), emb=E, model=MODEL,
             **{f"text_{k}": v for k, v in T.items()})
    if bad:
        print(f"  clips that could not be read: {len(bad)}: {bad[:10]}")
    return names, E, T


def load_or_extract():
    if os.path.exists(OUT_NPZ):
        Z = np.load(OUT_NPZ, allow_pickle=True)
        if str(Z["model"]) == MODEL:
            print(f"Reusing CLIP features: {OUT_NPZ} ({len(Z['names'])} clips, model {MODEL})")
            return list(Z["names"]), Z["emb"], {k: Z[f"text_{k}"] for k in PROMPTS}
    V = pd.read_csv(os.path.join(ROOT, "videos", "videos.csv"))
    jobs = [(r.video, os.path.join(ROOT, *str(r.path).replace("\\", "/").split("/"))) for r in V.itertuples()]
    miss = [j for j in jobs if not os.path.exists(j[1])]
    if miss:
        print(f"  video files not found: {len(miss)}, e.g. {miss[0][1]}")
    jobs = [j for j in jobs if os.path.exists(j[1])]
    print(f"Extracting CLIP features: {len(jobs)} clips, {N_FRAMES} frames from the first {WIN:.0f} s of each")
    return extract(jobs)


# ======================================================================
# B. Analysis
# ======================================================================
def ridge_oof(E, y, seed=0):
    """Out-of-sample ridge predictions, 10 folds x 20 repeats (regularisation chosen by generalised CV inside each fold)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.decomposition import PCA
    preds = np.zeros((N_REP, len(y)))
    yr = rk(y)
    for r in range(N_REP):
        for tr, te in KFold(K, shuffle=True, random_state=seed + r).split(E):
            pca = PCA(n_components=min(64, len(tr) - 1, E.shape[1]), random_state=0).fit(E[tr])
            m = RidgeCV(alphas=ALPHAS).fit(pca.transform(E[tr]), yr[tr])
            preds[r, te] = m.predict(pca.transform(E[te])) - yr[tr].mean()   # remove the training mean to avoid the artificial negative correlation of out-of-fold predictions
    return preds.mean(0)


def main():
    sys.stdout = dm.Tee(OUT_TXT)
    t0 = time.time()
    need = ["dl_clip_predictions.csv", "video_features.csv", "trials.csv"]
    miss = [f for f in need if not os.path.exists(os.path.join(HERE, f))]
    if miss:
        print("Missing: " + ", ".join(miss) + " (run steps 7 and 12 first)")
        return
    try:
        import transformers  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        print("Please install first: pip install transformers scikit-learn")
        return

    dm.section("A. CLIP semantic features")
    names, E, TXT = load_or_extract()
    emb = pd.DataFrame(E, index=names)
    zs = pd.DataFrame({"clip_zs_aro": E @ TXT["high_arousal"] - E @ TXT["low_arousal"],
                       "clip_zs_val": E @ TXT["pos_valence"] - E @ TXT["neg_valence"]}, index=names)

    P = pd.read_csv(os.path.join(HERE, "dl_clip_predictions.csv")).set_index("video")
    full = pd.read_csv(os.path.join(HERE, "trials.csv"), low_memory=False)
    full = full[full.usable == True]
    cats = full.groupby("video").default_emotion_label.agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else "?").rename("cat") \
        if "default_emotion_label" in full else None
    F = pd.read_csv(os.path.join(HERE, "video_features.csv"))
    vcol = "video" if "video" in F else F.columns[0]
    fcols = [f"{f}_10s" for f in ds.FEATS if f"{f}_10s" in F]
    F = F.set_index(vcol)[fcols]

    summary, score_rows = {}, []
    for target, tname in [("aro", "Arousal"), ("val", "Valence")]:
        df = P[P.target == target].drop(columns=["target"])
        df = df.join(zs, how="inner").join(F, how="left")
        if cats is not None:
            df = df.join(cats, how="left")
        df = df.dropna(subset=["y", "stim", "phys"])
        df["clipr"] = ridge_oof(emb.loc[df.index].to_numpy(), df.y.to_numpy())
        zcol = f"clip_zs_{target}"
        df["late_cs"] = ds.late_fusion(df, ["clipr", "stim"], "y")
        df["late_csp"] = ds.late_fusion(df, ["clipr", "stim", "phys"], "y")
        score_rows.append(df[["clipr", zcol, "y"]].rename(columns={zcol: "clip_zero_shot", "clipr": "clip_ridge"}).assign(target=target))
        res = {}
        dm.section(f"B. {tname}: clip level ({len(df)} clips)")
        for k, lab in [(zcol, "CLIP zero-shot (no training)"), ("clipr", "CLIP ridge"), ("stim", "Low-level stimulus net (step 12)"),
                       ("phys", "Physiology net (step 12)"), ("late_cs", "Late fusion: CLIP + stimulus"),
                       ("late_csp", "Late fusion: CLIP + stimulus + physiology")]:
            r, lo, hi = ds.boot_rho(df, k, "y")
            res[k] = (r, lo, hi)
            print(f"  {lab:22s}: ρ = {r:+.3f} [{lo:+.2f}, {hi:+.2f}]")
            RESULTS.append(dict(section="clip_rho", target=target, model=k, rho=r, lo=lo, hi=hi))
        print(f"  rho between CLIP and physiology-network predictions = {rho(df.clipr, df.phys):+.3f}; with the low-level stimulus net = {rho(df.clipr, df.stim):+.3f}")
        d, lo, hi, p = ds.boot_diff(df, "late_csp", "late_cs", "y")
        res["gain"] = (d, lo, hi, p)
        print(f"  Gain from adding the physiology network: delta rho = {d:+.3f} [{lo:+.3f}, {hi:+.3f}], one-sided p = {p:.3f}")
        RESULTS.append(dict(section="gain_phys_over_clip_stim", target=target, diff=d, lo=lo, hi=hi, p=p))
        if cats is not None:
            r, p, lo, hi = ds.partial_test(df, "clipr", "y", [], cat=True)
            print(f"  CLIP prediction | emotion category: partial rho = {r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}"
                  f" (does CLIP carry semantic information beyond category?)")
            RESULTS.append(dict(section="partial_clip_given_cat", target=target, rho=r, p=p, lo=lo, hi=hi))

        dm.section(f"C. {tname}: does the physiology network go beyond CLIP semantics? (partial rho, one-sided permutation p, 95% CI)")
        ctrl = [("| CLIP ridge", ["clipr"], False),
                ("| CLIP ridge + zero-shot", ["clipr", zcol], False),
                ("+ stimulus net + 13 features", ["clipr", zcol, "stim"] + fcols, False)]
        if cats is not None:
            ctrl.append(("+ emotion category", ["clipr", zcol, "stim"] + fcols, True))
        res["partial"] = {}
        for lab, cv, cat in ctrl:
            d_ = df.dropna(subset=cv)
            r, p, lo, hi = ds.partial_test(d_, "phys", "y", cv, cat)
            res["partial"][lab] = (r, p, lo, hi)
            print(f"  Physiology net {lab:30s}: partial rho = {r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}")
            RESULTS.append(dict(section="partial_phys", target=target, control=lab, rho=r, p=p, lo=lo, hi=hi))
        print("  Single physiological modalities (controlling CLIP + zero-shot + stimulus network):")
        res["single"] = {}
        for k in ["eeg", "eye", "hr", "eda", "resp"]:
            if k not in df:
                continue
            r0 = rho(df[k], df.y)
            r, p, lo, hi = ds.partial_test(df, k, "y", ["clipr", zcol, "stim"])
            res["single"][k] = (r0, r, p, lo, hi)
            print(f"    {ds.CN[k]:20s}: raw rho = {r0:+.3f} -> partial rho = {r:+.3f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}")
            RESULTS.append(dict(section="partial_single", target=target, model=k, rho_raw=r0, rho=r, p=p, lo=lo, hi=hi))
        summary[target] = res

    pd.concat(score_rows).rename_axis("video").reset_index().to_csv(OUT_SCORES, index=False, encoding="utf-8-sig")
    dm.section("D. Summary")
    for target, tname in [("aro", "Arousal"), ("val", "Valence")]:
        s = summary[target]
        p0 = s["partial"]["| CLIP ridge + zero-shot"]
        p2 = s["partial"]["+ stimulus net + 13 features"]
        print(f"  {tname}: CLIP rho = {s['clipr'][0]:.2f} (zero-shot {s[f'clip_zs_{target}'][0]:.2f}), physiology rho = {s['phys'][0]:.2f}; "
              f"CLIP + stimulus {s['late_cs'][0]:.2f} -> + physiology {s['late_csp'][0]:.2f} (delta {s['gain'][0]:+.2f}, p = {s['gain'][3]:.3f}); "
              f"physiology | CLIP partial rho = {p0[0]:+.2f} (p = {p0[1]:.4f}), also controlling low-level features {p2[0]:+.2f} (p = {p2[1]:.4f})")
    print("  Reading: a significant partial rho after controlling CLIP means viewers' physiology carries audience-relevant information that even a semantic vision model misses; "
          "near 0 means the extra information in physiology is explained by the video's semantic content.")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(summary)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Per-clip CLIP scores (shareable): {OUT_SCORES}\nResults table: {OUT_RES}\n"
          f"Total time {(time.time() - t0) / 60:.1f} min. Summary saved to: {OUT_TXT}")


def make_figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"aro": "tab:red", "val": "tab:blue"}
    lab = {"aro": "arousal", "val": "valence"}
    fig, ax = plt.subplots(1, 3, figsize=(21, 6))
    a = ax[0]
    ks = [("zs", "CLIP zero-shot"), ("clipr", "CLIP ridge"), ("stim", "low-level stimulus net"),
          ("phys", "physiology net"), ("late_cs", "CLIP + stimulus"), ("late_csp", "CLIP + stimulus + physiology")]
    for j, t in enumerate(["aro", "val"]):
        for i, (k, _) in enumerate(ks):
            kk = f"clip_zs_{t}" if k == "zs" else k
            r, lo, hi = summary[t][kk]
            y = len(ks) - i + (0.15 if j == 0 else -0.15)
            a.plot([lo, hi], [y, y], c=cols[t], lw=3)
            a.plot(r, y, "o", c=cols[t], ms=8, label=lab[t] if i == 0 else None)
    a.set_yticks([len(ks) - i for i in range(len(ks))], [l for _, l in ks])
    a.axvline(0, c="k", lw=0.6)
    a.legend()
    a.set_xlabel("clip-level Spearman rho with clip rating (95% CI)")
    a.set_title("A. Semantic video model (CLIP) vs viewers' physiology")
    a = ax[1]
    labs = list(summary["aro"]["partial"])
    en = {"| CLIP ridge": "| CLIP ridge", "| CLIP ridge + zero-shot": "| CLIP ridge + zero-shot",
          "+ stimulus net + 13 features": "+ stimulus net + 13 features", "+ emotion category": "+ emotion category"}
    for j, t in enumerate(["aro", "val"]):
        for i, l in enumerate(labs):
            r, p, lo, hi = summary[t]["partial"][l]
            y = len(labs) - i + (0.12 if j == 0 else -0.12)
            a.plot([lo, hi], [y, y], c=cols[t], lw=3)
            a.plot(r, y, "o", c=cols[t], ms=8, label=lab[t] if i == 0 else None)
    a.set_yticks([len(labs) - i for i in range(len(labs))], [en.get(l, l) for l in labs])
    a.axvline(0, c="k", lw=0.6)
    a.legend()
    a.set_xlabel("partial rho: physiology-network prediction vs clip rating")
    a.set_title("B. Does physiology add beyond semantic video content?")
    a = ax[2]
    ms = [m for m in ["eeg", "eye", "hr", "eda", "resp"] if m in summary["aro"]["single"]]
    w = 0.38
    for j, t in enumerate(["aro", "val"]):
        s = summary[t]["single"]
        vals = [s[m][1] for m in ms]
        err = np.array([[s[m][1] - s[m][3], s[m][4] - s[m][1]] for m in ms]).T
        a.bar(np.arange(len(ms)) + (j - 0.5) * w, vals, w, yerr=err, color=cols[t], alpha=0.8, label=lab[t])
    a.axhline(0, c="k", lw=0.6)
    a.set_xticks(range(len(ms)), [ds.EN[m] for m in ms])
    a.set_ylabel("partial rho controlling CLIP + stimulus net")
    a.legend()
    a.set_title("C. Single modalities beyond CLIP + stimulus")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
