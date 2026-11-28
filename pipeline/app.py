# -*- coding: utf-8 -*-
"""
Step 14b: Video Audience Predictor (local web app).

Upload a video and the app reports:
    1. The expected mean arousal and valence of an audience (1-9 scale) and where the video
       ranks among the 252 dataset clips
    2. The expected group synchrony of each physiological signal
    3. How many viewers an experiment needs:
         - to detect synchrony (one-sided alpha and power are adjustable)
         - to obtain a reliable group-average response (target reliability is adjustable;
           Spearman-Brown formula)
       Ranges in brackets account for the prediction error
    4. The 5 most similar dataset clips (CLIP semantic similarity) and their measured results
All predictions come from the models trained by build_predictor.py, which use only the video
itself (CLIP semantics + low-level audiovisual features). Each prediction is shown with its
out-of-sample accuracy from cross-validation.

Requires: pip install gradio (plus torch, transformers, scikit-learn, opencv-python and
          imageio-ffmpeg from the earlier steps). The same folder must contain
          predictor_model.pkl (run python build_predictor.py first), build_predictor.py,
          video_features.py, clip_semantic.py, dl_stacking.py and dl_multimodal.py.
Usage:    python app.py                      -> opens http://127.0.0.1:7860 in the browser
          python app.py --video my_clip.mp4  -> prints the results in the terminal instead
"""
import os
import sys
import math
import pickle
import tempfile
import subprocess
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_predictor as bp  # noqa: E402,F401  (the pickled model needs its Featurizer class)

MODEL_PKL = os.path.join(HERE, "predictor_model.pkl")
SIGNALS = {"eeg": "EEG", "heog": "Horizontal EOG", "veog": "Vertical EOG", "blink": "Blinks",
           "hr": "Heart rate", "eda": "EDA", "resp": "Respiration"}
NOTES = {
    "heog": "Mainly driven by on-screen motion (vanishes after controlling optical flow)",
    "veog": "Partly driven by the visual content",
    "blink": "Partly driven by the visual content",
    "eeg": "Carries arousal information beyond low-level visual features",
    "hr": "Link with arousal grows stronger after controlling visual dynamics",
    "eda": "Weak group synchrony",
    "resp": "Negative control: almost no synchrony",
}
_STATE = {}


# ======================================================================
# Models and features
# ======================================================================
def load_bundle():
    if "bundle" not in _STATE:
        if not os.path.exists(MODEL_PKL):
            raise FileNotFoundError("predictor_model.pkl not found. Run first: python build_predictor.py")
        with open(MODEL_PKL, "rb") as fh:
            _STATE["bundle"] = pickle.load(fh)
    return _STATE["bundle"]


def load_clip(name):
    if "clip" not in _STATE:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(name).to(dev).eval()
        if dev == "cuda":
            model = model.half()
        _STATE["clip"] = (model, CLIPProcessor.from_pretrained(name), dev)
    return _STATE["clip"]


def clip_embed(path, name):
    import torch
    import clip_semantic as cs
    model, proc, dev = load_clip(name)
    frames = cs.read_frames(path)
    if not frames:
        raise ValueError("Could not read any frames from the video")
    px = proc(images=frames, return_tensors="pt")["pixel_values"].to(dev, model.dtype)
    with torch.no_grad():
        e = model.visual_projection(model.vision_model(pixel_values=px).pooler_output).float()
    e = torch.nn.functional.normalize(e, dim=-1).mean(0).cpu().numpy()
    return e / np.linalg.norm(e), len(frames)


def first_10s(path):
    """Cut the first 10 s with ffmpeg (no re-encoding): viewers only saw the first 10 s."""
    try:
        import imageio_ffmpeg
        out = os.path.join(tempfile.gettempdir(), "habs_app_first10s" + os.path.splitext(path)[1])
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-t", "10.5", "-i", path,
                        "-c", "copy", out], check=True, timeout=120)
        return out if os.path.getsize(out) > 0 else path
    except Exception:
        return path


def lowlevel(path, feats):
    import video_features as vf
    out, _ = vf.process_video(("upload", first_10s(path)))
    if out.get("error"):
        raise ValueError(f"Audiovisual feature extraction failed: {out['error']}")
    return pd.DataFrame([{f: out.get(f"{f}_10s", np.nan) for f in feats}])


# ======================================================================
# Sample size
# ======================================================================
def pairwise_r(c, k):
    """Convert ISC c (correlation with the mean of k other viewers) into the mean pairwise correlation r."""
    c = max(float(c), 0.0)
    if c == 0:
        return 0.0
    return (c * c * (k - 1) + math.sqrt(c ** 4 * (k - 1) ** 2 + 4 * k * c * c)) / (2 * k)


def n_reliable(r, target):
    if r <= 0.002:
        return math.inf
    return max(2, math.ceil(target * (1 - r) / (r * (1 - target))))


def n_detect(mean, sd, alpha, power):
    from scipy.stats import norm
    if mean <= 0.002:
        return math.inf
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return max(3, math.ceil((z * max(sd, 1e-3) / mean) ** 2))


def fmt_n(n):
    return "not detectable" if not np.isfinite(n) or n > 5000 else f"{int(n)}"


def fmt_range(a, b):
    lo, hi = min(a, b), max(a, b)
    return f"{fmt_n(lo)} to {fmt_n(hi)}"


# ======================================================================
# Prediction
# ======================================================================
def predict(path, target_rel=0.7, alpha=0.05, power=0.8):
    B = load_bundle()
    fz, models, cv, k = B["featurizer"], B["models"], B["cv"], B["k_ref"]
    e, n_frames = clip_embed(path, B["clip_model"])
    F = lowlevel(path, B["feats"])
    X = fz.transform(e[None, :], F)
    P = {t: float(m.predict(X)[0]) for t, m in models.items()}
    lib = B["library"]
    T = lib["table"]

    def pct(col, v):
        return float((T[col].dropna() < v).mean() * 100)

    zs = {}
    if B["text"]:
        tx = B["text"]
        lib_zs_a = lib["emb"] @ tx["high_arousal"] - lib["emb"] @ tx["low_arousal"]
        lib_zs_v = lib["emb"] @ tx["pos_valence"] - lib["emb"] @ tx["neg_valence"]
        zs = dict(aro=float((lib_zs_a < e @ tx["high_arousal"] - e @ tx["low_arousal"]).mean() * 100),
                  val=float((lib_zs_v < e @ tx["pos_valence"] - e @ tx["neg_valence"]).mean() * 100))

    sims = lib["emb"] @ e
    top = np.argsort(-sims)[:5]

    lines = ["## Expected audience response (1-9 scale)",
             f"| | Prediction | Rank among {len(T)} dataset clips | Out-of-sample accuracy |", "|---|---|---|---|"]
    for t, lab in [("aro", "Arousal (calm to excited)"), ("val", "Valence (unpleasant to pleasant)")]:
        c = cv[t]
        lines.append(f"| {lab} | **{P[t]:.1f}** ± {c['resid_sd']:.1f} | higher than {pct(t, P[t]):.0f}% of clips "
                     f"| ρ = {c['rho']:.2f} |")
    if zs:
        lines.append(f"\nCLIP zero-shot (no training, image-text similarity only): more arousing than {zs['aro']:.0f}% "
                     f"and more pleasant than {zs['val']:.0f}% of the dataset clips.")
    lines.append(f"\n(Based on {n_frames} frames and the audio of the first 10 s; accuracy ρ is from 10-fold "
                 f"cross-validation over {len(T)} clips.)")
    if sims[top[0]] > 0.98:
        lines.append(f"\n**Note:** this video is almost identical to the dataset clip {T.iloc[top[0]]['video']} "
                     f"(similarity {sims[top[0]]:.2f}), which was used for training, so these predictions are "
                     "in-sample. Use a new video for a fair demonstration.")

    rows, curves = [], {}
    for m in B["mods"]:
        mu, sd = P[f"{m}_mean"], P[f"{m}_std"]
        rs = cv[f"{m}_mean"]["resid_sd"]
        r = pairwise_r(mu, k)
        curves[m] = r
        nd = n_detect(mu, sd, alpha, power)
        nr = n_reliable(r, target_rel)
        nd_rng = fmt_range(n_detect(mu + rs, sd, alpha, power), n_detect(mu - rs, sd, alpha, power))
        nr_rng = fmt_range(n_reliable(pairwise_r(mu + rs, k), target_rel), n_reliable(pairwise_r(mu - rs, k), target_rel))
        rows.append({"Signal": SIGNALS.get(m, m), "Expected synchrony (ISC)": round(mu, 3),
                     "Higher than": f"{pct(f'{m}_mean', mu):.0f}% of clips",
                     "Viewers to detect synchrony": f"{fmt_n(nd)} ({nd_rng})",
                     f"Viewers for reliability {target_rel:.2f}": f"{fmt_n(nr)} ({nr_rng})",
                     "Prediction accuracy ρ": round(cv[f"{m}_mean"]["rho"], 2),
                     "Note (from this study)": NOTES.get(m, "")})
    tab = pd.DataFrame(rows)

    cols = ["video", "cat", "aro", "val"] + [f"{m}_mean" for m in B["mods"] if m in ("eeg", "heog", "hr")]
    S = T.iloc[top][[c for c in cols if c in T]].copy()
    S.insert(1, "Similarity", [round(float(s), 3) for s in sims[top]])
    S = S.rename(columns={"video": "Dataset clip", "cat": "Emotion category", "aro": "Measured arousal",
                          "val": "Measured valence", "eeg_mean": "EEG ISC", "heog_mean": "HEOG ISC",
                          "hr_mean": "Heart-rate ISC"}).round(3)

    lines += ["", "## How many viewers are needed?",
              f"- **Detect synchrony:** one-sided test that the mean ISC is above 0 (α = {alpha}, power {power:.0%}).",
              f"- **Reliable group response:** number of viewers whose averaged response reaches a reliability of "
              f"{target_rel:.2f} (Spearman-Brown formula).",
              f"- Ranges in brackets move the predicted ISC by ± 1 cross-validated error SD. ISC is the correlation "
              f"with the mean response of {k} other viewers.",
              "- In this study, **individual differences in feelings could not be predicted from physiology** "
              "(equivalent to zero), so these numbers apply to group-level responses only."]
    fig = make_plot(curves, target_rel)
    return "\n".join(lines), tab, fig, S


def make_plot(curves, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    N = np.arange(1, 201)
    short = {"eeg": "EEG", "heog": "HEOG", "veog": "VEOG", "blink": "Blinks", "hr": "HR", "eda": "EDA", "resp": "Resp"}
    for m, r in sorted(curves.items(), key=lambda kv: -kv[1]):
        ax.plot(N, N * r / (1 + (N - 1) * r) if r > 0 else 0 * N, label=f"{short.get(m, m)} (r = {r:.3f})")
    ax.axhline(target, c="k", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("number of viewers averaged (N)")
    ax.set_ylabel("reliability of the group response")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Predicted reliability vs. number of viewers")
    fig.tight_layout()
    return fig


# ======================================================================
# Interface
# ======================================================================
def run_gui():
    import gradio as gr

    def go(video, rel, alpha, power):
        if not video:
            return "Please upload a video first.", None, None, None
        try:
            return predict(video, rel, alpha, power)
        except Exception as ex:
            return f"Error: {type(ex).__name__}: {ex}", None, None, None

    with gr.Blocks(title="Video Audience Predictor") as demo:
        gr.Markdown("# Video Audience Predictor\nUpload a video (the first 10 s are used) to predict how an audience "
                    "will feel, how strongly each physiological signal will synchronise across viewers, and how many "
                    "viewers an experiment needs. Trained on the HABS dataset: 312 viewers × 252 video clips.")
        with gr.Row():
            with gr.Column(scale=1):
                vid = gr.Video(label="Video")
                rel = gr.Slider(0.5, 0.95, value=0.7, step=0.05, label="Target reliability (group-average response)")
                alpha = gr.Slider(0.001, 0.1, value=0.05, step=0.001, label="Significance level α (one-sided)")
                power = gr.Slider(0.5, 0.99, value=0.8, step=0.01, label="Statistical power")
                btn = gr.Button("Predict", variant="primary")
            with gr.Column(scale=2):
                md = gr.Markdown()
                plot = gr.Plot(label="Group-response reliability vs. number of viewers")
        tab = gr.Dataframe(label="Physiological signals: expected synchrony and viewers needed", wrap=True)
        sim = gr.Dataframe(label="The 5 most similar dataset clips (measured results)", wrap=True)
        btn.click(go, [vid, rel, alpha, power], [md, tab, plot, sim])
    demo.launch(inbrowser=True)


def run_cli(path, rel, alpha, power):
    md, tab, fig, sim = predict(path, rel, alpha, power)
    print(md)
    with pd.option_context("display.max_columns", 20, "display.width", 200):
        print("\nPhysiological signals:\n", tab.to_string(index=False))
        print("\nMost similar dataset clips:\n", sim.to_string(index=False))
    out = os.path.join(HERE, "app_result.png")
    fig.savefig(out, dpi=110)
    print(f"\nReliability curve saved to: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Video Audience Predictor")
    ap.add_argument("--video", help="path to a video; omit to start the web app")
    ap.add_argument("--reliability", type=float, default=0.7)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.8)
    a = ap.parse_args()
    if a.video:
        run_cli(a.video, a.reliability, a.alpha, a.power)
    else:
        run_gui()
