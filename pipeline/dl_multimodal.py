# -*- coding: utf-8 -*-
"""
Step 11: multimodal deep learning. What can be learned from one viewer's 10-s multimodal signals (+ the video)?

Network: one 1-D convolutional encoder per modality; the learned embeddings are concatenated and fused by a small
head (intermediate fusion + modality dropout)
    stimulus     time courses of the video and audio (luminance, motion energy, optical flow, horizontal motion,
                 loudness), 20 Hz x 10 s
    EEG          62 channels, 50 Hz x 10 s
    eyes         horizontal EOG, vertical EOG, blink density
    heart rate   instantaneous heart rate
    EDA          skin conductance
    respiration  respiration belt
All physiological signals are z-scored within each participant over all their trials (removes amplitude
differences between people).

Task 1 (group level): predict the clip's arousal (target = mean rating of all OTHER viewers of the clip)
    - 5 folds grouped by video: test clips never appear in training, so the network cannot score by
      recognising a clip
    - evaluation: predictions are averaged over all viewers of a clip and correlated with clip arousal
      (Spearman rho, clip level)
    - ablations: stimulus only / each physiological modality / all physiology / stimulus + physiology (fusion)
    - modality importance: in the fusion model's test sets, shuffle one modality across trials and record the
      drop in rho
    - control: valence (same pipeline)
Task 2 (individual level, stress test of H2): predict whether a viewer was more or less aroused than others
(arousal deviation)
    - 5 folds grouped by participant; evaluation: within-participant correlation, averaged
    - shuffled control: targets permuted within each video, then the identical pipeline
Requires: PyTorch (GPU build); trials.csv, isc_confirm_cache_explore.pkl, isc_confirm_cache_confirm.pkl and
      video_timeseries.npz (step 7) in the same folder
Outputs: dl_summary.txt, dl_figure.png, dl_results.csv (shareable)
Usage: python dl_multimodal.py          (about 40-70 min on an RTX 4070 Ti)
      quick test: set DL_FAST=1 first (a few minutes, only checks that everything runs)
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
FAST = os.environ.get("DL_FAST", "0") == "1"
K = 5
EPOCHS = 4 if FAST else 30
PATIENCE = 6
BATCH = 256
LR, WD = 1e-3, 1e-2
SEED = 0
SESOI = 0.05
OUT_TXT = os.path.join(HERE, "dl_summary.txt")
OUT_PNG = os.path.join(HERE, "dl_figure.png")
OUT_RES = os.path.join(HERE, "dl_results.csv")
SLOW = ["heog", "veog", "blink", "hr", "eda", "resp"]
STIM = ["lum", "mot", "flow", "flow_x", "audio"]
GROUPS = {"stim": "Stimulus (video + audio)", "eeg": "EEG", "eye": "Eyes (EOG + blinks)", "hr": "Heart rate", "eda": "EDA", "resp": "Respiration"}
EN = {"stim": "stimulus", "eeg": "EEG", "eye": "eyes", "hr": "HR", "eda": "EDA", "resp": "Resp"}
PHYS = ["eeg", "eye", "hr", "eda", "resp"]
RESULTS = []


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.console = sys.stdout

    def write(self, s):
        self.f.write(s)
        self.f.flush()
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


def rk(x):
    return pd.Series(np.asarray(x, float)).rank().to_numpy()


def spearman(a, b):
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def resample(x, n):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros(n)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x))[ok], x[ok])


def person_norm(X, pids):
    out = np.empty(X.shape, np.float16)
    for p in np.unique(pids):
        idx = np.where(pids == p)[0]
        x = X[idx].astype(np.float32)
        mu = np.nanmean(x, axis=(0, 2), keepdims=True)
        sd = np.nanstd(x, axis=(0, 2), keepdims=True) + 1e-6
        out[idx] = np.nan_to_num(np.clip((x - mu) / sd, -8, 8)).astype(np.float16)
    return out


# ======================================================================
# Data
# ======================================================================
def load_data():
    full = pd.read_csv(os.path.join(HERE, "trials.csv"), low_memory=False)
    full = full[full.usable == True].copy()
    T = full[(full.pre_in_segment == "full") & full.pre_file.notna()].copy()
    T["trial_id"] = np.arange(len(T))                       # identical numbering to step 5
    data = {}
    for f in ["isc_confirm_cache_explore.pkl", "isc_confirm_cache_confirm.pkl"]:
        with open(os.path.join(HERE, f), "rb") as fh:
            data.update(pickle.load(fh)["trial_data"])
    Z = np.load(os.path.join(HERE, "video_timeseries.npz"))
    need = ["eeg"] + SLOW
    ids = [t for t in T.trial_id if t in data and all(k in data[t] for k in need)]
    T = T.set_index("trial_id").loc[ids].reset_index()
    T = T[[f"{v}|lum" in Z for v in T.video]].reset_index(drop=True)
    ids = T.trial_id.tolist()
    cnt = np.zeros(data[ids[0]]["eeg"].shape[0])
    for t in ids:
        cnt += np.isfinite(data[t]["eeg"]).all(axis=1)
    ch = cnt >= 0.99 * len(ids)
    n_t = data[ids[0]]["eeg"].shape[1]
    eeg = np.zeros((len(ids), int(ch.sum()), n_t), np.float32)
    slow = np.zeros((len(ids), len(SLOW), 200), np.float32)
    for i, t in enumerate(ids):
        d = data[t]
        eeg[i] = np.nan_to_num(d["eeg"][ch])
        for j, k in enumerate(SLOW):
            slow[i, j] = resample(d[k], 200)
    del data
    # stimulus: 20-Hz time courses of the first 10 s of each clip, standardised across clips
    stim_v = {}
    for v in T.video.unique():
        rows = []
        for k in STIM:
            x = np.asarray(Z[f"{v}|{k}"], float)[:200] if f"{v}|{k}" in Z else np.zeros(200)
            x = np.pad(x, (0, max(0, 200 - len(x))), mode="edge")[:200]
            rows.append(np.nan_to_num(x))
        stim_v[v] = np.array(rows, np.float32)
    S = np.stack(list(stim_v.values()))
    mu, sd = S.mean(axis=(0, 2), keepdims=True)[0], S.std(axis=(0, 2), keepdims=True)[0] + 1e-6
    stim = np.stack([(stim_v[v] - mu) / sd for v in T.video]).astype(np.float16)
    # targets
    for col, nm in [("rating_arousal", "aro"), ("rating_valence", "val")]:
        s_ = full.groupby("video")[col].agg(["sum", "count"])
        o_ = full.groupby(["pid", "video"])[col].agg(["sum", "count"])
        mi = pd.MultiIndex.from_arrays([T.pid.to_numpy(), T.video.to_numpy()])
        tot = T.video.map(s_["sum"]).to_numpy() - o_["sum"].reindex(mi).to_numpy()
        n = T.video.map(s_["count"]).to_numpy() - o_["count"].reindex(mi).to_numpy()
        with np.errstate(all="ignore"):
            T[f"{nm}_others"] = np.where(n > 0, tot / n, np.nan)
        T[f"{nm}_dev"] = T[col] - T[f"{nm}_others"]
        T[f"{nm}_clip"] = T.video.map(full.groupby("video")[col].mean())
    pids = T.pid.to_numpy()
    print(f"Usable trials {len(T):,}, participants {T.pid.nunique()}, clips {T.video.nunique()}; "
          f"EEG {eeg.shape[1]} channels x {eeg.shape[2]} samples, other signals 200 samples")
    X = {"eeg": person_norm(eeg, pids), "slow": person_norm(slow, pids), "stim": stim}
    return T, X


# ======================================================================
# Model
# ======================================================================
def build_model(n_eeg, active):
    import torch
    import torch.nn as nn

    def enc(cin, w):
        return nn.Sequential(
            nn.Conv1d(cin, w, 7, padding=3), nn.BatchNorm1d(w), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(w, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(w, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(w, w, 3, padding=1), nn.BatchNorm1d(w), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(w, 32), nn.GELU())

    cin = {"stim": len(STIM), "eeg": n_eeg, "eye": 3, "hr": 1, "eda": 1, "resp": 1}
    width = {"stim": 32, "eeg": 64, "eye": 32, "hr": 16, "eda": 16, "resp": 16}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.active = list(active)
            self.enc = nn.ModuleDict({g: enc(cin[g], width[g]) for g in self.active})
            self.head = nn.Sequential(nn.Linear(32 * len(self.active), 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(self, inp):
            feats = []
            for g in self.active:
                f = self.enc[g](inp[g])
                if self.training and len(self.active) > 1:          # modality dropout: forces the network to use every modality
                    f = f * (torch.rand(len(f), 1, device=f.device) > 0.25).float()
                feats.append(f)
            return self.head(torch.cat(feats, 1)).squeeze(1)

    return Net()


class Data:
    def __init__(self, X, dev):
        import torch
        self.torch, self.dev = torch, dev
        self.eeg = torch.from_numpy(X["eeg"]).to(dev)
        self.slow = torch.from_numpy(X["slow"]).to(dev)
        self.stim = torch.from_numpy(X["stim"]).to(dev)

    def batch(self, idx, active, perm=None, noise=0.0):
        """perm: {modality: shuffled indices}, used for test-time modality importance."""
        torch = self.torch
        out = {}
        for g in active:
            i = idx if perm is None or g not in perm else perm[g]
            if g == "eeg":
                x = self.eeg[i].float()
            elif g == "stim":
                x = self.stim[i].float()
            elif g == "eye":
                x = self.slow[i][:, 0:3].float()
            else:
                x = self.slow[i][:, [SLOW.index(g)]].float()
            if noise > 0 and g != "stim":
                x = x + noise * torch.randn_like(x)
            out[g] = x
        return out


def within_person_r(df, min_n=6):
    zs = []
    for _, g in df.groupby("pid"):
        if len(g) >= min_n and g.pred.std() > 0 and g.y.std() > 0:
            zs.append(np.arctanh(np.clip(np.corrcoef(g.pred, g.y)[0, 1], -0.999, 0.999)))
    return np.array(zs)


def clip_rho(T, idx, pred, clip_col):
    d = pd.DataFrame({"video": T.video.to_numpy()[idx], "pred": pred, "y": T[clip_col].to_numpy()[idx]})
    v = d.groupby("video")[["pred", "y"]].mean()
    return spearman(v.pred, v.y), v


def train_eval(D, T, y, tr, va, te, active, task, seed, perm_groups=()):
    torch = D.torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(D.eeg.shape[1], active).to(D.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    amp = D.dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mu, sd = float(np.mean(y[tr])), float(np.std(y[tr]) + 1e-9)
    yt = torch.from_numpy(((y - mu) / sd).astype(np.float32)).to(D.dev)
    rng = np.random.default_rng(seed)

    def predict(idx, perm=None):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast(D.dev.type, dtype=torch.float16, enabled=amp):
            for b in np.array_split(idx, max(1, len(idx) // 1024)):
                pb = None if perm is None else {g: torch.from_numpy(p[np.searchsorted(idx, b)]).to(D.dev)
                                                for g, p in perm.items()}
                out.append(model(D.batch(torch.from_numpy(b).to(D.dev), active, pb)).float().cpu().numpy())
        return np.concatenate(out) * sd + mu

    def metric(idx, p):
        if task == "clip":
            return clip_rho(T, idx, p, "clip_target")[0]
        d = pd.DataFrame({"pid": T.pid.to_numpy()[idx], "pred": p, "y": y[idx]})
        zs = within_person_r(d)
        return float(np.tanh(zs.mean())) if len(zs) else -1.0

    best, state, bad, n_ep = -np.inf, None, 0, 0
    for ep in range(EPOCHS):
        model.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // BATCH)):
            bt = torch.from_numpy(b).to(D.dev)
            with torch.autocast(D.dev.type, dtype=torch.float16, enabled=amp):
                loss = torch.nn.functional.mse_loss(model(D.batch(bt, active, noise=0.1)).float(), yt[bt])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        s = metric(va, predict(va))
        n_ep = ep + 1
        if s > best:
            best, bad = s, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    te = np.sort(te)
    p = predict(te)
    perm_preds = {}
    for g in perm_groups:                    # modality importance: shuffle the input of this modality only
        pr = te.copy()
        rng.shuffle(pr)
        perm_preds[g] = predict(te, perm={g: pr})
    return te, p, perm_preds, n_ep, best


def run_clip_task(D, T, target, active, seed, perm_groups=(), shuffle=False):
    """Folds grouped by video; target = mean rating of the other viewers of the clip. Returns clip-level rho."""
    T = T.assign(clip_target=T[f"{target}_clip"])
    y = T[f"{target}_others"].to_numpy(float).copy()
    vids = T.video.unique()
    rng = np.random.default_rng(seed)
    if shuffle:                                              # shuffled control: randomise the clip-to-target mapping
        mp = dict(zip(vids, rng.permutation(vids)))
        clip_mean = T.groupby("video")[f"{target}_clip"].first()
        y = T.video.map(mp).map(clip_mean).to_numpy(float)
        T = T.assign(clip_target=y)
    fold_of = {v: i % K for i, v in enumerate(rng.permutation(vids))}
    fold = T.video.map(fold_of).to_numpy()
    ok = np.isfinite(y)
    pred = np.full(len(T), np.nan)
    perm = {g: np.full(len(T), np.nan) for g in perm_groups}
    for k in range(K):
        te = np.where((fold == k) & ok)[0]
        rest = np.where((fold != k) & ok)[0]
        rv = T.video.to_numpy()[rest]
        val_v = set(rng.choice(np.unique(rv), max(3, len(np.unique(rv)) // 8), replace=False))
        va = rest[np.isin(rv, list(val_v))]
        tr = rest[~np.isin(rv, list(val_v))]
        te_s, p, pp, n_ep, b = train_eval(D, T, y, tr, va, te, active, "clip", seed + k, perm_groups)
        pred[te_s] = p
        for g in perm_groups:
            perm[g][te_s] = pp[g]
    idx = np.where(np.isfinite(pred))[0]
    rho, V = clip_rho(T, idx, pred[idx], "clip_target")
    trial_r = spearman(pred[idx], T.clip_target.to_numpy()[idx])
    drops = {g: rho - clip_rho(T, idx, perm[g][idx], "clip_target")[0] for g in perm_groups}
    return rho, trial_r, V, drops


def boot_clip(V, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [spearman(*V.iloc[rng.integers(0, len(V), len(V))][["pred", "y"]].to_numpy().T) for _ in range(n)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def run_indiv_task(D, T, active, seed, shuffle_seed=None):
    y = T["aro_dev"].to_numpy(float).copy()
    if shuffle_seed is not None:
        r = np.random.default_rng(shuffle_seed)
        for _, idx in T.groupby("video").indices.items():
            y[idx] = y[r.permutation(idx)]
    ok = np.isfinite(y)
    rng = np.random.default_rng(seed)
    pids = T.pid.unique()
    fold_of = {p: i % K for i, p in enumerate(rng.permutation(pids))}
    fold = T.pid.map(fold_of).to_numpy()
    pred = np.full(len(T), np.nan)
    for k in range(K):
        te = np.where((fold == k) & ok)[0]
        rest = np.where((fold != k) & ok)[0]
        rp = T.pid.to_numpy()[rest]
        val_p = set(rng.choice(np.unique(rp), max(3, len(np.unique(rp)) // 8), replace=False))
        va = rest[np.isin(rp, list(val_p))]
        tr = rest[~np.isin(rp, list(val_p))]
        te_s, p, _, _, _ = train_eval(D, T, y, tr, va, te, active, "indiv", seed + k)
        pred[te_s] = p
    d = pd.DataFrame({"pid": T.pid, "pred": pred, "y": y}).dropna()
    zs = within_person_r(d)
    rng2 = np.random.default_rng(1)
    bs = np.array([zs[rng2.integers(0, len(zs), len(zs))].mean() for _ in range(2000)])
    return (float(np.tanh(zs.mean())), float(np.tanh(np.percentile(bs, 5))), float(np.tanh(np.percentile(bs, 95))), len(zs))


def main():
    sys.stdout = Tee(OUT_TXT)
    t0 = time.time()
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. Please install the GPU build first.")
        return
    for f in ["trials.csv", "isc_confirm_cache_explore.pkl", "isc_confirm_cache_confirm.pkl", "video_timeseries.npz"]:
        if not os.path.exists(os.path.join(HERE, f)):
            print(f"Missing {f}: run the earlier steps first (see README).")
            return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("No NVIDIA GPU detected; running on CPU (slow). Check that the GPU build of PyTorch is installed.")
    print(f"Settings: {K} folds, up to {EPOCHS} epochs, early stopping after {PATIENCE}" + (" (quick test)" if FAST else ""))
    T, X = load_data()
    D = Data(X, dev)
    del X

    section("Task 1: predicting clip arousal from single viewers' 10-s signals (folds by video; test clips never seen)")
    print("  Metric: viewers' predictions averaged per clip, Spearman rho with clip mean arousal (95% CI in brackets); trial r = single-trial level")
    configs = [("Stimulus (video + audio)", ["stim"])] + [(GROUPS[g], [g]) for g in PHYS] + \
              [("All physiology", PHYS), ("Stimulus + physiology (fusion)", ["stim"] + PHYS)]
    clip_res = {}
    for name, act in configs:
        t1 = time.time()
        pg = tuple(["stim"] + PHYS) if name.startswith("Stimulus + ") else ()
        rho, tr_r, V, drops = run_clip_task(D, T, "aro", act, SEED, perm_groups=pg)
        lo, hi = boot_clip(V)
        clip_res[name] = (rho, lo, hi, tr_r, drops, V)
        print(f"  {name:30s}: rho = {rho:+.3f} [{lo:+.2f}, {hi:+.2f}], trial r = {tr_r:+.3f} ({time.time() - t1:.0f} s)")
        RESULTS.append(dict(task="clip_arousal", model=name, rho=rho, lo=lo, hi=hi, trial_r=tr_r, n_videos=len(V)))
        if drops:
            print("    Modality importance (drop in rho when this modality is shuffled at test time): " +
                  ", ".join(f"{GROUPS[g]} {d:+.3f}" for g, d in drops.items()))
            for g, d in drops.items():
                RESULTS.append(dict(task="clip_arousal", model="fusion permutation importance", modality=g, drop=d))
    rho_s, _, _, _ = run_clip_task(D, T, "aro", ["stim"] + PHYS, SEED + 50, shuffle=True)
    print(f"  Shuffled control (clip-to-arousal mapping randomised, fusion model): rho = {rho_s:+.3f} (should be near 0)")
    RESULTS.append(dict(task="clip_arousal", model="fusion, shuffled control", rho=rho_s))
    val = {}
    for name, act in [("Stimulus (video + audio)", ["stim"]), ("All physiology", PHYS), ("Stimulus + physiology (fusion)", ["stim"] + PHYS)]:
        rho, tr_r, V, _ = run_clip_task(D, T, "val", act, SEED)
        lo, hi = boot_clip(V)
        val[name] = (rho, lo, hi)
        print(f"  [control: valence] {name:30s}: rho = {rho:+.3f} [{lo:+.2f}, {hi:+.2f}]")
        RESULTS.append(dict(task="clip_valence", model=name, rho=rho, lo=lo, hi=hi))

    section("Task 2: individual level, is this viewer more or less aroused than others? (folds by participant)")
    ind = {}
    for name, act in [("All physiology", PHYS), ("Stimulus + physiology (fusion)", ["stim"] + PHYS)]:
        r, lo, hi, n = run_indiv_task(D, T, act, SEED)
        eq = lo > -SESOI and hi < SESOI
        ind[name] = (r, lo, hi)
        print(f"  {name:30s}: within-participant r = {r:+.3f}, 90% CI [{lo:+.3f}, {hi:+.3f}] ({n} participants) -> "
              f"{'equivalent to 0 (|r| < %.2f)' % SESOI if eq else 'equivalence not established'}")
        RESULTS.append(dict(task="individual_arousal_dev", model=name, rho=r, lo90=lo, hi90=hi, equivalent=eq))
    r, lo, hi, n = run_indiv_task(D, T, ["stim"] + PHYS, SEED, shuffle_seed=99)
    ind["Shuffled control"] = (r, lo, hi)
    print(f"  Shuffled control (targets permuted within video): r = {r:+.3f}, 90% CI [{lo:+.3f}, {hi:+.3f}]")
    RESULTS.append(dict(task="individual_arousal_dev", model="shuffled control", rho=r, lo90=lo, hi90=hi))

    section("Summary")
    s, p, f = clip_res["Stimulus (video + audio)"][0], clip_res["All physiology"][0], clip_res["Stimulus + physiology (fusion)"][0]
    print(f"  Clip arousal: stimulus only rho = {s:.2f}; viewers' physiology only rho = {p:.2f}; fusion rho = {f:.2f} ({f - s:+.2f} vs stimulus)")
    best = max(PHYS, key=lambda g: clip_res[GROUPS[g]][0])
    print(f"  Best single physiological modality: {GROUPS[best]} (rho = {clip_res[GROUPS[best]][0]:.2f})")
    print(f"  Individual level: fusion model r = {ind['Stimulus + physiology (fusion)'][0]:+.3f}, shuffled control r = {ind['Shuffled control'][0]:+.3f}")
    print("  Note: Task 1 predictions come from single viewers' signals averaged over viewers, so they measure whether a group's responses reflect clip arousal.")
    pd.DataFrame(RESULTS).to_csv(OUT_RES, index=False, encoding="utf-8-sig")
    try:
        make_figure(clip_res, val, ind)
        print(f"\nSummary figure: {OUT_PNG}")
    except Exception as e:
        print(f"\nPlotting failed (results are unaffected): {e}")
    print(f"Results table (shareable): {OUT_RES}\nTotal time {(time.time() - t0) / 60:.1f} min. Summary saved to: {OUT_TXT}")


def make_figure(clip_res, val, ind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    en = {"Stimulus (video + audio)": "stimulus only", "EEG": "EEG", "Eyes (EOG + blinks)": "eyes", "Heart rate": "HR", "EDA": "EDA",
          "Respiration": "Resp", "All physiology": "all physiology", "Stimulus + physiology (fusion)": "stimulus + physiology"}
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    a = ax[0]
    names = list(clip_res)
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        r, lo, hi = clip_res[n][:3]
        col = "tab:red" if "fusion" in n else ("tab:gray" if n.startswith("Stimulus") else "tab:blue")
        a.plot([lo, hi], [yi, yi], c=col, lw=3)
        a.plot(r, yi, "o", c=col, ms=8)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [en.get(n, n) for n in names])
    a.set_xlabel("clip-level Spearman rho with clip arousal (held-out videos, 95% CI)")
    a.set_title("A. Deep multimodal network: what predicts clip arousal?")
    a = ax[1]
    drops = clip_res["Stimulus + physiology (fusion)"][4]
    gs = list(drops)
    a.bar(range(len(gs)), [drops[g] for g in gs], color=["tab:gray"] + ["tab:blue"] * (len(gs) - 1))
    a.axhline(0, c="k", lw=0.6)
    a.set_xticks(range(len(gs)), [EN[g] for g in gs])
    a.set_ylabel("drop in clip-level rho when this modality is shuffled")
    a.set_title("B. Modality importance in the fusion network")
    a = ax[2]
    rows = [("all physiology", ind["All physiology"]), ("stimulus + physiology", ind["Stimulus + physiology (fusion)"]),
            ("shuffled control", ind["Shuffled control"])]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, (r, lo, hi)) in zip(y, rows):
        a.plot([lo, hi], [yi, yi], c="tab:purple", lw=3)
        a.plot(r, yi, "o", c="tab:purple", ms=8)
    a.axvspan(-SESOI, SESOI, color="green", alpha=0.1)
    a.axvline(0, c="k", lw=0.6)
    a.set_yticks(y, [r[0] for r in rows])
    a.set_xlabel("within-person r with arousal deviation (90% CI)")
    a.set_title("C. Individual level (green = ±0.05 equivalence band)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
