# -*- coding: utf-8 -*-
"""
Step 2: build the trial table

What it does:
  1. matches labels_train.csv to the video events in metadata.json one-to-one by "participant + marker", and checks the video file names;
  2. computes each trial's start and end time within the emotion-video recording segment (separately for CURATED and PREPROCESSED);
  3. compares the ratings in metadata with those in the labels table to determine where each comes from;
  4. computes "no-signal" baselines (how much the clip or marker alone can predict);
  5. summarises the timing structure and the channel-stream information in record_map;
  6. saves the trial table locally as trials.csv.

The window and trial_summary.txt contain only summary statistics. trials.csv holds trial-level data: keep it local and do not upload it.

Usage:
    python build_trials.py
    python build_trials.py "D:\\other\\path\\multimodal-eeg-emotion"
"""
import sys
import os
import re
import json
import traceback
import warnings
import unicodedata
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\multimodal-eeg-emotion"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TXT = os.path.join(HERE, "trial_summary.txt")
OUT_CSV = os.path.join(HERE, "trials.csv")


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


sys.stdout = Tee(OUT_TXT)

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("pandas is required: run  pip install pandas  in cmd")
    sys.exit(1)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)

LAB = os.path.join(ROOT, "labels_train.csv")
PAR = os.path.join(ROOT, "participants_train.csv")
MAR = os.path.join(ROOT, "markers.csv")
G = {}


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def run(title, func):
    section(title)
    try:
        func()
    except Exception as e:
        print(f"[this section failed and was skipped] {type(e).__name__}: {e}")
        traceback.print_exc(file=sys.stdout)


# ---------- unified naming ----------
def norm_pid(x):
    m = re.search(r"(\d+)", str(x))
    return f"P{int(m.group(1)):03d}" if m else str(x).strip()


def norm_day(x):
    m = re.search(r"(\d+)", str(x))
    return float(m.group(1)) if m else np.nan


def strip_accents(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().strip().lower()


EMO_MAP = {
    # English (names used in the labels table and markers.csv)
    "anger": "anger", "fear": "fear", "disgust": "disgust", "sadness": "sadness", "joy": "joy",
    "surprise": "surprise", "excitement": "excitement", "excitation": "excitement",
    "relaxation": "relaxation", "guilt": "guilt", "blame": "guilt", "sensuality": "sensuality",
    "curiosity": "curiosity", "neutral": "neutral",
    # French (names used in metadata)
    "colere": "anger", "peur": "fear", "degout": "disgust", "tristesse": "sadness", "joie": "joy",
    "detente": "relaxation", "culpabilite": "guilt", "sensualite": "sensuality",
    "curiosite": "curiosity", "neutre": "neutral",
}


def norm_emo(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = strip_accents(x)
    if s in ("", "nan", "none"):
        return np.nan
    return EMO_MAP.get(s, "?" + s)  # names starting with ? were not recognised


def norm_video(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = os.path.basename(str(x).replace("\\", "/")).strip().lower()
    return re.sub(r"\.(mp4|avi|mov|mkv|webm|m4v)$", "", s)


def corr(a, b):
    a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    ok = a.notna() & b.notna()
    if ok.sum() < 10 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


# ---------- A. markers ----------
def sec_markers():
    m = pd.read_csv(MAR)
    cols = {c.lower().strip(): c for c in m.columns}
    m = m.rename(columns={cols["emotion or task"]: "name", cols["start marker"]: "marker",
                          cols["end marker"]: "end_marker", cols["repetition"]: "repetition"})
    m["marker_emotion"] = m["name"].map(norm_emo)
    m["is_video"] = ~m["marker_emotion"].astype(str).str.startswith("?")
    m.loc[~m["is_video"], "marker_emotion"] = np.nan
    G["markers"] = m
    v = m[m.is_video]
    print(f"Video markers: {len(v)} ({v.marker_emotion.nunique()} emotions x repetitions {sorted(int(x) for x in v.repetition.unique())})")
    print(f"Task markers (rest, artefacts): {int((~m.is_video).sum())}")
    print("Emotion names after unification:", sorted(v.marker_emotion.unique()))


# ---------- B. read all metadata ----------
def load_events(sub):
    base = os.path.join(ROOT, sub)
    ev_rows, seg_rows = [], []
    if not os.path.isdir(base):
        return pd.DataFrame(), pd.DataFrame()
    for pid in sorted(os.listdir(base)):
        d = os.path.join(base, pid)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            mm = re.match(r"^(P\d+)_day-(\d+)_metadata\.json$", fn)
            if not mm:
                continue
            day = float(mm.group(2))
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                md = json.load(f)
            exp = md.get("dataset_export") or {}
            segs = exp.get("segments") or {}
            for task, sg in segs.items():
                if isinstance(sg, dict):
                    seg_rows.append(dict(
                        pid=mm.group(1), day=day, task=str(task), protocol=exp.get("protocol"),
                        origin=sg.get("metadata_time_origin_s"), seg_dur=sg.get("duration_s"),
                        n_samples=sg.get("n_samples"), file=sg.get("file"),
                        residual=sg.get("alignment_max_residual_s")))
            for i, e in enumerate(md.get("events", [])):
                if not (e.get("trial_type") == "emotion_video" or e.get("media_file")):
                    continue
                ev_rows.append(dict(
                    pid=mm.group(1), day=day, ev_index=i, marker=e.get("marker_id"),
                    onset_s=e.get("onset_s"), dur_s=e.get("duration_s"),
                    media_file=e.get("media_file"), meta_emotion=e.get("emotion_label"),
                    rating_tool=e.get("rating_tool"), meta_valence=e.get("valence_score"),
                    meta_arousal=e.get("arousal_score"), onset_source=e.get("onset_source"),
                    protocol=exp.get("protocol")))
    ev, seg = pd.DataFrame(ev_rows), pd.DataFrame(seg_rows)
    for c in ["marker", "onset_s", "dur_s", "meta_valence", "meta_arousal"]:
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    for c in ["origin", "seg_dur", "n_samples", "residual"]:
        seg[c] = pd.to_numeric(seg[c], errors="coerce")
    sv = seg[seg.task.str.contains("emotion")][["pid", "day", "origin", "seg_dur", "file"]]
    ev = ev.merge(sv, on=["pid", "day"], how="left")
    ev["seg_onset_s"] = ev.onset_s - ev.origin
    ev["seg_end_s"] = ev.seg_onset_s + ev.dur_s.fillna(0)
    full = (ev.seg_onset_s >= 0) & (ev.seg_end_s <= ev.seg_dur)
    part = (ev.seg_end_s > 0) & (ev.seg_onset_s < ev.seg_dur)
    ev["in_segment"] = np.select([full, part], ["full", "partial"], default="outside")
    ev.loc[ev.origin.isna(), "in_segment"] = "no_segment"
    ev = ev.sort_values(["pid", "day", "onset_s"]).reset_index(drop=True)
    g = ev.groupby(["pid", "day"])
    ev["order_in_session"] = g.cumcount() + 1
    ev["gap_before_s"] = ev.onset_s - (g.onset_s.shift(1) + g.dur_s.shift(1))
    ev["gap_after_s"] = g.onset_s.shift(-1) - (ev.onset_s + ev.dur_s)
    ev["media_norm"] = ev.media_file.map(norm_video)
    ev["meta_emotion_norm"] = ev.meta_emotion.map(norm_emo)
    return ev, seg


def sec_events():
    print("Reading 1,192 metadata files; this takes a few tens of seconds...")
    for sub in ["CURATED", "PREPROCESSED"]:
        ev, seg = load_events(sub)
        G[f"ev_{sub}"], G[f"seg_{sub}"] = ev, seg
        print(f"[{sub}] session days {ev[['pid', 'day']].drop_duplicates().shape[0]}, video events {len(ev):,}, "
              f"in segment: {ev.in_segment.value_counts().to_dict()}")
    ev = G["ev_CURATED"]
    m = G["markers"]
    ev["marker_emotion"] = ev.marker.map(dict(zip(m.marker, m.marker_emotion)))
    ev["repetition"] = ev.marker.map(dict(zip(m.marker, m.repetition)))
    print(f"Video events whose marker is found in markers.csv: {ev.marker_emotion.notna().mean():.1%}")
    unk = ev.meta_emotion_norm.dropna()
    unk = unk[unk.astype(str).str.startswith("?")]
    print("Raw values of emotion_label in metadata:", ev.meta_emotion.value_counts(dropna=False).head(20).to_dict())
    if len(unk):
        print("Unrecognised emotion names (the mapping needs extending):", unk.value_counts().head(20).to_dict())


# ---------- C. unique keys ----------
def sec_keys():
    lab = pd.read_csv(LAB, na_values=["TESTSUBJECT"])
    raw_final = pd.read_csv(LAB, dtype=str, keep_default_na=False)["final_emotion_label"]
    lab["is_test"] = (raw_final == "TESTSUBJECT").values
    lab["pid"] = lab.participant_id.map(norm_pid)
    lab["day_label"] = lab.day.map(norm_day)
    lab["marker"] = pd.to_numeric(lab.start_marker, errors="coerce")
    lab["video_norm"] = lab.video.map(norm_video)
    G["lab"] = lab
    L = lab[~lab.is_test]
    ev = G["ev_CURATED"]
    print(f"Labels table (non-test participants): {len(L):,} rows")
    print(f"  rows duplicated by participant+marker: {int(L.duplicated(['pid', 'marker'], keep=False).sum()):,}")
    print(f"  rows duplicated by participant+clip: {int(L.duplicated(['pid', 'video_norm'], keep=False).sum()):,}")
    print(f"metadata video events (CURATED): {len(ev):,}")
    print(f"  events duplicated by participant+marker: {int(ev.duplicated(['pid', 'marker'], keep=False).sum()):,}")
    print(f"  events duplicated by participant+day+marker: {int(ev.duplicated(['pid', 'day', 'marker'], keep=False).sum()):,}")
    print(f"  events duplicated by participant+clip: {int(ev.duplicated(['pid', 'media_norm'], keep=False).sum()):,}")


# ---------- D. matching ----------
def sec_match():
    lab, ev = G["lab"], G["ev_CURATED"]
    L = lab[~lab.is_test].reset_index(drop=True)
    L["row_id"] = np.arange(len(L))
    E = ev.add_prefix("ev_").rename(columns={"ev_pid": "pid", "ev_marker": "marker"})
    M = L.merge(E, on=["pid", "marker"], how="left")
    M["has_event"] = M.ev_ev_index.notna()
    M["video_match"] = M.has_event & (M.video_norm == M.ev_media_norm)
    M["day_match"] = M.has_event & (M.day_label == M.ev_day)
    n_cand = M.groupby("row_id").has_event.sum()
    M = M.sort_values(["row_id", "video_match", "day_match"], ascending=[True, False, False])
    M = M.drop_duplicates("row_id", keep="first").sort_values("row_id")
    M["n_candidates"] = M.row_id.map(n_cand).astype(int)
    G["M"] = M

    n = len(M)
    he = M.has_event
    print(f"Label rows (non-test): {n:,}")
    print(f"  video event found by participant+marker: {int(he.sum()):,} ({he.mean():.1%}); not found: {int((~he).sum()):,}")
    print(f"  with several candidate events: {int((M.n_candidates > 1).sum()):,}")
    print(f"  event found and video file name matches: {M.loc[he, 'video_match'].mean():.1%}")
    print(f"  event found and day matches: {M.loc[he, 'day_match'].mean():.1%}")
    print("\nDay cross-table (rows = day in the labels table, columns = day of the recording; -1 = no day in the labels table):")
    print(pd.crosstab(M.loc[he, "day_label"].fillna(-1), M.loc[he, "ev_day"]).to_string())

    mis = M[he & ~M.video_match]
    if len(mis):
        print(f"\nExamples of mismatched video names ({len(mis):,} in total; the 15 most common pairs):")
        print(mis.groupby(["video_norm", "ev_media_norm"]).size().sort_values(ascending=False).head(15).to_string())

    nf = M[~he]
    if len(nf):
        alt = set(zip(ev.pid, ev.media_norm))
        could = pd.Series(list(zip(nf.pid, nf.video_norm))).isin(alt)
        print(f"\nOf the {len(nf):,} rows without an event, found by participant+video name: {int(could.sum()):,}")
        print("  rows without an event, distribution per participant:", nf.pid.value_counts().describe().round(1).to_dict(),
              f"({nf.pid.nunique()} participants)")

    used = set(zip(M.loc[he, "pid"], M.loc[he, "ev_day"], M.loc[he, "marker"]))
    ev_key = pd.Series(list(zip(ev.pid, ev.day, ev.marker)))
    unused = ev[~ev_key.isin(used).values]
    lab_p = set(lab.pid)
    print(f"\nVideo events without a matching label row: {len(unused):,}, "
          f"of which from participants entirely absent from the labels table: {int((~unused.pid.isin(lab_p)).sum()):,}, "
          f"from labelled participants: {int(unused.pid.isin(lab_p).sum()):,}")


# ---------- E. source of the ratings ----------
def eta2(y, g):
    d = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "g": g}).dropna()
    if len(d) < 30 or d.y.std() == 0:
        return np.nan
    gm = d.groupby("g").y.transform("mean")
    return float(((gm - d.y.mean()) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum())


def sec_scores():
    M = G["M"]
    X = M[M.has_event].copy()
    ev = G["ev_CURATED"]
    print("rating_tool distribution (matched trials):", X.ev_rating_tool.value_counts(dropna=False).to_dict())
    for lab_col, meta_col in [("rating_valence", "ev_meta_valence"), ("rating_arousal", "ev_meta_arousal")]:
        x, y = pd.to_numeric(X[lab_col], errors="coerce"), X[meta_col]
        ok = x.notna() & y.notna()
        print(f"\n{lab_col} vs metadata rating:")
        print(f"  share with a metadata rating: {y.notna().mean():.1%}; distinct values {y.nunique()}; "
              f"share of integers {(y.dropna() % 1 == 0).mean():.1%}; range {y.min()} to {y.max()}")
        if ok.sum() >= 10:
            r, _ = corr(x[ok], y[ok])
            same = ((x[ok] - y[ok]).abs() < 0.01).mean()
            print(f"  correlation r = {r:.3f}; share exactly equal {same:.1%}; mean absolute difference {(x[ok] - y[ok]).abs().mean():.2f} ({int(ok.sum()):,} trials)")
            print(f"  variance explained by clip: labels-table rating {eta2(x, X.video_norm):.1%}, metadata rating {eta2(y, X.video_norm):.1%}")
            print(f"  variance explained by participant: labels-table rating {eta2(x, X.pid):.1%}, metadata rating {eta2(y, X.pid):.1%}")
            for key, name in [("ev_rating_tool", "by rating_tool"), ("cohort", "by cohort")]:
                rows = []
                for k, s in X[ok].groupby(X.loc[ok, key].fillna("NA")):
                    rr, nn = corr(s[lab_col], s[meta_col])
                    rows.append((k, nn, round(rr, 3) if rr == rr else None,
                                 round(float(((pd.to_numeric(s[lab_col]) - s[meta_col]).abs() < 0.01).mean()), 3)))
                print(f"  {name} (value, trials, r, share exactly equal): {rows}")
    lab_p = set(G["lab"].pid)
    other = ev[~ev.pid.isin(lab_p)]
    print(f"\nParticipants entirely absent from the labels table ({other.pid.nunique()}): video events {len(other):,}, with a metadata valence rating {other.meta_valence.notna().mean():.1%}, "
          f"with an emotion name {other.meta_emotion.notna().mean():.1%}")

    print("\nShare of trials where the metadata emotion name (unified) agrees with each label:")
    for col in ["default_emotion_label", "expected_emotion_label", "final_emotion_label", "self_reported_emotion_1"]:
        a = X[col].map(norm_emo)
        b = X["ev_meta_emotion_norm"]
        ok = a.notna() & b.notna()
        if ok.sum():
            print(f"  {col}: {(a[ok] == b[ok]).mean():.1%} ({int(ok.sum()):,} trials)")


# ---------- F. baselines without any signal ----------
def lopo_mean(d, key, y):
    s_tot = d.groupby(key)[y].transform("sum")
    n_tot = d.groupby(key)[y].transform("count")
    s_own = d.groupby(["pid", key])[y].transform("sum")
    n_own = d.groupby(["pid", key])[y].transform("count")
    return (s_tot - s_own) / (n_tot - n_own).replace(0, np.nan)


def lopo_majority(d, key, target):
    d = d[["pid", key, target]].dropna()
    T = d.groupby([key, target]).size().unstack(fill_value=0)
    O = d.groupby(["pid", key, target]).size().unstack(fill_value=0).reindex(columns=T.columns, fill_value=0)
    idx = pd.MultiIndex.from_arrays([d.pid.values, d[key].values])
    C = T.reindex(d[key].values).values - O.reindex(idx).fillna(0).values
    pred = T.columns.values[C.argmax(axis=1)]
    glob = d[target].value_counts().idxmax()
    pred = np.where(C.sum(axis=1) == 0, glob, pred)
    hit = pd.Series(pred == d[target].values)
    return float(hit.mean()), float(hit.groupby(d[target].values).mean().mean()), len(d)


def sec_baselines():
    M = G["M"]
    lab = G["lab"]
    L = lab[(~lab.is_test) & lab.final_emotion_label.notna()].copy()
    L["final_n"] = L.final_emotion_label.map(norm_emo)
    m = G["markers"]
    L["marker_emotion"] = L.marker.map(dict(zip(m.marker, m.marker_emotion)))
    print("1. The 12 final_emotion_label classes (reference: accuracy of always guessing the most frequent class)")
    print(f"  reference: always guessing the most frequent class: {L.final_n.value_counts(normalize=True).iloc[0]:.1%}")
    print("  share agreeing with each label when the marker emotion (names corrected) is used directly as the prediction:")
    for col in ["default_emotion_label", "expected_emotion_label", "final_emotion_label", "self_reported_emotion_1"]:
        a = L[col].map(norm_emo)
        ok = a.notna() & L.marker_emotion.notna()
        print(f"    {col}: {(a[ok] == L.marker_emotion[ok]).mean():.1%} ({int(ok.sum()):,} trials)")
    L["video_marker"] = L.video_norm.astype(str) + "|" + L.marker_emotion.astype(str)
    print("  leave-one-participant-out majority vote (using the other participants' data; accuracy / balanced recall):")
    for key, name in [("video_norm", "clip only"), ("marker_emotion", "marker emotion only"), ("video_marker", "clip + marker emotion")]:
        acc, bal, nn = lopo_majority(L, key, "final_n")
        print(f"    {name}: {acc:.1%} / {bal:.1%} ({nn:,} trials)")

    print("\n2. Ratings: predicted by the other participants' mean rating of the same clip (clip-mean baseline)")
    for col in ["rating_valence", "rating_arousal", "rating_dominance"]:
        d = L.assign(y=pd.to_numeric(L[col], errors="coerce")).dropna(subset=["y"])
        if len(d) < 100:
            continue
        p = lopo_mean(d, "video_norm", "y")
        ok = p.notna()
        r, nn = corr(d.y[ok], p[ok])
        r2 = 1 - ((d.y[ok] - p[ok]) ** 2).sum() / ((d.y[ok] - d.y[ok].mean()) ** 2).sum()
        mae = (d.y[ok] - p[ok]).abs().mean()
        dev = d.y - p
        print(f"  {col}: r = {r:.3f}, R2 = {r2:.3f}, MAE = {mae:.2f} ({nn:,} trials); "
              f"SD of personal deviation scores = {dev.std():.2f} (SD of raw ratings {d.y.std():.2f})")

    X = M[M.has_event].copy()
    print("\n3. Do metadata ratings predict personal deviation scores? (preview)")
    for lab_col, meta_col in [("rating_valence", "ev_meta_valence"), ("rating_arousal", "ev_meta_arousal")]:
        d = X.assign(y=pd.to_numeric(X[lab_col], errors="coerce"), z=X[meta_col]).dropna(subset=["y", "z"])
        if len(d) < 100:
            print(f"  {lab_col}: too few trials with a metadata rating, skipped")
            continue
        dev_y = d.y - lopo_mean(d, "video_norm", "y")
        dev_z = d.z - d.groupby("video_norm").z.transform("mean")
        r, nn = corr(dev_y, dev_z)
        print(f"  {lab_col}: correlation of the personal deviation score with the metadata rating deviation r = {r:.3f} ({nn:,} trials)")


# ---------- G. timing structure ----------
def sec_timing():
    ev, M = G["ev_CURATED"], G["M"]
    print("Values of the clip duration dur_s:", ev.dur_s.round(2).value_counts().head(8).to_dict())
    print("Clips per session day:", ev.groupby(["pid", "day"]).size().describe().round(1).to_dict())
    seg = G["seg_CURATED"]
    sv = seg[seg.task.str.contains("emotion")]
    print("emotion-video segment duration (min):", (sv.seg_dur / 60).describe().round(1).to_dict())
    gb = ev.gap_before_s.dropna()
    print("Gap between consecutive clips (s, from the end of one clip to the start of the next):", gb.describe().round(2).to_dict())
    for t in [1, 2, 3, 5]:
        print(f"  share of gaps >= {t} s: {(gb >= t).mean():.1%}")
    X = M[M.has_event]
    print("Position of matched trials within the recording segment:", X.ev_in_segment.value_counts().to_dict())
    print("Time before the first clip in the segment (s):",
          ev[ev.order_in_session == 1].seg_onset_s.describe().round(1).to_dict())


# ---------- H. PREPROCESSED vs CURATED ----------
def sec_preproc():
    sc, sp = G["seg_CURATED"], G["seg_PREPROCESSED"]
    j = sc.merge(sp, on=["pid", "day", "task"], suffixes=("_c", "_p"))
    j["d_origin"] = (j.origin_p - j.origin_c).abs()
    j["d_dur"] = (j.seg_dur_p - j.seg_dur_c).abs()
    print(f"Segments present in both versions: {len(j)}; start difference > 1 ms: {int((j.d_origin > 0.001).sum())}; "
          f"duration difference > 1 ms: {int((j.d_dur > 0.001).sum())}")
    if (j.d_origin > 0.001).any() or (j.d_dur > 0.001).any():
        print("  start difference (s):", j.d_origin.describe().round(3).to_dict())
        print("  duration difference (s):", j.d_dur.describe().round(3).to_dict())
    ec, ep = G["ev_CURATED"], G["ev_PREPROCESSED"]
    kc = set(zip(ec.pid, ec.day, ec.marker))
    kp = set(zip(ep.pid, ep.day, ep.marker))
    print(f"Video events: only in CURATED {len(kc - kp)}, only in PREPROCESSED {len(kp - kc)}, in both {len(kc & kp)}")
    P = ep[["pid", "day", "marker", "seg_onset_s", "in_segment", "file"]].rename(columns={
        "day": "ev_day", "seg_onset_s": "pre_seg_onset_s", "in_segment": "pre_in_segment", "file": "pre_file"})
    P = P.drop_duplicates(["pid", "ev_day", "marker"])
    G["M"] = G["M"].merge(P, on=["pid", "ev_day", "marker"], how="left")


# ---------- I. channel streams in record_map ----------
def compact(obj, maxlist=8):
    if isinstance(obj, dict):
        return {k: compact(v, maxlist) for k, v in obj.items()}
    if isinstance(obj, list):
        out = [compact(v, maxlist) for v in obj[:maxlist]]
        return out + [f"... {len(obj)} in total"] if len(obj) > maxlist else out
    return obj


def flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, list):
        out[prefix + "[length]"] = len(obj)
    else:
        out[prefix] = obj


def sec_streams():
    print("Reading the record_map of every emotion-video recording; this takes a few tens of seconds...")
    ex = os.path.join(ROOT, "CURATED", "P001", "P001_day-1_task-emotion-video_multimodal.record_map")
    if os.path.exists(ex):
        with open(ex, encoding="utf-8") as f:
            rm = json.load(f)
        print("Example (P001 day 1 emotion-video) stream_map and event_storage:")
        print(json.dumps(compact({"stream_map": rm.get("stream_map"), "event_storage": rm.get("event_storage")}),
                         ensure_ascii=False, indent=1)[:6000])
    for sub in ["CURATED", "PREPROCESSED"]:
        base = os.path.join(ROOT, sub)
        counts = defaultdict(Counter)
        n = 0
        for pid in sorted(os.listdir(base)):
            d = os.path.join(base, pid)
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.endswith("emotion-video_multimodal.record_map"):
                    continue
                with open(os.path.join(d, fn), encoding="utf-8") as f:
                    rm = json.load(f)
                n += 1
                flat = {}
                flatten("stream_map", rm.get("stream_map"), flat)
                prov = (rm.get("export_provenance") or {}).get("bdf+", {})
                flat["total channels"] = len(prov.get("channels", []))
                flat["TotalSamples>0"] = (rm.get("TotalSamples") or 0) > 0
                for k, v in flat.items():
                    counts[k][str(v) if not isinstance(v, float) else str(round(v, 3))] += 1
        print(f"\n[{sub}] {n} emotion-video record_maps; values of each field (up to 6 shown):")
        for k in sorted(counts):
            c = counts[k]
            if len(c) > 40:
                print(f"  {k}: {len(c)} distinct values (varies by file)")
            else:
                print(f"  {k}: {dict(c.most_common(6))}" + (f" ... {len(c)} in total" if len(c) > 6 else ""))


# ---------- J. save ----------
def sec_save():
    M = G["M"].copy()
    if os.path.exists(PAR):
        p = pd.read_csv(PAR, na_values=["TESTSUBJECT"])
        p["pid"] = p.participant_id.map(norm_pid)
        M = M.merge(p[["pid", "age"]], on="pid", how="left")
    M = M.drop(columns=[c for c in ["day"] if c in M.columns])  # the labels table's original day is kept in day_label
    M = M.rename(columns={
        "ev_day": "day", "ev_ev_index": "ev_index", "ev_order_in_session": "order_in_session",
        "ev_media_file": "media_file", "ev_meta_emotion": "meta_emotion",
        "ev_meta_emotion_norm": "meta_emotion_norm", "ev_meta_valence": "meta_valence",
        "ev_meta_arousal": "meta_arousal", "ev_rating_tool": "rating_tool", "ev_protocol": "protocol",
        "ev_file": "file", "ev_onset_s": "onset_s_session", "ev_dur_s": "dur_s",
        "ev_seg_onset_s": "seg_onset_s", "ev_seg_end_s": "seg_end_s", "ev_seg_dur": "seg_dur_s",
        "ev_in_segment": "in_segment", "ev_gap_before_s": "gap_before_s", "ev_gap_after_s": "gap_after_s",
        "ev_marker_emotion": "marker_emotion", "ev_repetition": "repetition"})
    M["final_emotion_norm"] = M.final_emotion_label.map(norm_emo)
    M["usable"] = (M.has_event & M.video_match & (M.in_segment == "full")
                   & pd.to_numeric(M.rating_arousal, errors="coerce").notna())
    cols = ["pid", "cohort", "gender", "age", "protocol", "day", "day_label", "order_in_session", "ev_index",
            "marker", "marker_emotion", "repetition", "video", "video_theme", "media_file",
            "rating_valence", "rating_arousal", "rating_dominance",
            "default_emotion_label", "expected_emotion_label", "expected_emotion_source",
            "final_emotion_label", "final_emotion_norm",
            "self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3",
            "meta_emotion", "meta_emotion_norm", "meta_valence", "meta_arousal", "rating_tool",
            "file", "onset_s_session", "dur_s", "seg_onset_s", "seg_end_s", "seg_dur_s", "in_segment",
            "gap_before_s", "gap_after_s", "pre_file", "pre_seg_onset_s", "pre_in_segment",
            "has_event", "video_match", "day_match", "n_candidates", "usable"]
    cols = [c for c in cols if c in M.columns]
    M[cols].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    u = M[M.usable]
    print(f"Trial table saved: {OUT_CSV} ({len(M):,} rows, {len(cols)} columns)")
    print(f"Trials directly usable for analysis (event found, video name matches, fully inside the segment, arousal rating present): {len(u):,}")
    print(f"  participants {u.pid.nunique()}; trials per participant: {u.groupby('pid').size().describe().round(1).to_dict()}")
    print(f"  per cohort: {u.groupby('cohort').pid.nunique().to_dict()} (participants)")
    if "pre_in_segment" in M:
        print(f"  of which also fully usable in PREPROCESSED: {int((u.pre_in_segment == 'full').sum()):,}")
    print("\nReminder: trials.csv holds trial-level data; keep it local and do not upload or share it.")


if __name__ == "__main__":
    print(f"Data root: {ROOT}")
    run("A. markers.csv: mapping markers to emotions", sec_markers)
    run("B. Reading the video events in all metadata", sec_events)
    run("C. Unique-key checks", sec_keys)
    run("D. Matching label rows to video events (by participant+marker)", sec_match)
    run("E. metadata ratings vs labels-table ratings", sec_scores)
    run("F. Baselines without any signal", sec_baselines)
    run("G. Timing structure", sec_timing)
    run("H. PREPROCESSED vs CURATED metadata", sec_preproc)
    run("I. Channel streams in record_map", sec_streams)
    run("J. Saving the trial table", sec_save)
    print(f"\nDone. Summary saved to: {OUT_TXT}")
