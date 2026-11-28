# -*- coding: utf-8 -*-
"""
Step 1 (optional): HABS dataset overview check

Prints only summary statistics and the file structure, never the ratings or recordings of any single trial.
Results are shown in the window and also saved to data_summary.txt in the script folder.

Usage:
    python inspect_data.py
    python inspect_data.py "D:\\other\\path\\multimodal-eeg-emotion"   (if the data are not in the default location)
"""
import sys
import os
import re
import json
import traceback
import warnings
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\multimodal-eeg-emotion"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_summary.txt")


# ---------- output goes to both the window and a file ----------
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


sys.stdout = Tee(OUT)

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("pandas is required: run  pip install pandas  in cmd")
    sys.exit(1)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_colwidth", 60)

LAB = os.path.join(ROOT, "labels_train.csv")
PAR = os.path.join(ROOT, "participants_train.csv")
MAR = os.path.join(ROOT, "markers.csv")
G = {}  # data shared between sections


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


def norm_pid(x):
    s = str(x).strip()
    m = re.search(r"(\d+)", s)
    return f"P{int(m.group(1)):03d}" if m else s


def norm_day(x):
    m = re.search(r"(\d+)", str(x))
    return int(m.group(1)) if m else None


def short(v, n=70):
    s = repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def summarize(obj, depth=0, maxdepth=3, name="(root)"):
    """Print the structure of a JSON object: keys, types, list lengths; scalars are shown truncated."""
    ind = "  " * depth
    if isinstance(obj, dict):
        print(f"{ind}{name}: dict, {len(obj)} keys")
        if depth < maxdepth:
            items = list(obj.items())
            for k, v in items[:40]:
                summarize(v, depth + 1, maxdepth, k)
            if len(items) > 40:
                print(f"{ind}  ... {len(items) - 40} more keys")
    elif isinstance(obj, list):
        t = type(obj[0]).__name__ if obj else "-"
        print(f"{ind}{name}: list, length {len(obj)}, element type {t}")
        if obj and isinstance(obj[0], (dict, list)) and depth < maxdepth:
            summarize(obj[0], depth + 1, maxdepth, "[element 1]")
    else:
        print(f"{ind}{name}: {type(obj).__name__} = {short(obj)}")


# ---------- 0. inventory of recording files (file names only) ----------
FNAME = re.compile(
    r"^(P\d+)_day-(\d+)_(?:task-([a-z-]+)_multimodal\.(bdf|record_map)|(metadata)\.json)$"
)


def inventory(sub):
    rec = defaultdict(set)  # (pid, day) -> set of tasks
    base = os.path.join(ROOT, sub)
    if not os.path.isdir(base):
        return rec
    for pid in sorted(os.listdir(base)):
        d = os.path.join(base, pid)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            m = FNAME.match(fn)
            if m and m.group(4) == "bdf":
                rec[(m.group(1), int(m.group(2)))].add(m.group(3))
    return rec


def sec_inventory():
    print(f"Data root: {ROOT}")
    for sub in ["CURATED", "PREPROCESSED"]:
        inv = inventory(sub)
        G[sub] = inv
        tasks = Counter(t for v in inv.values() for t in v)
        print(f"[{sub}] participants {len({k[0] for k in inv})}, session days {len(inv)}, recordings per task {dict(tasks)}")


# ---------- 1. labels_train.csv ----------
def eta2(d, y, g):
    d = d[[y, g]].dropna()
    gm = d.groupby(g)[y].transform("mean")
    return ((gm - d[y].mean()) ** 2).sum() / ((d[y] - d[y].mean()) ** 2).sum()


def additive_r2(d, y, a, b, iters=100):
    """Share of variance explained by the clip and participant main effects together (fixed effects)."""
    d = d[[y, a, b]].dropna()
    e = d[y] - d[y].mean()
    total = (e ** 2).sum()
    for _ in range(iters):
        e = e - e.groupby(d[a]).transform("mean")
        e = e - e.groupby(d[b]).transform("mean")
    return 1 - (e ** 2).sum() / total


def sec_labels():
    raw = pd.read_csv(LAB, dtype=str, keep_default_na=False)
    print(f"Total rows (trials): {len(raw):,}   columns: {raw.shape[1]}")
    ts = raw == "TESTSUBJECT"
    print(f"Rows containing TESTSUBJECT: {int(ts.any(axis=1).sum()):,}")
    print("Rows containing TESTSUBJECT per column:", {c: int(v) for c, v in ts.sum().items() if v})

    lab = pd.read_csv(LAB, na_values=["TESTSUBJECT"])
    print("\nColumns: dtype after loading, missing share, number of distinct values:")
    info = pd.DataFrame({
        "dtype": lab.dtypes.astype(str),
        "missing %": (lab.isna().mean() * 100).round(1),
        "distinct values": lab.nunique(),
    })
    print(info.to_string())

    lab["pid"] = lab["participant_id"].map(norm_pid)
    lab["day_n"] = lab["day"].map(norm_day)
    if "final_emotion_label" in raw.columns:
        lab["is_test"] = (raw["final_emotion_label"] == "TESTSUBJECT").values
    else:
        lab["is_test"] = ts.any(axis=1).values
    G["lab"] = lab

    test_p = set(lab.loc[lab.is_test, "pid"])
    labelled = lab[lab["final_emotion_label"].notna()].copy()
    G["labelled"] = labelled
    print(f"\nTotal participants: {lab.pid.nunique()}   test participants: {len(test_p)}   participants with final labels: {labelled.pid.nunique()}")
    print(f"Trials with final labels: {len(labelled):,}")
    nl = lab[(~lab.is_test) & lab["final_emotion_label"].isna()]
    print(f"Trials of non-test participants without final labels: {len(nl):,} ({nl.pid.nunique()} participants)")
    mixed = set(lab.loc[lab.is_test, "pid"]) & set(lab.loc[~lab.is_test, "pid"])
    print(f"Participants with both test rows and normal rows: {len(mixed)}")

    tpp = labelled.groupby("pid").size()
    print("\nLabelled trials per participant:", tpp.describe().round(1).to_dict())
    print("Labelled trials by day:", labelled["day_n"].value_counts().sort_index().to_dict())
    print("Labelled days per participant:", labelled.groupby("pid")["day_n"].nunique().value_counts().sort_index().to_dict())
    tps = labelled.groupby(["pid", "day_n"]).size()
    print("Labelled trials per session day:", tps.describe().round(1).to_dict())

    print(f"\nDistinct clips: all rows {lab['video'].nunique()}, labelled trials {labelled['video'].nunique()}")
    vpp = labelled.groupby("video")["pid"].nunique()
    print("Participants who watched each clip:", vpp.describe().round(1).to_dict())
    dup_pv = labelled.duplicated(["pid", "video"], keep=False)
    print(f"Trials in which a participant rewatched the same clip: {int(dup_pv.sum()):,} ({labelled.loc[dup_pv, 'pid'].nunique()} participants)")
    dup_pdv = labelled.duplicated(["pid", "day_n", "video"], keep=False)
    print(f"Trials rewatching the same clip on the same day: {int(dup_pdv.sum()):,}")

    print("\nCandidate unique keys (usable only with 0 duplicate rows):")
    for keys in [
        ["pid", "day_n", "video"],
        ["pid", "day_n", "start_marker"],
        ["pid", "day_n", "video", "video_presentation_order"],
        ["pid", "day_n", "start_marker", "video_presentation_order"],
        ["pid", "day_n", "video", "start_marker"],
    ]:
        ks = [k for k in keys if k in lab.columns]
        print(f"  {ks}: duplicate rows {int(lab.duplicated(ks, keep=False).sum()):,}")

    for col in ["rating_valence", "rating_arousal", "rating_dominance"]:
        if col not in labelled:
            continue
        s = pd.to_numeric(labelled[col], errors="coerce")
        print(f"\n{col}: non-missing {int(s.notna().sum()):,} / {len(s):,}, mean {s.mean():.2f}, SD {s.std():.2f}")
        if s.nunique() <= 20:
            vc = s.value_counts().sort_index()
            print("  value counts:", {(int(k) if float(k).is_integer() else float(k)): int(v) for k, v in vc.items()})
        else:
            print("  quantiles:", s.describe().round(2).to_dict())

    for col in ["final_emotion_label", "default_emotion_label", "expected_emotion_label",
                "expected_emotion_source", "self_reported_emotion_1", "flagged_outliers"]:
        if col in labelled:
            print(f"\n{col} distribution (labelled trials):")
            print(labelled[col].value_counts(dropna=False).to_string())

    if "cohort" in lab:
        print("\nCohorts: trials", lab["cohort"].value_counts(dropna=False).to_dict())
        print("Cohorts: participants", lab.groupby("cohort")["pid"].nunique().to_dict())
        print("Cohorts: labelled participants", labelled.groupby("cohort")["pid"].nunique().to_dict())
    if "video_theme" in labelled:
        print(f"\nDistinct video_theme values: {labelled['video_theme'].nunique()}; the 15 most frequent:")
        print(labelled["video_theme"].value_counts().head(15).to_string())
    if "video_presentation_order" in labelled:
        o = pd.to_numeric(labelled["video_presentation_order"], errors="coerce")
        print("\nvideo_presentation_order:", o.describe().round(1).to_dict())

    section("1b. Rough preview of rating variance (the formal analysis needs mixed-effects models)")
    for col in ["rating_valence", "rating_arousal", "rating_dominance"]:
        if col not in labelled:
            continue
        d = labelled.assign(y=pd.to_numeric(labelled[col], errors="coerce"))
        if d["y"].notna().sum() < 100 or d["y"].std() == 0:
            print(f"{col}: too few valid values or no variation, skipped")
            continue
        print(f"{col}: clip alone explains {eta2(d, 'y', 'video'):.1%}, participant alone {eta2(d, 'y', 'pid'):.1%}, "
              f"both together {additive_r2(d, 'y', 'video', 'pid'):.1%}, remainder (interaction + noise) {1 - additive_r2(d, 'y', 'video', 'pid'):.1%}")

    section("1c. Preview of rewatch consistency (same person watching the same clip twice)")
    for col in ["rating_valence", "rating_arousal"]:
        if col not in labelled:
            continue
        d = labelled.assign(y=pd.to_numeric(labelled[col], errors="coerce")).dropna(subset=["y"])
        d["dev"] = d["y"] - d.groupby("video")["y"].transform("mean")
        if "video_presentation_order" in d:
            d = d.sort_values(["pid", "video", "day_n", "video_presentation_order"])
        else:
            d = d.sort_values(["pid", "video", "day_n"])
        g = d.groupby(["pid", "video"])
        first, second = g.nth(0), g.nth(1)
        pairs = first.merge(second, on=["pid", "video"], suffixes=("_1", "_2"))
        if len(pairs) < 30:
            print(f"{col}: too few rewatch pairs ({len(pairs)}), skipped")
            continue
        r_raw = np.corrcoef(pairs["y_1"], pairs["y_2"])[0, 1]
        r_dev = np.corrcoef(pairs["dev_1"], pairs["dev_2"])[0, 1]
        same_day = (pairs["day_n_1"] == pairs["day_n_2"]).mean()
        print(f"{col}: {len(pairs):,} pairs ({same_day:.0%} on the same day); raw rating correlation r = {r_raw:.2f}; "
              f"personal deviation score (rating minus clip mean) correlation r = {r_dev:.2f}")


# ---------- 2. matching labels to recordings ----------
def sec_overlap():
    lab, labelled = G["lab"], G["labelled"]
    test_p = set(lab.loc[lab.is_test, "pid"])
    lab_p, all_p = set(labelled.pid), set(lab.pid)
    lab_sessions = set(zip(labelled.pid, labelled.day_n))
    all_sessions = set(zip(lab.pid, lab.day_n))
    for sub in ["CURATED", "PREPROCESSED"]:
        inv = G.get(sub, {})
        ev = {k for k, v in inv.items() if "emotion-video" in v}
        rec_p = {k[0] for k in inv}
        print(f"\n[{sub}]")
        print(f"  Labelled participants with recordings: {len(lab_p & rec_p)} / {len(lab_p)}")
        print(f"  Test participants with recordings: {len(test_p & rec_p)} / {len(test_p)}")
        a = sorted(rec_p - all_p)
        print(f"  Participants with recordings but absent from the labels table: {len(a)} {a[:40]}")
        b = sorted(rec_p & (all_p - lab_p - test_p))
        print(f"  Participants with recordings, in the table, but without final labels: {len(b)} {b[:40]}")
        c = sorted(lab_sessions - ev)
        print(f"  Labelled session days with a video-watching recording: {len(lab_sessions & ev)} / {len(lab_sessions)}; missing recordings: {c[:40]}")
        d = sorted(ev - all_sessions)
        print(f"  Video-watching recordings whose day is not in the table: {len(d)} {d[:40]}")
        usable = pd.Series(list(zip(labelled.pid, labelled.day_n))).isin(ev).sum()
        print(f"  Directly usable trials (labelled, with a matching recording): {int(usable):,} / {len(labelled):,}")


# ---------- 3. participants_train.csv ----------
def sec_participants():
    raw = pd.read_csv(PAR, dtype=str, keep_default_na=False)
    print(f"Rows: {len(raw)}   columns: {list(raw.columns)}")
    print("Rows containing TESTSUBJECT:", int((raw == "TESTSUBJECT").any(axis=1).sum()))
    p = pd.read_csv(PAR, na_values=["TESTSUBJECT"])
    p["pid"] = p["participant_id"].map(norm_pid)
    print("Duplicate participant_id:", int(p["pid"].duplicated().sum()))
    print("Missing %:", (p.isna().mean() * 100).round(1).to_dict())
    if "cohort" in p:
        print("Cohort:", p["cohort"].value_counts(dropna=False).to_dict())
    if "gender" in p:
        print("Gender:", p["gender"].value_counts(dropna=False).to_dict())
    if "age" in p:
        a = pd.to_numeric(p["age"], errors="coerce")
        print("Age:", a.describe().round(1).to_dict())
        bins = [0, 20, 25, 30, 40, 50, 60, 120]
        names = ["<=20", "21-25", "26-30", "31-40", "41-50", "51-60", ">60"]
        print("Participants per age band:", pd.cut(a, bins, labels=names).value_counts().reindex(names).astype(int).to_dict())
    pp = set(p["pid"])
    if "lab" in G:
        lp = set(G["lab"].pid)
        print(f"Overlap with the labels table: {len(lp & pp)}; only in the participants table: {len(pp - lp)}; only in the labels table: {len(lp - pp)}")
    rec_p = {k[0] for k in G.get("CURATED", {})}
    print(f"Participants with recordings who are in the participants table: {len(rec_p & pp)} / {len(rec_p)}")


# ---------- 4. markers.csv ----------
def sec_markers():
    m = pd.read_csv(MAR)
    print(f"Rows: {len(m)}   columns: {list(m.columns)}")
    print(m.to_string())
    if "labelled" not in G:
        return
    cols = {c.lower().strip(): c for c in m.columns}
    sc, ec = cols.get("start marker"), cols.get("emotion or task")
    if not (sc and ec) or "start_marker" not in G["labelled"]:
        print("(Start Marker / Emotion or task columns not found; consistency check skipped)")
        return
    mp = dict(zip(pd.to_numeric(m[sc], errors="coerce"), m[ec].astype(str).str.strip().str.lower()))
    L = G["labelled"].copy()
    L["marker_emotion"] = pd.to_numeric(L["start_marker"], errors="coerce").map(mp)
    print(f"\nLabelled trials whose start_marker is found in markers.csv: {L['marker_emotion'].notna().mean():.1%}")
    print("Share of trials where the marker emotion agrees with each label (only trials that could be looked up):")
    for col in ["default_emotion_label", "expected_emotion_label", "final_emotion_label", "self_reported_emotion_1"]:
        if col in L:
            sub = L[L["marker_emotion"].notna() & L[col].notna()]
            if len(sub):
                agree = (sub["marker_emotion"] == sub[col].astype(str).str.strip().str.lower()).mean()
                print(f"  {col}: {agree:.1%} ({len(sub):,} trials)")


# ---------- 5. metadata.json ----------
def find_example(sub, pattern):
    base = os.path.join(ROOT, sub)
    for pid in sorted(os.listdir(base)):
        d = os.path.join(base, pid)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if re.search(pattern, fn):
                return os.path.join(d, fn)
    return None


def find_segment(segs, task):
    if not isinstance(segs, dict):
        return None
    for k, v in segs.items():
        if task in str(k):
            return v
    return None


def sec_metadata():
    ex = os.path.join(ROOT, "CURATED", "P001", "P001_day-1_metadata.json")
    if not os.path.exists(ex):
        ex = find_example("CURATED", r"_metadata\.json$")
    print(f"Example file: {ex}")
    with open(ex, encoding="utf-8") as f:
        meta = json.load(f)
    summarize(meta, maxdepth=4)

    events = meta.get("events", []) if isinstance(meta, dict) else []
    if events:
        keys = Counter(k for e in events for k in e)
        print(f"\n{len(events)} events; fields and their counts: {dict(keys)}")
        tt = Counter(str(e.get("trial_type")) for e in events)
        print("trial_type distribution:", dict(tt))
        print("\nFirst event of each trial_type (long text truncated):")
        seen = set()
        for e in events:
            t = str(e.get("trial_type"))
            if t in seen:
                continue
            seen.add(t)
            print(f"  [{t}] " + ", ".join(f"{k}={short(v, 50)}" for k, v in e.items()))

    section("5b. Summary of all metadata.json files (CURATED)")
    base = os.path.join(ROOT, "CURATED")
    tt_all, n_files, n_events = Counter(), 0, 0
    seg_tasks = Counter()
    per_session = {}
    inside, partial, outside, no_seg = 0, 0, 0, 0
    residuals = []
    for pid in sorted(os.listdir(base)):
        d = os.path.join(base, pid)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            m = re.match(r"^(P\d+)_day-(\d+)_metadata\.json$", fn)
            if not m:
                continue
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                md = json.load(f)
            n_files += 1
            ev = md.get("events", [])
            n_events += len(ev)
            tt_all.update(str(e.get("trial_type")) for e in ev)
            media = [e for e in ev if e.get("media_file")]
            per_session[(m.group(1), int(m.group(2)))] = len(media)
            segs = (md.get("dataset_export") or {}).get("segments")
            if isinstance(segs, dict):
                seg_tasks.update(str(k) for k in segs)
            seg = find_segment(segs, "emotion")
            if not isinstance(seg, dict):
                no_seg += len(media)
                continue
            r = seg.get("alignment_max_residual_s")
            if isinstance(r, (int, float)):
                residuals.append(r)
            o, dur = seg.get("metadata_time_origin_s"), seg.get("duration_s")
            if not isinstance(o, (int, float)) or not isinstance(dur, (int, float)):
                no_seg += len(media)
                continue
            for e in media:
                on, du = e.get("onset_s"), e.get("duration_s") or 0
                if not isinstance(on, (int, float)):
                    continue
                s0 = on - o
                if 0 <= s0 and s0 + du <= dur:
                    inside += 1
                elif s0 + du > 0 and s0 < dur:
                    partial += 1
                else:
                    outside += 1
    print(f"metadata files: {n_files}, total events: {n_events:,}")
    print("Overall trial_type distribution:", dict(tt_all.most_common()))
    print("Task names in segments:", dict(seg_tasks))
    print(f"Events with a media_file (video events): fully inside an emotion-video segment {inside:,}, partly inside {partial:,}, "
          f"outside any segment {outside:,}, no segment information {no_seg:,}")
    if residuals:
        print("alignment_max_residual_s distribution:", pd.Series(residuals).describe().round(4).to_dict())
    if "labelled" in G:
        lab = G["lab"]
        cnt = lab.groupby(["pid", "day_n"]).size()
        both = [k for k in per_session if k in cnt.index]
        diff = pd.Series([per_session[k] - cnt[k] for k in both])
        print(f"\nSame session day: number of video events minus rows in the labels table ({len(both)} session days):")
        print("  session days with exactly equal counts:", int((diff == 0).sum()), "  distribution of differences:", diff.value_counts().sort_index().head(20).to_dict())


# ---------- 6. record_map ----------
def longest_dict_list(obj, best=None):
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
        if best is None or len(obj) > len(best):
            best = obj
    if isinstance(obj, dict):
        for v in obj.values():
            best = longest_dict_list(v, best)
    elif isinstance(obj, list):
        for v in obj:
            best = longest_dict_list(v, best)
    return best


def sec_recordmap():
    ex = os.path.join(ROOT, "CURATED", "P001", "P001_day-1_task-resting-state_multimodal.record_map")
    if not os.path.exists(ex):
        ex = find_example("CURATED", r"resting-state_multimodal\.record_map$")
    print(f"Example file: {ex} ({os.path.getsize(ex):,} bytes)")
    with open(ex, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        print("Format: not JSON. First 40 lines:")
        for line in txt.splitlines()[:40]:
            print("  " + line[:160])
        return
    print("Format: JSON. Structure:")
    summarize(obj, maxdepth=3)
    rows = longest_dict_list(obj)
    if rows:
        t = pd.DataFrame(rows)
        print(f"\nThe longest list of entries has {len(t)} entries, fields: {list(t.columns)}")
        for c in t.columns:
            n = t[c].astype(str).nunique()
            if n <= 30:
                print(f"  value counts of {c}: {t[c].astype(str).value_counts().to_dict()}")
        print("\nAll entries (each field truncated to 40 characters):")
        print(t.astype(str).apply(lambda s: s.str.slice(0, 40)).to_string())


# ---------- 7. BDF file header (optional, needs pyedflib) ----------
def sec_bdf():
    try:
        import pyedflib
    except ImportError:
        print("pyedflib is not installed; skipping this section (optional: pip install pyedflib)")
        return
    ex = os.path.join(ROOT, "CURATED", "P001", "P001_day-1_task-resting-state_multimodal.bdf")
    if not os.path.exists(ex):
        ex = find_example("CURATED", r"resting-state_multimodal\.bdf$")
    print(f"Example file: {ex} (header only, no signals read)")
    f = pyedflib.EdfReader(ex)
    try:
        n = f.signals_in_file
        t = pd.DataFrame({
            "channel": f.getSignalLabels(),
            "sampling rate": [f.getSampleFrequency(i) for i in range(n)],
            "unit": [f.getPhysicalDimension(i) for i in range(n)],
            "physical min": [f.getPhysicalMinimum(i) for i in range(n)],
            "physical max": [f.getPhysicalMaximum(i) for i in range(n)],
        })
        print(f"Channels: {n}, duration: {f.getFileDuration()} s")
        print("Sampling rates:", t["sampling rate"].value_counts().to_dict())
        print("Units:", t["unit"].value_counts().to_dict())
        print(t.to_string())
    finally:
        f.close()


if __name__ == "__main__":
    run("0. Inventory of recording files", sec_inventory)
    run("1. labels_train.csv", sec_labels)
    run("2. Matching labels to recordings", sec_overlap)
    run("3. participants_train.csv", sec_participants)
    run("4. markers.csv", sec_markers)
    run("5. Structure of metadata.json (example)", sec_metadata)
    run("6. Structure of record_map (example)", sec_recordmap)
    run("7. BDF file header (example)", sec_bdf)
    print(f"\nDone. Results saved to: {OUT}")
