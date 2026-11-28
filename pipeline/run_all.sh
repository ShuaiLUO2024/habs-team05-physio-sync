#!/usr/bin/env bash
# Runs the full pipeline (steps 1-14) in this folder.
# Usage: bash run_all.sh /path/to/multimodal-eeg-emotion
set -e
DATA="$(cd "${1:?usage: bash run_all.sh /path/to/multimodal-eeg-emotion}" && pwd)"
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
echo "==== Step 1: data inventory (optional) ===="
"$PY" inspect_data.py "$DATA"
echo "==== Step 2: trial table ===="
"$PY" build_trials.py "$DATA"
echo "==== Step 3: eye-tracker timing check ===="
"$PY" eye_alignment_check.py "$DATA"
echo "==== Step 4: pilot (exploration sample) ===="
"$PY" isc_main.py "$DATA"
echo "==== Step 5: confirmatory analysis ===="
"$PY" isc_confirm.py "$DATA"
echo "==== Step 6: emotion-category follow-up ===="
"$PY" isc_category.py
echo "==== Step 7: video features + presentation check ===="
"$PY" video_features.py "$DATA"
echo "==== Step 8: control for visual content ===="
"$PY" isc_visual.py
echo "==== Step 9: robustness of the visual control ===="
"$PY" isc_visual_robust.py
echo "==== Step 10: clip-level multimodal fusion ===="
"$PY" isc_multimodal.py
echo "==== Step 11: multimodal deep learning (GPU) ===="
"$PY" dl_multimodal.py
echo "==== Step 12: physiology beyond the stimulus (GPU) ===="
"$PY" dl_stacking.py
echo "==== Step 13: CLIP semantic baseline (GPU) ===="
"$PY" clip_semantic.py "$DATA"
echo "==== Step 14: train the Video Audience Predictor ===="
"$PY" build_predictor.py
echo "==== Done. Start the app with: $PY app.py ===="
