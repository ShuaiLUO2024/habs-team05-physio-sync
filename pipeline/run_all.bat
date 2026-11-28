@echo off
rem Runs the full pipeline (steps 1-14) in this folder.
rem Usage: run_all.bat "D:\multimodal-eeg-emotion"   (absolute path to the HABS dataset;
rem        without an argument the scripts use D:\multimodal-eeg-emotion)
cd /d "%~dp0"
echo ==== Step 1: data inventory (optional) ====
python inspect_data.py %1
echo ==== Step 2: trial table ====
python build_trials.py %1
echo ==== Step 3: eye-tracker timing check ====
python eye_alignment_check.py %1
echo ==== Step 4: pilot (exploration sample) ====
python isc_main.py %1
echo ==== Step 5: confirmatory analysis ====
python isc_confirm.py %1
echo ==== Step 6: emotion-category follow-up ====
python isc_category.py
echo ==== Step 7: video features + presentation check ====
python video_features.py %1
echo ==== Step 8: control for visual content ====
python isc_visual.py
echo ==== Step 9: robustness of the visual control ====
python isc_visual_robust.py
echo ==== Step 10: clip-level multimodal fusion ====
python isc_multimodal.py
echo ==== Step 11: multimodal deep learning (GPU) ====
python dl_multimodal.py
echo ==== Step 12: physiology beyond the stimulus (GPU) ====
python dl_stacking.py
echo ==== Step 13: CLIP semantic baseline (GPU) ====
python clip_semantic.py %1
echo ==== Step 14: train the Video Audience Predictor ====
python build_predictor.py
echo ==== Done. Start the app with: python app.py ====
pause
