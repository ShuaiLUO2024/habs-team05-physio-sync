# Physiological synchrony and video-induced arousal

HABS Neuro-AI Hackathon 2026 · Theme 01 Multimodal AI · Team 05

When many people watch the same video, their physiological responses partly synchronise. Using the HABS EEG-emotion dataset (312 participants, 252 ten-second clips), we tested whether this inter-subject correlation (ISC) indexes video-induced arousal, and whether viewers' physiology carries affective information beyond the video itself. This repository contains the full analysis pipeline and the **Video Audience Predictor**, an app that predicts how an audience will respond to a new video.

## Key findings

| Question | Answer |
| --- | --- |
| Does synchrony track a clip's arousal? | Yes, in a pre-specified test on an independent sample of 192 participants: clip-level synchrony of horizontal eye movements (HEOG) predicted clip arousal (Spearman ρ = 0.25, p = 0.0002). EEG, blinks, vertical eye movements and heart rate also survived Holm correction; valence did not. |
| Does it track one person's arousal? | No. All 18 individual-level tests were equivalent to zero (bounds ±0.05). |
| Is it just the video's motion? | Visual motion explains the eye-movement effect; EEG and heart-rate synchrony keep their arousal information. |
| Can a network read clip affect from viewers' physiology? | Yes. A multimodal 1-D CNN predicted the arousal and valence of unseen clips at ρ = 0.50 and 0.51. |
| Does physiology add to a model of the video? | No. CLIP predicted arousal and valence from ten frames at ρ = 0.80 and 0.88 (0.67 and 0.68 without any training), and adding physiology changed ρ by at most 0.002. |

![Figure 1: synchrony-arousal correlations before and after controlling visual dynamics](docs/fig1_visual_control.png)

*Visual dynamics explain eye-movement but not EEG or heart-rate synchrony (244 clips). (a) Synchrony–arousal correlation before and after controlling visual dynamics, with 95% CIs. (b) Visual dynamics versus synchrony, controlling arousal and emotion category.*

![Figure 2: prediction accuracy of physiology, stimulus and CLIP models](docs/fig2_physiology_vs_clip.png)

*Viewers' physiology versus models of the video (252 held-out clips, three-seed ensembles, 95% CIs). (a) Accuracy for clip arousal and valence. (b) Partial correlation of physiology predictions with clip ratings as each description of the video is added.*

## Video Audience Predictor

Upload a video and the app reports:

- the expected mean arousal and valence of an audience (1–9 scale) and where the video ranks among the 252 dataset clips;
- the expected synchrony of each physiological signal (EEG, eye movements, blinks, heart rate, EDA, respiration);
- how many viewers an experiment needs to detect that synchrony, and to reach a chosen reliability of the group-average response (Spearman–Brown);
- the five most similar dataset clips and their measured results.

Predictions use only the video: a CLIP embedding plus 13 audiovisual features, fed to ridge regression. Cross-validated accuracy on the 252 clips is ρ = 0.77 for arousal and 0.86 for valence, and the app shows the accuracy next to every prediction.

```
cd pipeline
python build_predictor.py            # once; needs the outputs of steps 5, 7 and 13
python app.py                        # opens http://127.0.0.1:7860 in the browser
python app.py --video my_clip.mp4    # prints the results in the terminal instead
```

The trained model file (`predictor_model.pkl`) is not included because it contains clip-level ratings and synchrony derived from the HABS dataset. Build it locally after running the pipeline.

## Multimodal network

![Model schematic](docs/model_schematic.png)

(a) One 1-D CNN encoder per modality, concatenated with modality dropout and passed to a fusion head, predicts the clip's mean rating by the other viewers from one viewer's 10-s signals. Folds are grouped by video, so test clips are never seen in training. (b) Clip-level late fusion with the stimulus network and CLIP, and partial correlations of the physiology predictions as the video is described more completely.

## Repository layout

```
pipeline/   analysis scripts for steps 1-14 (run in this order), run_all.bat and run_all.sh
docs/       result figures and the model schematic
```

## Pipeline

Every script reads and writes files in its own folder (`pipeline/`). Each writes a `*_summary.txt` with its results and, for most steps, a figure.

| Step | Script | What it does | Main outputs |
| --- | --- | --- | --- |
| 1 | `inspect_data.py` | Dataset overview: files, label tables, labels vs recordings (optional) | `data_summary.txt` |
| 2 | `build_trials.py` | Matches each rating to its video event and locates every trial in the recordings | `trials.csv`\*, `trial_summary.txt` |
| 3 | `eye_alignment_check.py` | Checks eye-tracker timing against the EOG; shows why the eye tracker is excluded | `eye_alignment_summary.txt` |
| 4 | `isc_main.py` | Pilot on the exploration sample (120 participants): signals, ISC, reliability, first tests | `isc_main_summary.txt` |
| 5 | `isc_confirm.py` | Pre-specified confirmatory test in the independent sample (192 participants) | `isc_confirm_summary.txt`, `isc_confirm_results.csv` |
| 6 | `isc_category.py` | Controlling emotion category: confounding or over-control? | `isc_category_summary.txt` |
| 7 | `video_features.py` | 13 audiovisual features per clip and a check of how long each clip was shown | `video_features.csv` |
| 8 | `isc_visual.py` | Synchrony–arousal associations controlling the audiovisual features | `isc_visual_summary.txt` |
| 9 | `isc_visual_robust.py` | Robustness of the visual control: covariate sets, single features, reverse direction | `isc_visual_robust_summary.txt` |
| 10 | `isc_multimodal.py` | Clip-level fusion: does synchrony add to the video features? | `isc_multimodal_summary.txt` |
| 11 | `dl_multimodal.py` | Multimodal 1-D CNN on one viewer's signals (GPU recommended) | `dl_summary.txt` |
| 12 | `dl_stacking.py` | Seed ensembles, late fusion and physiology beyond the stimulus network (GPU) | `dl_stacking_summary.txt` |
| 13 | `clip_semantic.py` | CLIP ViT-L/14 zero-shot and ridge baselines; physiology beyond CLIP (GPU) | `clip_summary.txt` |
| 14 | `build_predictor.py`, `app.py` | Trains and runs the Video Audience Predictor | `predictor_model.pkl`\* |

\* Kept on your machine only (see [Data and privacy](#data-and-privacy)).

## Setup and running

1. Install Python 3.10 or newer, then `pip install -r requirements.txt`. For the GPU steps, install a CUDA build of PyTorch first (see pytorch.org).
2. Request access to the gated dataset [HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) on Hugging Face and download it.
3. Copy `bdf_loader.py` from the [HABS hackathon template](https://github.com/HABS-BRAIN/habs-hackathon-template) (`starting_notebooks/bdf_loader.py`) into `pipeline/`. Steps 3–5 need it; it is not redistributed here.
4. Run the whole pipeline, giving the absolute path of the dataset folder:
   - Windows: `pipeline\run_all.bat "D:\multimodal-eeg-emotion"`
   - macOS or Linux: `bash pipeline/run_all.sh /path/to/multimodal-eeg-emotion`

   You can also run the scripts one at a time in the order above, for example `python build_trials.py D:\multimodal-eeg-emotion`. Scripts that read recordings or videos take the dataset folder as their first argument; without it they use `D:\multimodal-eeg-emotion`.

Optional settings (environment variables):

| Variable | Default | Meaning |
| --- | --- | --- |
| `ISC_N_PART` | 120 | Participants in the pilot (step 4); 0 = all |
| `ISC_N_EXPLORE` | 120 | Size of the exploration sample in step 5; must equal the pilot |
| `ISC_KREF` | 15 | Reference viewers for each ISC |
| `ISC_WORKERS` | 8 | Parallel processes when reading recordings |
| `EYE_N_REC` | 40 | Recordings checked in step 3 |
| `VIS_WINDOW` | `10s` | Feature window in step 8 (`10s` or `full`) |
| `DL_FAST` | 0 | 1 = quick test run of steps 11–12 |
| `CLIP_MODEL` | `openai/clip-vit-large-patch14` | CLIP model for step 13 |

## Pre-specified analysis

The confirmatory plan was fixed in the header of `pipeline/isc_confirm.py` before the confirmation sample was analysed: the primary test, secondary tests with Holm correction, the negative control, equivalence bounds and robustness checks. The script prints the plan at the top of its summary. The header was originally written in Chinese; this repository contains the English translation.

## Data and privacy

Trial-level files (`trials.csv`, `*_trials*.csv`, `*_cache*.pkl`, `video_timeseries.npz`, `eye_alignment_windows.csv`) and files derived from the dataset (`clip_embeddings.npz`, `predictor_model.pkl`) stay on your machine under the HABS dataset licence, and `.gitignore` excludes them. Summaries and results tables contain aggregate statistics only. Eye-tracker data are used only in step 3, to document their timing problem (misaligned in 37 of 39 checked recordings).

## Team

Team 05: Valentin Jin, Shuai Luo, Chuan Li

Code and text were drafted with an AI assistant (Claude, Anthropic); the team ran all analyses.

## License

Code: MIT (see [LICENSE](LICENSE)). The HABS dataset is distributed under its own licence.
