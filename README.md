# Conformal Risk-Calibrated Uncertainty-Gated Decision Making for Resource-Aware Edge-Based Face Recognition Under Poor Image Quality

A research prototype for face recognition on a laptop that decides *when not to decide*. Instead of always naming the closest enrolled person, it combines FaceNet similarity, a conformal p-value calibrated on people who are **not** enrolled, and measured image quality. It then returns one of four actions: `ACCEPT`, `REJECT`, `ENHANCE_AND_RETRY` or `CAPTURE_ANOTHER_FRAME`.

> **Research prototype, not a production biometric security system.** All thresholds are provisional engineering choices and have not been validated. No accuracy, error rate or statistical guarantee has been measured on real data yet. No legal or regulatory compliance is claimed.

## Status

Steps 1–12 are implemented. The Step 12 evaluation framework is complete and tested, but **no real-data experiment has been run**: no documented, consented face dataset is available yet. `results/` therefore holds only `PENDING.md`. See `research_report.md`.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 2 | `modules/face_detection.py` | MTCNN face boxes, confidences and landmarks |
| 3 | `modules/face_recognition.py` | FaceNet (InceptionResnetV1, vggface2) 512-d embeddings and local enrollment |
| 4 | `modules/image_quality.py` | Blur, brightness, contrast and resolution of the face crop |
| 5 | `modules/image_enhancement.py` | Adaptive denoise, gamma, CLAHE and sharpening (the original is always kept) |
| 6 | `modules/open_set_recognition.py` | Best candidate, or no match, against a provisional threshold |
| 7 | `modules/conformal_calibration.py` | Conformal p-value against non-enrolled calibration identities |
| 8 | `modules/decision_engine.py` | Uncertainty-gated choice of one of the four actions |
| 9 | `modules/sequential_evidence.py` | Several frames handled as correlated evidence; p-values are never multiplied |
| 10 | `modules/resource_monitor.py` | Latency, CPU, memory and device. Energy is reported as unavailable, never estimated |
| 11 | `app.py`, `ui/` | Local Streamlit dashboard |

## Installation (Windows CMD)

Tested with Python 3.12.6. Python 3.13 will not work: facenet-pytorch pins PyTorch 2.2, which has no 3.13 wheels. If `python` opens the Microsoft Store, install Python from python.org, or use the `py` launcher instead of `python` in the commands below.

```
cd C:\Users\Sandhya\biometric_project
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt --only-binary=:all:
```

- `--only-binary=:all:` makes pip use pre-built wheels. Without it, pip may try to compile packages and fail with "Microsoft Visual C++ 14.0 or greater is required".
- Keep the `numpy<2` and `pyarrow<20` pins. facenet-pytorch needs NumPy 1.x, and newer pyarrow wheels need NumPy 2. Installing `streamlit` on its own can upgrade NumPy and break facenet-pytorch, so always install from `requirements.txt`.

## Launching the app

```
cd C:\Users\Sandhya\biometric_project
venv\Scripts\activate.bat
streamlit run app.py
```

Then open http://localhost:8501 in a browser. Stop the server with `Ctrl+C` in the CMD window.

`.streamlit/config.toml` sets three things:
- the server listens on `localhost` only;
- Streamlit's anonymous usage statistics are turned off;
- uploads are limited to 10 MB.

Running `python app.py` only prints the launch command.

### Typical use

1. **Face enrollment.** Enroll people who have given permission. Prefer pseudonymous IDs such as `person_001`.
2. **Calibration.** Add images of *different* people who are not enrolled and not in the final test set, then build and save the calibration. At least 19 samples are needed for `alpha = 0.05`.
3. **Face recognition.** Upload a query image, optionally run enhancement, and read the decision.
4. **Decision explanation, Resource monitoring and Decision history.** Review the results.

Enrolling or removing people changes the gallery. An existing calibration then becomes **stale** and must be rebuilt; the app warns about this and asks for confirmation.

## Experimental evaluation (Step 12)

Place a documented, consented dataset here:

```
data\experiment_dataset\
    dataset_card.json          name, source, license, consent_confirmed: true, consent_statement
    person_001\img1.jpg ...    one folder per person, pseudonymous IDs (letters, digits, _ or -)
    person_002\...
    split.json                 optional: {"gallery": [...], "calibration": [...], "test_unknown": [...]}
```

Then run:

```
cd C:\Users\Sandhya\biometric_project
venv\Scripts\activate.bat
python -m modules.experiment_runner check
python -m modules.experiment_runner run
python -m modules.experiment_runner run --conditions original blur_sigma4 dark_0.2 --max-identities 60
```

- **Outputs:** each run writes to a new `results\run_<UTC time>\` folder (existing runs are never overwritten). It contains CSV metric tables, JSON configuration and manifest, a leakage report, plots and `STATUS.md`.
- **Without a dataset:** only `results\PENDING.md` and `results\PENDING_experiment_plan.json` are written, with no metrics and no charts.
- **Identity groups:** gallery, calibration and unknown-test identities are kept disjoint, and the run stops on any overlap.
- **No tuning:** no threshold is tuned on test data. The decision-relevant configuration is hashed before and after every run.

## Model downloads

- **MTCNN:** the detection weights ship inside the `facenet-pytorch` package. No download is needed.
- **FaceNet (vggface2):** about 110 MB, downloaded **once** from the facenet-pytorch GitHub release the first time the model is loaded, and cached in `%USERPROFILE%\.cache\torch\checkpoints\`. After that everything runs offline. Without internet on that first run, the app shows a "models could not be loaded" message instead of crashing.

## Local data storage

Everything stays on this computer, and no cloud API is used.

| What | Where | Contents |
|---|---|---|
| Enrollment gallery | `data\enrollment\enrollment_db.npz` | 512-d embeddings, labels, model name (no images) |
| Calibration scores | `data\calibration\calibration_scores.json` | similarity scores, pseudonymous IDs, quality categories, configuration (no images, no embeddings) |
| Calibration images (optional) | `data\calibration\<identity_id>\` | only if you place images there yourself for the folder build option |
| Decision log | `data\decision_log.jsonl` | action, reason, scores, quality, retry counts, timestamp, policy version |
| Sequential session log | `data\sequential_evidence_log.jsonl` | per-session summaries |
| Resource log | `data\resource_log.jsonl` | latency, CPU, memory, device, energy status |
| Removed files | `data\trash\` | files "deleted" in the app are moved here and can be restored |

Uploaded images are kept in application memory only and are never written to disk. Use **Clear uploaded images from memory** in the sidebar to drop them. Do not commit `data/` to version control.

## Tests

```
venv\Scripts\activate.bat
python -m pytest tests -v
```

- **UI tests** (`tests/test_app_ui.py`) use Streamlit's `AppTest` with mocked models.
- **Service tests** (`tests/test_ui_services.py`) cover the app logic. They include one test that runs the real pretrained models.
- **Skipped tests:** tests marked `[REAL FACE]` are skipped until a real face photo is placed in `data\test\` or the `FACE_TEST_IMAGE` environment variable points to one.
- **Synthetic and mocked tests** check the implementation, not real-world accuracy.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit entry point |
| `ui/services.py` | App logic (validation, enrollment, recognition, calibration, data operations) with no Streamlit code |
| `ui/components.py` | Reusable display components |
| `ui/views.py` | The app pages |
| `modules/` | Pipeline modules (Steps 2–10) and evaluation (`experiment_runner.py`, `evaluation_metrics.py`, `degradations.py`) |
| `results/` | Experiment outputs (currently PENDING only) |
| `research_report.md` | Research report |
| `config.py` | All settings, with provisional values marked |
| `tests/` | Automated tests |
| `data/` | Local data (see above) |
| `.streamlit/config.toml` | Local-only Streamlit settings |
