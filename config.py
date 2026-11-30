"""Central configuration for the project.

All paths are local. No face data or images are ever sent to a network service.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all local, relative to the project root)
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ENROLLMENT_DIR = DATA_DIR / "enrollment"    # reference faces of known identities
CALIBRATION_DIR = DATA_DIR / "calibration"  # held-out set for conformal calibration
TEST_DIR = DATA_DIR / "test"                # evaluation set
MODELS_DIR = BASE_DIR / "models"            # locally stored model weights

# --------------------------------------------------------------------------
# Privacy / runtime
# --------------------------------------------------------------------------
LOCAL_ONLY = True  # face processing must stay on this machine
ALLOW_NETWORK_UPLOAD = False

# --------------------------------------------------------------------------
# Face detection (MTCNN)
# --------------------------------------------------------------------------
DETECTION = {
    "min_face_size": 20,                 # smallest face in pixels
    "thresholds": (0.6, 0.7, 0.7),       # MTCNN P-Net / R-Net / O-Net thresholds
    "min_confidence": 0.90,              # drop detections below this probability
}

# --------------------------------------------------------------------------
# Face recognition (FaceNet / InceptionResnetV1)
# --------------------------------------------------------------------------
RECOGNITION = {
    "pretrained": "vggface2",
    "embedding_dim": 512,
    "input_size": 160,  # FaceNet input is 160 x 160 pixels
    "enrollment_file": ENROLLMENT_DIR / "enrollment_db.npz",
    # PROVISIONAL placeholder, NOT scientifically validated. It is only used to
    # label results as "above/below the provisional threshold" until proper
    # open-set recognition and calibration are built in later steps.
    # Set to None to disable the flag completely.
    "provisional_threshold": 0.5,
}

# --------------------------------------------------------------------------
# Open-set recognition (modules/open_set_recognition.py)
# --------------------------------------------------------------------------
OPEN_SET = {
    # PROVISIONAL placeholder, NOT scientifically validated and NOT tuned on any
    # data. A score at or above it gives KNOWN_CANDIDATE, below it gives
    # UNKNOWN_CANDIDATE. It does not guarantee any false-acceptance rate. Proper
    # calibration comes in a later step.
    "provisional_threshold": 0.5,
}

# --------------------------------------------------------------------------
# Image quality assessment (modules/image_quality.py)
# --------------------------------------------------------------------------
# HEURISTIC starting values chosen by hand. They are NOT scientifically
# validated and NOT tuned on this project's data. Each measurement is judged
# GOOD / MODERATE / POOR against these cut-offs, and the overall category is the
# worst of the four. Re-tune them on your own calibration data later.
QUALITY = {
    "blur_reference_size": 112,  # crops are resized to this square before the blur
                                 # measurement so scores are comparable (None = off)
    "blur_poor_below": 30.0,     # Laplacian variance below this -> POOR
    "blur_moderate_below": 80.0, # below this -> MODERATE
    "brightness_poor_below": 40.0,   # mean gray level (0-255): very dark -> POOR
    "brightness_moderate_below": 70.0,
    "brightness_moderate_above": 190.0,
    "brightness_poor_above": 220.0,  # very bright -> POOR
    "contrast_poor_below": 15.0,     # gray-level standard deviation
    "contrast_moderate_below": 30.0,
    "min_side_poor_below_px": 40,    # shortest side of the crop, in pixels
    "min_side_moderate_below_px": 80,
}

# --------------------------------------------------------------------------
# Adaptive image enhancement (modules/image_enhancement.py)
# --------------------------------------------------------------------------
# HEURISTIC starting values, NOT validated. Whether enhancement helps
# recognition has not been tested in this project; compare with and without it
# on real data before relying on it.
ENHANCEMENT = {
    "enabled_methods": ("denoise", "gamma", "clahe", "sharpen"),
    "act_on_levels": ("MODERATE", "POOR"),  # quality levels that trigger a fix
    # CLAHE (local contrast)
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid": 8,
    # Gamma (brightness): pick the gamma that moves the mean gray level to the target
    "gamma_target_brightness": 120.0,
    "gamma_min": 0.5,   # strongest darkening allowed
    "gamma_max": 2.5,   # strongest brightening allowed
    "gamma_skip_if_within": 0.05,  # ignore gamma changes smaller than this
    # Denoising
    "denoise_method": "nlm",       # "nlm" (non-local means) or "bilateral"
    "denoise_strength": 3.0,       # MINIMUM strength, low on purpose to keep facial detail
    "denoise_sigma_factor": 0.6,   # strength = factor * estimated noise, kept within [min, max]
    "denoise_max_strength": 10.0,  # cap: above this, skin texture starts to disappear
    "noise_sigma_denoise_above": 6.0,  # estimated noise (gray levels) that triggers denoising
    # Sharpening (unsharp mask)
    "sharpen_amount": 0.5,
    "sharpen_sigma": 1.0,
    # Crops with a shortest side below this get no denoising or sharpening
    "min_side_for_detail_px": 40,
}

# --------------------------------------------------------------------------
# Conformal risk calibration
# --------------------------------------------------------------------------
CONFORMAL = {
    "alpha": 0.05,  # target risk level (placeholder). Only used to work out how many
                    # calibration samples are needed. Nothing is accepted or rejected here.
    "random_seed": 42,
    "calibration_file": CALIBRATION_DIR / "calibration_scores.json",
    # Minimum calibration samples needed before a p-value is reported.
    # None = derive from alpha: ceil(1/alpha) - 1, the smallest n for which the
    # p-value can reach alpha at all (19 for alpha = 0.05).
    "min_calibration_samples": None,
}

# --------------------------------------------------------------------------
# Uncertainty gating (accept / reject / defer)
# --------------------------------------------------------------------------
GATING = {
    "uncertainty_threshold": None,  # set from calibration
    "defer_on_low_quality": True,
}

# --------------------------------------------------------------------------
# Decision policy (modules/decision_engine.py, Step 8)
# --------------------------------------------------------------------------
# Every value below is either
#   STATISTICAL   - a parameter with a statistical meaning (a significance level).
#                   Its VALUE is still a convention you must choose, not a validated result.
#   PROVISIONAL   - an engineering choice made by hand. NOT scientifically validated,
#                   NOT tuned on data. Re-tune on held-out data in the final evaluation.
# DECISION_POLICY_STATUS records which is which, and the engine prints it.
# The conformal significance level lives in CONFORMAL["alpha"] (single source of truth).
DECISION_POLICY = {
    "policy_version": "1.0-provisional",
    # ACCEPT needs ALL of: open-set KNOWN_CANDIDATE, similarity and margin below,
    # conformal p-value <= CONFORMAL["alpha"], adequate quality, enough frames.
    "accept_min_similarity": 0.5,   # best cosine similarity needed
    "accept_min_margin": 0.05,      # best minus second-best similarity (needs >= 2 identities)
    "accept_quality_categories": ("GOOD", "MODERATE"),
    "min_frames_for_accept": 1,     # evidence frames (Step 9 can raise this)
    # REJECT (evidence consistent with an unknown person) needs ALL of: open-set
    # UNKNOWN_CANDIDATE, conformal p-value >= reject_p_at_least, quality in the list below.
    # Poor quality alone can never produce REJECT while retries remain.
    "reject_p_at_least": 0.5,
    "reject_quality_categories": ("GOOD",),
    # Between the two p-value limits the evidence is INCONCLUSIVE and a retry is requested.
    # Enhancement retry: only for these categories and only for problems the Step 5
    # methods can address. Whether it helps recognition is untested.
    "enhance_quality_categories": ("MODERATE", "POOR"),
    "enhancement_retry_limit": 1,   # enhancement attempts per frame
    "frame_retry_limit": 3,         # extra frames after the first
    # Calibration (Step 7) used original crops. A p-value computed on an ENHANCED image
    # is only comparable if the calibration set was built on enhanced images too.
    "require_matching_calibration_for_enhanced_evidence": True,
    # Missing-data behaviour. Allowed: "CAPTURE_ANOTHER_FRAME" or "REJECT".
    "on_missing_evidence": "CAPTURE_ANOTHER_FRAME",
    # What to do when no retry is left and no ACCEPT/REJECT is justified.
    # "REJECT" = fail closed: no identity is granted. It is NOT an unknown-person finding.
    # "CAPTURE_ANOTHER_FRAME" = keep asking (the caller must then stop on its own).
    "on_retry_exhausted": "REJECT",
}
DECISION_POLICY_STATUS = {
    "conformal_alpha (CONFORMAL['alpha'])": "STATISTICAL (value is a convention)",
    "min_frames_for_accept": "PROVISIONAL",
    "accept_min_similarity": "PROVISIONAL",
    "accept_min_margin": "PROVISIONAL",
    "accept_quality_categories": "PROVISIONAL",
    "reject_p_at_least": "PROVISIONAL",
    "reject_quality_categories": "PROVISIONAL",
    "enhance_quality_categories": "PROVISIONAL",
    "enhancement_retry_limit": "PROVISIONAL",
    "frame_retry_limit": "PROVISIONAL",
    "require_matching_calibration_for_enhanced_evidence": "STATISTICAL (keeps the conformal comparison valid)",
    "on_missing_evidence": "PROVISIONAL (safety preference)",
    "on_retry_exhausted": "PROVISIONAL (safety preference)",
}
DECISION_LOG_FILE = DATA_DIR / "decision_log.jsonl"  # local, no images, no embeddings

# --------------------------------------------------------------------------
# Sequential evidence collection (modules/sequential_evidence.py, Step 9)
# --------------------------------------------------------------------------
# Every value below is a PROVISIONAL engineering choice. None is validated or tuned,
# and none carries a statistical guarantee. See SEQUENTIAL_STATUS.
SEQUENTIAL = {
    "max_frames": 6,                 # frames per session, including invalid ones.
                                     # The decision engine's frame_retry_limit is set to max_frames - 1.
    "min_valid_frames": 2,           # usable frames needed before ACCEPT or an unknown-person REJECT
    "aggregation_window": 3,         # the most recent usable frames that are examined together
    "min_candidate_consistency": 1.0,  # share of window frames that must agree (1.0 = all of them)
    "max_consecutive_invalid_frames": 3,  # stop after this many unusable frames in a row (0 = stop at the first)
    "stop_on_actions": ("ACCEPT", "REJECT"),  # actions that end the session
    "log_candidate": False,          # include candidate labels in the local session log
}
SEQUENTIAL_STATUS = {
    "max_frames": "PROVISIONAL",
    "min_valid_frames": "PROVISIONAL",
    "aggregation_window": "PROVISIONAL",
    "min_candidate_consistency": "PROVISIONAL",
    "max_consecutive_invalid_frames": "PROVISIONAL",
    "stop_on_actions": "PROVISIONAL",
    "log_candidate": "PROVISIONAL (privacy preference)",
}
SEQUENTIAL_LOG_FILE = DATA_DIR / "sequential_evidence_log.jsonl"  # local summaries, no images

# --------------------------------------------------------------------------
# Resource-aware edge execution
# --------------------------------------------------------------------------
RESOURCE = {
    "device": "cpu",
    "max_latency_ms": None,
    "max_memory_mb": None,
}

# --------------------------------------------------------------------------
# Resource monitoring and resource-aware execution (modules/resource_monitor.py, Step 10)
# --------------------------------------------------------------------------
# All budget values are PROVISIONAL engineering choices for one laptop. They are not
# benchmarks. The policy NEVER changes recognition thresholds or calibration. In "warn" mode
# it only reports. In "enforce" mode it stops requesting more frames/enhancement once a
# budget is exceeded and RECORDS that it did so (the decision engine then cannot use those
# extra frames, which may lower reliability; this is reported, never hidden).
RESOURCE_POLICY = {
    "mode": "warn",                      # "warn" or "enforce"
    "max_frame_ms": 3000.0,              # per-frame pipeline time budget (None = no limit)
    "max_session_ms": 15000.0,           # whole sequential session (None = no limit)
    "max_process_memory_mb": 2048.0,     # resident memory of this Python process (None = no limit)
    "max_frames": None,                  # optional extra cap on frames; None = use SEQUENTIAL["max_frames"]
    "enhancement_only_when_requested": True,  # run Step 5 only when the decision engine asks for it
    "track_python_allocations": False,   # tracemalloc: slows execution; Python heap only
    "cpu_reliable_min_ms": 100.0,        # stages shorter than this get cpu_reliable = False
}
RESOURCE_POLICY_STATUS = {k: "PROVISIONAL" for k in RESOURCE_POLICY}
RESOURCE_LOG_FILE = DATA_DIR / "resource_log.jsonl"  # local, no images, no embeddings, no labels

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
LOGGING = {
    "level": "INFO",
}

# --------------------------------------------------------------------------
# Streamlit application (app.py, ui/, Step 11)
# --------------------------------------------------------------------------
# Uploaded images are kept in application memory only. They are never written to disk
# (calibration uploads are reduced to scores before anything is saved).
UI = {
    "allowed_extensions": ("jpg", "jpeg", "png", "bmp"),
    "allowed_formats": ("JPEG", "PNG", "BMP"),  # checked from the file content, not only the name
    "max_upload_mb": 10,                        # also set in .streamlit/config.toml
    "max_image_pixels": 40_000_000,             # refuse larger images (decompression-bomb guard)
    "log_decisions": True,                      # write decision summaries to DECISION_LOG_FILE
    "identity_id_pattern": r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$",  # calibration / test identity IDs
    "confirm_word": "DELETE",                   # typed confirmation for destructive operations
}
TRASH_DIR = DATA_DIR / "trash"  # "deleted" local files are moved here, so a deletion can be undone

# --------------------------------------------------------------------------
# Experimental evaluation (modules/experiment_runner.py, Step 12)
# --------------------------------------------------------------------------
# Experiment design choices (PROVISIONAL). They are fixed BEFORE any test data is seen, and the
# runner never tunes a threshold on test data. Change them only before a run, never after
# looking at test results.
RESULTS_DIR = BASE_DIR / "results"
EXPERIMENT = {
    # <dataset_root>/<identity_id>/<image files> plus a dataset_card.json (source, licence, consent)
    "dataset_root": DATA_DIR / "experiment_dataset",
    "seed": 42,                              # identity split, image order, noise, bootstrap
    "gallery_identity_fraction": 0.4,        # of eligible identities -> enrolled
    "calibration_identity_fraction": 0.3,    # -> calibration (never enrolled, never tested)
    # the remaining identities -> final unknown test identities (never enrolled, never calibrated)
    "enroll_images_per_identity": 1,         # gallery images used for enrollment; the rest are genuine probes
    "max_probe_images_per_identity": None,   # cap genuine/unknown probes per identity (None = all)
    "calibration_images_per_identity": 1,    # 1 keeps calibration samples closer to exchangeable across identities
    "conditions": None,                      # None = all modules.degradations.DEFAULT_CONDITIONS
    "fixed_threshold": RECOGNITION["provisional_threshold"],  # Baseline 1 (configured, not tuned)
    "conformal_mode": "pooled",
    "bootstrap_samples": 1000,               # identity-level (cluster) bootstrap replicates
    "max_identities": None,                  # optional cap for quick trial runs
}

# --------------------------------------------------------------------------
# AI face restoration (modules/face_restoration.py)
# --------------------------------------------------------------------------
# GFPGAN v1.4 (ONNX export) run with onnxruntime. Pretrained, NOT trained here.
# Restored detail is GENERATED by the model and can differ from the real face, so it is
# never used as proof of identity (see ui/services.restoration_comparison).
RESTORATION = {
    "model_path": MODELS_DIR / "restoration" / "gfpgan_1.4.onnx",
    "model_url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
    "model_size_bytes": 340299087,       # download size check
    "model_sha256": "ACCC4757B26BDB89B32B4D3500D4F79C9DFF97C1DD7C7104BF9DCB95E3311385",
    "model_input_size": 512,             # GFPGAN works on a 512 x 512 aligned face
    "providers": ("CUDAExecutionProvider", "CPUExecutionProvider"),  # first available is used
    "min_face_px_for_upscale": 128,      # faces narrower than this get the image upscaled first
    "max_upscale": 4,
    "max_output_pixels": 16_000_000,     # refuse to build restored images larger than this
    "min_free_memory_mb": 1500.0,        # refuse to load the model with less free RAM
    "blend": 1.0,                        # 1 = fully restored face, <1 mixes in the original face
}
