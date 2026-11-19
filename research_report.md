# Conformal Risk-Calibrated Uncertainty-Gated Decision Making for Resource-Aware Edge-Based Face Recognition Under Poor Image Quality

**Status of this report (16 November 2026).** The system and its evaluation framework are implemented and tested. **No real-data experiment has been run**, because no documented, consented face dataset was available in the project. Sections 10 and 11 therefore contain no recognition results. All numbers in this report are either implementation checks on synthetic inputs or compute-cost measurements on this laptop, and each is labelled as such.

---

## 1. Abstract

Face recognition on edge devices often has to cope with blurred, dark, over-exposed, low-contrast, low-resolution or noisy captures. It also has to decide whether a face belongs to anyone enrolled at all. A common design returns the nearest enrolled identity when its similarity exceeds a fixed threshold. That design gives no calibrated notion of how unusual a match is for an unknown person, and it cannot defer when the evidence is weak.

This project implements a local, CPU-only pipeline:
- MTCNN face detection;
- FaceNet (InceptionResnetV1, VGGFace2 weights) embeddings;
- image-quality measurement and adaptive classical enhancement;
- open-set recognition;
- conformal p-values calibrated on identities that are not enrolled;
- an uncertainty-gated decision engine with four actions (ACCEPT, REJECT, ENHANCE_AND_RETRY, CAPTURE_ANOTHER_FRAME);
- conservative multi-frame evidence handling;
- resource monitoring.

An experimental framework with three disjoint identity groups is in place. It covers controlled degradations, three baselines, the proposed system, four ablations, and identity-level statistics. The evaluation on real data is **pending**. This report states no improvement over the baselines, because none has been measured.

## 2. Introduction

Face recognition is increasingly deployed on laptops and embedded devices, where images are captured under uncontrolled conditions and processing must stay local. Two problems arise together:

1. **Open-set operation.** The person in front of the camera may not be enrolled. A recogniser that always names the closest gallery identity will misidentify every stranger [Scheirer et al., 2013].
2. **Poor image quality.** Degradations reduce the similarity of genuine matches, and they can also change impostor scores. A fixed threshold then has an unknown, condition-dependent error behaviour.

Conformal inference provides p-values with finite-sample validity under exchangeability [Angelopoulos & Bates, 2023]. It can be used to test whether a new sample looks like a reference set of outliers, or in our case of unknown people [Bates et al., 2023]. This project combines that idea with quality measurement and a decision policy that can defer instead of guessing.

## 3. Problem statement

Given a query face captured under possibly poor conditions, a local gallery of enrolled identities, and a separate set of faces of people who are *not* enrolled, the system must choose one of four actions:
- accept a gallery identity;
- reject the query;
- request enhancement of the same capture;
- request another capture.

It should do so in a way whose error behaviour on unknown people can be checked empirically, that does not treat poor quality as evidence of an unknown identity, and that runs within a laptop's resources.

## 4. Research objectives

| ID | Objective |
|---|---|
| O1 | Implement a modular, local face-recognition pipeline with an explicit unknown-person outcome. |
| O2 | Calibrate open-set decisions with conformal p-values computed from non-enrolled identities. |
| O3 | Measure image quality and apply enhancement only when a measured problem may be addressable. |
| O4 | Make decisions through an uncertainty-gated policy that can defer, with documented rules. |
| O5 | Handle multi-frame evidence without treating correlated frames as independent. |
| O6 | Measure latency, CPU and memory honestly, and report energy as unavailable unless measured. |
| O7 | Provide a leakage-safe, reproducible evaluation framework and evaluate against baselines on real, consented data. |

Status:
- **O1–O6:** implemented and unit-tested.
- **O7:** the framework is implemented and tested on synthetic data. The real-data evaluation is **pending**.

## 5. Existing approach and limitations

The common baseline thresholds the cosine similarity between a FaceNet-style embedding [Schroff et al., 2015] and the nearest gallery template. Its limitations, which this project addresses in design (not yet experimentally), are:

- **Uncalibrated threshold.** A fixed threshold has no stated relationship to the rate at which unknown people are accepted, and that rate can change with capture conditions.
- **Forced decisions.** It always outputs accept or reject, even when the evidence is weak or contradictory.
- **Quality ignored, or used crudely.** Quality is either ignored or used as a hard filter, which turns poor quality into rejection.
- **Naïve frame fusion.** Multi-frame fusion often multiplies or averages scores as if frames were independent.

## 6. Proposed architecture

| Stage | Module | Method |
|---|---|---|
| Detection | `modules/face_detection.py` | MTCNN [Zhang et al., 2016] (facenet-pytorch) |
| Embedding | `modules/face_recognition.py` | InceptionResnetV1, VGGFace2 weights [Cao et al., 2018], 512-d, L2-normalised |
| Quality | `modules/image_quality.py` | Variance of Laplacian (blur) [Pech-Pacheco et al., 2000], mean grey level, grey-level standard deviation, crop size. Heuristic categories GOOD/MODERATE/POOR |
| Enhancement | `modules/image_enhancement.py` | Non-local means denoising [Buades et al., 2005], gamma correction, CLAHE on luminance [Zuiderveld, 1994], mild unsharp masking, chosen from measurements |
| Open set | `modules/open_set_recognition.py` | Best-sample cosine per identity; provisional threshold |
| Conformal | `modules/conformal_calibration.py` | Nonconformity score s = max cosine similarity to the gallery; p = (1 + #{s_i ≥ s}) / (n + 1) over non-enrolled calibration identities |
| Decision | `modules/decision_engine.py` | Four actions, explicit policy, fail-closed retry limits |
| Sequence | `modules/sequential_evidence.py` | Weakest-link aggregation over a window; no p-value combination |
| Resources | `modules/resource_monitor.py` | perf_counter latency, process_time CPU, psutil memory; energy UNAVAILABLE |
| Evaluation | `modules/experiment_runner.py`, `evaluation_metrics.py`, `degradations.py` | This report's methodology |
| Interface | `app.py`, `ui/` | Local Streamlit dashboard |

**Decision policy (provisional values, `config.DECISION_POLICY`).**
- **ACCEPT** requires all of: an open-set known candidate; similarity ≥ 0.5; a runner-up margin ≥ 0.05; conformal p ≤ α = 0.05; image quality GOOD or MODERATE; and enough frames.
- **REJECT** as unknown-person evidence requires all of: an unknown outcome, p ≥ 0.5, and GOOD quality.
- **Poor quality** never causes REJECT while retries remain.
- **When retries are exhausted**, the policy fails closed. Such a REJECT is labelled insufficient evidence, not an unknown-person finding.

## 7. Methodology

### 7.1 Identity groups and split
Identities are assigned with a seeded shuffle (seed 42) into three disjoint groups. The defaults are 40 % gallery, 30 % calibration and 30 % unknown test, configurable in `config.EXPERIMENT`. A `split.json` file can fix the assignment.

- **Gallery.** One image per identity is enrolled. The remaining images of these identities are *genuine probes*. Measuring true accepts requires probes of enrolled people, so genuine probes are different *images* of enrolled *identities*. They are never enrolled.
- **Calibration.** These identities are never enrolled and never tested. By default one image per identity is used, so that calibration samples are drawn one per person, like the per-identity unknown-test subset (§7.5).
- **Unknown test.** These identities are never enrolled, never calibrated and never used for tuning.

**No threshold is tuned.** Every threshold comes from `config.py` and is fixed before a run. The decision-relevant configuration is hashed before and after each run, and the run is voided if the hash changes.

### 7.2 Exclusions
Exclusions are applied label-free and identically to every image before the split. A file is excluded if it is:
- unreadable;
- of an unsupported type;
- a duplicate (same SHA-256);
- an original image with no face or with more than one face.

Identity folders without a valid pseudonymous name are excluded, and so are identities left with no usable image. Every exclusion is recorded with its reason in `dataset_manifest.json`. Detection failures on *degraded* images are not exclusions. They are counted as failures to acquire.

### 7.3 Controlled degradations
Degradations are applied to the whole captured image, before detection, and never modify the original. They are:
- Gaussian blur with σ 2 and 4;
- darkening by ×0.4 and ×0.2;
- over-exposure gain of ×1.8 and ×2.5 with clipping;
- contrast reduced to 0.4 and 0.2 of the deviation around the image mean;
- downscaling by 0.5 and 0.25;
- additive Gaussian noise with σ 15 and 30, seeded from (seed, image hash, condition).

Every parameter and its measured effect (mean before and after, clipped share) is logged with the Step 4 quality measurements of the resulting face crop.

### 7.4 Methods compared
All methods see the same probes under the same conditions. The test suite checks this.

| Method | Description |
|---|---|
| B1_fixed_threshold | Nearest identity; ACCEPT if cosine ≥ 0.5 (configured, not tuned) |
| B2_open_set | Step 6 known/unknown outcome plus the policy's runner-up margin; no conformal p-value |
| B3_quality_aware | B2, and ACCEPT only at GOOD/MODERATE quality; binary decision |
| A_quality_conformal | B3, and ACCEPT only if p ≤ α; binary (ablation) |
| P_single | Gated decision engine, conformal, single frame |
| P_single_enh | P_single plus enhancement retry, judged against a separate calibration set built from enhanced calibration crops |
| P_multi | P_single over sequences of up to 6 probe images of one identity under one condition |
| PROPOSED | P_multi plus enhancement retry (all components) |

With the default configuration, B1 and B2 use the same 0.5 threshold. They differ only by B2's runner-up margin rule, which should be kept in mind when reading their difference.

**Computational budget.** Multi-frame methods use more images per decision, and enhancement adds compute. `computational_budget.csv` reports frames per decision, enhancement calls per decision and measured compute time per decision. Single-frame and multi-frame methods have different units (image vs sequence), and the reports keep them separate.

**Ablations** compare matched pairs on the same units:
- enhancement: P_single vs P_single_enh;
- conformal calibration: B3 vs A_quality_conformal;
- gating: A_quality_conformal vs P_single;
- multi-frame evidence: P_single on the first frame of each sequence vs P_multi;
- all components: B1 vs P_single_enh.

The verdict is "improves" or "worsens" only when the 95 % paired identity-level bootstrap interval of the difference excludes 0. Otherwise the verdict is "no meaningful change detected".

### 7.5 Statistical treatment
- **Rates** are reported with numerator, denominator and a Wilson 95 % interval [Wilson, 1927]. The Wilson interval assumes independent trials. Images of one person are not independent, so headline TAR and FAR also get an identity-level cluster bootstrap interval, which resamples identities, not images.
- **Exchangeability.** The conformal guarantee for an unknown query, P(p ≤ α) ≤ α, holds only if the query's score and the calibration scores are exchangeable [Angelopoulos & Bates, 2023; Bates et al., 2023]. The runner checks this empirically on held-out unknown identities. It does so for all their images and for the first image per identity; the latter matches the one-image-per-identity calibration design.
- **Distribution shift.** Calibration uses original images. Unknown probes under a degradation are therefore a different distribution, so no validity is expected there. The per-condition empirical checks show the shift instead of hiding it.
- **Quality-specific calibration** is computed only when that category holds at least ⌈1/α⌉ − 1 = 19 calibration samples. Otherwise it is reported as "not computed", with no fallback to another category.
- **Correlated frames.** Sequences are built from separate still images, not video. The aggregation never multiplies p-values, never applies Fisher's or Stouffer's methods, and never adds frames to calibration. No sequential error guarantee is claimed, and no SPRT is used.
- **Meaning of p.** A conformal p-value is not the probability that a person is genuine. A marginal conformal guarantee is not a biometric false-acceptance-rate guarantee for a specific person, gallery size or capture condition.

### 7.6 Reproducibility
Each run records the following in `experiment_config.json`:
- seed 42 (split, image order, noise and bootstrap);
- package versions;
- a device description;
- a full snapshot of the decision-relevant configuration and its hash;
- the degradation parameters;
- model load times.

The test suite checks that two runs on the same data give identical per-decision records and metrics, apart from timing fields.

## 8. Experimental setup

**Hardware and software, actually used for the implementation checks.**
- **Hardware:** Windows 11 laptop with an Intel CPU (12 logical / 8 physical cores) and 16 GB RAM. No CUDA device; CPU only.
- **Software:** Python 3.12.6, PyTorch 2.2.2+cpu (8 threads), facenet-pytorch 2.6.0 [timesler/facenet-pytorch], NumPy 1.26.4, OpenCV 4.10, matplotlib 3.9.4.

**Dataset.** Required but not available. The runner expects `data/experiment_dataset/<identity_id>/<images>` plus a `dataset_card.json` that states the name, source, licence, `consent_confirmed: true` and a consent statement. It refuses to run without the card. No dataset was downloaded or generated as a stand-in for real faces.

## 9. Evaluation metrics

The metrics are defined in `modules/evaluation_metrics.py`. Each one is reported with its numerator and denominator, and as "not computable" when the denominator is zero.

- **Recognition (one decision per probe):**
  - TAR = correct accepts / genuine probes;
  - FRR = explicit rejects / genuine probes;
  - misidentification rate = wrong-identity accepts / genuine probes;
  - FAR = accepted unknown probes / unknown probes;
  - unknown-rejection rate;
  - false-identification rate = (unknown accepts + misidentifications) / all probes;
  - precision, recall (= TAR) and F1.
- **Unresolved outcomes.** CAPTURE_ANOTHER_FRAME or ENHANCE_AND_RETRY left open, and failure to acquire a face, are counted separately and not folded into FRR.
- **ROC.** Open-set DIR versus FAR for the nearest-identity score, with AUC (trapezoidal) and EER (linear interpolation at FAR = FRR, where FRR = 1 − DIR). The pooled conformal p-value is a monotone transform of the same score, so its ROC is the same ranking.
- **Decision engine:** the rate of each action, the unresolved rate, the fail-closed reject rate and the no-face rate. Per-frame decision consistency within sequences is the mean share of frames that agree with the sequence's most common per-frame decision.
- **Quality robustness:** all of the above per degradation condition and per quality category. For enhancement, the paired change in cosine similarity of genuine probes to their *true* identity before and after enhancement, with an identity-bootstrap interval.
- **Conformal:** the calibration count; the p-value histograms for unknown and genuine probes; the empirical share with p ≤ α on held-out unknown identities, with a Wilson interval; per-category results where n ≥ 19.
- **Resources:** for each stage, the latency mean, median and 95th percentile; process CPU, using only stages long enough to measure reliably; resident memory; model load time; and compute per decision.

## 10. Results

### 10.1 Experimental results: PENDING
No experiment on real faces has been run. Running `python -m modules.experiment_runner run` produced:

```
No experiment was run: Dataset folder not found: C:\Users\Sandhya\biometric_project\data\experiment_dataset
Wrote C:\Users\Sandhya\biometric_project\results\PENDING.md
```

`results/` contains only `PENDING.md` and `PENDING_experiment_plan.json`. **There are no TAR, FAR, ROC, ablation or robustness numbers, and no result charts.**

### 10.2 Implementation verification (not experimental results)
- **Test suite:** see the final verification output in the project summary. All tests are synthetic or mocked except the tests marked real-model, which run the pretrained models on non-face images.
- **Metric formulas checked against hand-worked examples** (`tests/test_evaluation_metrics.py`):
  - Wilson(5, 10) = [0.2366, 0.7634].
  - On a 10-genuine / 8-unknown example: TAR 0.6, FRR 0.2, FAR 0.125, precision 0.75, F1 0.667.
  - An ROC example with AUC 5/6 and EER 1/3.
  - On 200 vs 150 continuous scores, the AUC equals the Mann–Whitney statistic.
- **Conformal p-value formula:** in a simulation with exchangeable draws, the share with p ≤ 0.05 stayed within 0.05 + 0.015. This checks the formula only.
- **Framework mechanics:** on a generated colour-pattern dataset with a fake detector and fake embedding model (not faces; results meaningless), the runner exercised every final action and enhancement path. It recorded exclusions and kept the identity groups separate. Two runs gave identical records.

### 10.3 Compute cost on this laptop (real measurement, synthetic input)
This uses `python -m modules.resource_monitor demo --repeats 10`. The input is generated noise images and random vectors, so these are the costs of each stage, not of recognising faces.

| Stage | Median (ms) | Range (ms) |
|---|---|---|
| MTCNN load (once) | 1268 | n/a |
| FaceNet load (once, weights cached) | 197 | n/a |
| Detection (640×480) | 57.1 | 48.0–83.9 |
| Embedding (1 crop) | 53.5 | 48.6–77.8 |
| Quality | 0.4 | 0.3–0.7 |
| Enhancement (mostly denoising of a noisy crop) | 151.0 | 149.0–300.3 |
| Open set / conformal / decision | 0.3 / 0.4 / 0.1 | n/a |
| Total per pass | 262.9 | 257.7–456.9 |

In the last repeat the process used 135 % of one core (11 % of the machine) and 490 MB of resident memory. Energy was **not measured**: no power meter or supported OS interface was used, and no wattage is estimated.

## 11. Discussion

The core research question has not been answered: does conformal calibration combined with uncertainty gating improve open-set face recognition under poor image quality? It requires the pending experiment.

Design analysis does allow some expectations to be stated as hypotheses:
- **H1.** Gating (P_single vs A_quality_conformal) should lower FAR at poor quality by deferring rather than deciding. It should also raise the unresolved rate. Whether that trade-off is worthwhile depends on the application.
- **H2.** Conformal calibration (A vs B3) may change FAR by a condition-dependent amount, because the p-value threshold adapts to the calibration distribution. Under degradation the calibration is mismatched, and the effect could go either way.
- **H3.** Classical enhancement may raise or lower genuine similarity. The paired similarity analysis in §9 is designed to show which.
- **H4.** Multi-frame evidence with the weakest-link rule is conservative. It may lower FAR and raise unresolved decisions compared with a single frame.

None of these is claimed as a finding.

**A design interaction found during the audit.** When the proposed system enhances one frame of a sequence, the window then holds a mix of enhanced and original evidence. Step 9 deliberately treats that as non-comparable and asks for another frame. On synthetic test patterns this made PROPOSED decide less often than P_multi. Real data may show the same, and it would be a cost of keeping enhanced and original p-values separate.

## 12. Limitations

- **No real-data evaluation.** Every performance-related objective (O7) remains open.
- **Provisional thresholds.** All thresholds and quality categories are hand-chosen engineering values. They are not validated or tuned.
- **Conformal assumptions.** Validity depends on exchangeability between calibration and query scores. That breaks under camera changes, quality shift, gallery changes (the calibration is fingerprinted to its gallery and refused if the gallery changes), dataset shift and identity overlap.
- **Label-only separation.** Identity separation is checked by labels and image hashes only. The same person under two IDs would not be detected.
- **Synthetic sequences.** Sequences are built from still images, so results may not transfer to video.
- **Synthetic degradations.** They are not calibrated to any real camera. Low resolution is simulated by downscaling.
- **Synthetic-only verification.** The UI and the pipeline have not run on a real face photo in this project.
- **No energy data.** Energy consumption was not measured.
- **Literature review.** No systematic review was carried out, so this report makes **no novelty claim**.

## 13. Future work

1. Obtain or collect a documented, consented dataset and run the pending evaluation. Report it exactly as produced.
2. Fix quality categories and thresholds on a separate development split before final testing, and report that split.
3. Calibrate per capture device, and study calibration under the same degradations as the queries.
4. Evaluate on real video, and study frame correlation explicitly. Consider methods designed for dependent evidence instead of independence-based fusion.
5. Add hardware energy measurement through the `CumulativeEnergyMeter` interface.
6. Carry out a systematic literature review before making any novelty claim.

## 14. Conclusion

The project delivers a complete, local, tested implementation, which is the *implementation contribution*:
- open-set face recognition with conformal calibration on non-enrolled identities;
- quality-aware, uncertainty-gated decisions with four actions;
- conservative multi-frame handling;
- honest resource reporting;
- a leakage-checked, reproducible evaluation framework.

No *experimentally demonstrated contribution* exists yet. Whether the approach improves on the baselines is unknown until the pending real-data evaluation is run.

## 15. References

Bibliographic details for each entry were checked online during this work.

1. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). FaceNet: A unified embedding for face recognition and clustering. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. https://openaccess.thecvf.com/content_cvpr_2015/html/Schroff_FaceNet_A_Unified_2015_CVPR_paper.html (arXiv:1503.03832)
2. Zhang, K., Zhang, Z., Li, Z., & Qiao, Y. (2016). Joint face detection and alignment using multitask cascaded convolutional networks. *IEEE Signal Processing Letters*, 23(10), 1499–1503. https://doi.org/10.1109/LSP.2016.2603342
3. Cao, Q., Shen, L., Xie, W., Parkhi, O. M., & Zisserman, A. (2018). VGGFace2: A dataset for recognising faces across pose and age. *13th IEEE International Conference on Automatic Face & Gesture Recognition (FG 2018)*. https://arxiv.org/abs/1710.08092
4. Esler, T. (timesler). *facenet-pytorch* (version 2.6.0). https://github.com/timesler/facenet-pytorch
5. Scheirer, W. J., de Rezende Rocha, A., Sapkota, A., & Boult, T. E. (2013). Toward open set recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(7), 1757–1772. https://doi.org/10.1109/TPAMI.2012.256
6. Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*. https://doi.org/10.1561/2200000101 (arXiv:2107.07511)
7. Bates, S., Candès, E., Lei, L., Romano, Y., & Sesia, M. (2023). Testing for outliers with conformal p-values. *The Annals of Statistics*, 51(1). https://doi.org/10.1214/22-AOS2244
8. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953
9. Pech-Pacheco, J. L., Cristóbal, G., Chamorro-Martínez, J., & Fernández-Valdivia, J. (2000). Diatom autofocusing in brightfield microscopy: A comparative study. *Proceedings of the 15th International Conference on Pattern Recognition (ICPR)*.
10. Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), *Graphics Gems IV* (pp. 474–485). Academic Press.
11. Buades, A., Coll, B., & Morel, J.-M. (2005). A non-local algorithm for image denoising. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
12. ISO/IEC 19795-1:2021. *Information technology — Biometric performance testing and reporting — Part 1: Principles and framework*. https://www.iso.org/standard/73515.html

The author list for reference 4 is given as the repository owner. Check it against the repository's own citation instructions before publication.
