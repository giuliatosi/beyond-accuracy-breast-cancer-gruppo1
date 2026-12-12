# FUTURE-AI: Traceability

*14 Dec 2026.*

## 0. Official recommendations

**Traceability** is the ability to reconstruct the history of an AI tool: who built it, when, with which data, with which choices, and how it is checked to make sure it keeps working. It is not a metric and does not require a different model. It is **documentation + control processes**. It supports transparency, accountability and audit.

> Sources: Lekadir et al., *FUTURE-AI: international consensus guideline for trustworthy and deployable artificial intelligence in healthcare*, BMJ 2025; official site `future-ai.eu/principle/traceability`.

|  | Official recommendation | Meaning |
|---|---|---|
| **T1** | Risk management across the whole life cycle | Keep a register of known risks (small samples, censoring, single cohort, unvalidated threshold…) | 
| **T2** | Documentation for stakeholders (leaflet, technical documentation, publications) | Model sheet, choices, numbers, limits |
| **T3** | Continuous control of inputs and outputs after use | Check that incoming data are plausible and that probabilities stay within the expected ranges |
| **T4** | Periodic auditing and updating | Plan a periodic performance check |
| **T5** | AI logging (uses, datasets, versions, problems) | Git records author, date and content of every change; versions and provenance |
| **T6** | AI governance (roles for risk management, auditing, maintenance and supervision) | Decide who can report an error, ignore the model, take responsibility |

---
## 1. Purpose and out-of-scope uses

**Intended use:** Estimate the risk of death within 60 months in patients with breast cancer, using the clinical variables in the SEER dataset (T stage, N stage, A stage, grade, age, tumor size, lymph nodes, hormone receptors, race, marital status). The output is a calibrated probability plus a "high risk" flag if the probability exceeds the chosen threshold.

**Out-of-scope uses:**
- it is not a diagnostic tool or a treatment recommendation;
- it is not validated for clinical practice: the threshold is a statistical operating point, not a rule agreed with clinicians;
- it is not validated outside the SEER cohort used (patients aged 30–69, stages II–III, node-positive, a single registry);
- it is not meant to replace clinical judgment.

---
## 2. Overview and ML pipeline 

The pipeline is implemented in `breast_cancer_last.ipynb`. The final classifier is a **calibrated logistic regression** for binary 5-year mortality risk.

The record covers all the development pipeline, from the raw CSV to the evaluation on the held-out test set. The post-hoc analyses for the other FUTURE-AI principles are outside its scope.

| Stage | What happens | Notebook section |
|---|---|---|
| Data and label | CSV import, 5-year overall-survival label, 753 censored patients excluded | 0.1-0.2 |
| Split and cross-validation | Stratified 75/25 split, 5-fold CV on the training set only | 0.3 |
| Preprocessing | Cumulative encoding for ordinals, one-hot and scaling, `6th Stage` excluded | 0.4, 3.2, 4.3-4.5 |
| Model selection | Grid search (40 combinations) and nested CV against Random Forest and gradient boosting | 6, 6.1 |
| Calibration | Sigmoid calibration fitted inside each fold; OOF probabilities reassembled | 6.2 |
| Threshold | Youden's J on calibrated OOF; one single threshold | 8 |
| Final evaluation | Test set used for the final evaluation; no choice is made on it; AUROC, AUPRC, Brier and decision curve | 9 |
| FUTURE-AI assessment | Post-hoc assessment, not used for model development: explainability (coefficients, SHAP); fairness by Race, age and marital status (group performance, calibration, permutation tests); robustness to random splits, perturbed inputs and regularization; usability (intended users, risk communication, user requirements) | 10-13 |

The decisions taken at each stage are recorded in §4, the procedure in §5 and the resulting evidence in §6. Notebook §§10–13 contain the analyses for the other FUTURE-AI principles and are outside the scope of this document. No modelling choice is made on the test set; the test set is reused only for descriptive post-hoc analyses.

---


## 3. Data and provenance

| Characteristic | Value |
|---|---|
| File | `SEER Breast Cancer Dataset .csv` |
| Size | 520,033 bytes |
| SHA-256 | `1D64363E87B306BDB241CB7E105271514F74564842C02E01DBCE2F4884266D09` |
| Source | SEER (Surveillance, Epidemiology, and End Results) program, National Cancer Institute; `SEER Breast Cancer Dataset` CSV |
| Missing values | none after cleaning (asserted in notebook §3.1) |
| Raw rows | 4,024 |
| Minimal cleaning | 1 duplicate row removed, empty column `Unnamed: 3` dropped → **4,023 patients** |
| Label | `1` = death within 60 months; `0` = alive at 60 months or later |
| Excluded patients | 753 (18.7%): alive with follow-up shorter than 60 months, 5-year outcome unknown |
| Analyzed cohort | **3,270 patients**, event rate **13.7%** |
| Split | train **2,452** / test **818**, stratified with seed **42** |
| Variables used in the final model | **12** (`6th Stage` is excluded, redundant with T and N) → **23** columns after encoding |

Excluding censored patients can introduce selection bias if those patients differ from the others (T1).
The dataset does not include sex, HER2, treatment or comorbidity variables, and every patient has at least one positive node. The model is therefore not applicable to node-negative patients.

---

## 4. Decision register

Every row is a modelling choice made on the **training set only**, with cross-validation, and not changed after looking at the test set. Section numbers in the last column refer to the notebook.

| Decision | Discarded alternative | Why | Notebook section |
|---|---|---|---|
| Cumulative encoding for T, N, Grade | integer, one-hot | Respects the clinical order without imposing equal steps; cost ~0.002 AUROC, within the noise | 4.3 |
| `6th Stage` excluded | keeping it | It is derived from T and N; without it AUROC improves in 5 folds out of 5 | 4.4 |
| No log transformation of numeric variables | log1p, Yeo-Johnson, robust | They do not improve CV; standard scaling gives readable coefficients | 4.5 |
| `class_weight` inside the grid | manual choice, oversampling, SMOTE | Weights do not improve AUROC and raise Brier from 0.103 to about 0.193; the grid decides by itself | 4.6, 6 |
| Race and Marital Status kept | removing them | Without Race the model underestimates risk in Black patients | 4.7 |
| Feature set: 12 variables (without `6th Stage`) | all 13, or 11 without T and N | The three sets are equivalent in CV (LR AUROC 0.757–0.760, RF 0.744–0.748); the 12-variable set is the simplest and keeps T and N readable | 4.8 |
| Tumor Size and positive nodes kept despite partial redundancy | dropping them | Dropping any of them changes AUROC by at most 0.003; they are clinically meaningful and the regularized model handles the correlation | 4.9 |
| Linear age | `Age²`, spline | Small gain, not consistent across folds | 4.10 |
| No ratio of positive/examined nodes | adding it | Differences < 0.001 with unstable sign across folds | 4.11 |
| Grade IV not merged | merging it with Grade III | Worsens AUPRC and Brier | 4.12 |
| AUROC as selection metric | AUPRC, Brier, balanced accuracy | Threshold-independent and comparable across the three candidate models; it does not reward probability quality or class weights, which are handled separately | 6 |
| Logistic regression as final model | Random Forest, Gradient boosting | Highest AUROC in nested CV and interpretable coefficients | 6.1 |

---

## 5. Reproducible procedure

The settings below are sufficient to rebuild the pipeline and reproduce the reported numbers from a fresh run; the section numbers point to the notebook sections that implement each step.

| Element | Value / rule | Notebook section |
|---|---|---|
| Seed | `SEED = 42`; `np.random.seed(SEED)` | 0.1 |
| Train/test split | Stratified 75/25, seed 42 (2,452 train / 818 test) | 0.3 |
| Outer CV | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | 0.3 |
| Inner CV | 5 folds, `random_state = SEED + 1 = 43` | 6.1 |
| Grid | `C` in {0.01, 0.1, 1, 10} × `l1_ratio` in {0, 0.2, 0.5, 0.8, 1} × `class_weight` in {`None`, `"balanced"`} = 40 combinations | 6 |
| Selection metric | `scoring="roc_auc"` | 6 |
| Fixed solver | `solver="saga"`, `max_iter=5000` (not searched) | 6 |
| Selected hyperparameters | `C = 0.1`, `l1_ratio = 0.2` (elastic net), `class_weight = None` | 6 (output) |
| Calibration | `CalibratedClassifierCV(method="sigmoid", cv=5)` inside each OOF fold; the five calibrated predictions are averaged and reassembled into `p_oof_cal` | 6.2 |
| Decision threshold | Youden's J on `p_oof_cal`; value `0.1278`, applied to the test set without adjustment | 8 |
| Clinical sign check | Signs of the preliminary L2 coefficients compared with the clinical literature (descriptive check, not the FUTURE-AI explainability analysis) | 5 |
| Test set | Test set used for the final evaluation; no choice is made on it | 9 |

**Provenance.** The values in the table are reproduced in the saved notebook outputs: the grid in notebook §6, the nested CV in notebook §6.1 (AUROC 0.761 ± 0.026) and the threshold in notebook §8 (0.1278).

The OOF estimate is slightly optimistic because the hyperparameters were selected on the full training set before the calibration folds; this limitation is recorded in §7.

---

## 6. Documented performance

The results below refer to the calibrated logistic regression evaluated on the 818 patients of the test set, using the threshold of 0.1278 chosen on the training out-of-fold predictions.

### 6.1 Discrimination and calibration
All values are on the test set except the two rows marked training OOF, which are computed on the out-of-fold predictions of the training set.

| Metric | Value |
|---|---|
| AUROC | 0.711 |
| AUPRC | 0.334 |
| Brier | 0.107 |
| Mean predicted / observed risk (test) | 0.141 / 0.137 |
| Mean predicted / observed risk (training OOF) | 0.138 / 0.137 |
| Calibration slope (training OOF) | 1.024 |

For context, the prevalence baseline has AUROC 0.500 and Brier 0.119, and the T+N stage-only model reaches AUROC 0.695 in cross-validation.

### 6.2 At the operating threshold (0.1278)
| Metric | Train OOF | Test |
|---|---|---|
| Sensitivity | 0.688 | 0.643 |
| Specificity | 0.704 | 0.691 |
| Precision | 0.270 | 0.248 |
| False negatives | 105 | 40 |
| False positives | 627 | 218 |

### 6.3 Comparison with cross-validation
| Procedure | AUROC | AUPRC | Brier | Source |
|---|---|---|---|---|
| Nested CV, LR tuned | 0.761 ± 0.026 | 0.395 ± 0.052 | 0.121 ± 0.039 | notebook §6.1 output |
| Preliminary L2 CV, C=1 | 0.760 ± 0.027 | 0.392 ± 0.050 | 0.103 ± 0.005 | notebook §4.2/4.6 output |
| Test, calibrated | 0.711 | 0.334 | 0.107 | notebook §9 output |

**AUROC drops from 0.761 (CV) to 0.711 (test):** part of the difference may be noise because the test set has 112 deaths, but it must be declared.

### 6.4 Decision curve analysis
At the thresholds reported in the notebook (0.10, 0.15, 0.20, 0.25 and 0.30), the calibrated model has a higher net benefit than both "treat all" and "treat none"; "treat all" becomes negative above the observed prevalence (0.137). The analysis is exploratory: no clinical intervention or validated trade-off between false positives and false negatives has been defined.

---

## 7. Risk register (T1)

| Risk | Why it is a risk | What was done |
|---|---|---|
| Selection bias | 753 censored patients excluded (18.7%) | Declared in §3 of this document and in notebook §§0.2, 1.6 and 7 |
| Small subgroups | T4 73 patients, A Stage Distant 55, Grade IV 12, Marital Separated 30 | Flagged in notebook §7; grade not merged because it worsens the metrics |
| Single cohort | No external data | Not tested: no external validation cohort |
| Threshold not clinically validated | Youden gives equal weight to the false negative and false positive rates | DCA as a supplement; no clinical trade-off defined | 
| Dependence of the OOF evaluation on selection | Over-selection on the seed-42 folds | Declared in §5 of this document |
| Outliers not clipped | No winsorization or clipping was applied, so extreme values can influence the linear model | Declared as a limitation; only standard scaling was used |
| Monotonic constraints not tested | Monotonic constraints in the tree models were not tried, so a clinically plausible constraint was not evaluated | Declared as a limitation; the final model is a logistic regression with signed coefficients |

---

## 8. Monitoring, audit and logging (T3, T4, T5)

**Proposed plan:** 

| Action | How | Frequency | Who |
|---|---|---|---|
| Input check | Verify that categories are allowed, that positive nodes do not exceed examined nodes, and that no unexpected missing values arrive | At every run | Developer / maintainer |
| Output check | Expected mean risk close to 13.7%; distribution by risk band comparable to the calibration checks reported in the notebook; alarm if the mean risk leaves an agreed interval | At every run | Developer / maintainer |
| Performance audit | Recompute AUROC, Brier and calibration on new labeled data; compare with §6 | Annually | Developer / maintainer with the clinical reviewer |
| Model update | Only if the audit shows a deterioration; new grid, new calibration, new threshold, new commit | As needed, with a new version number | Developer / maintainer, after approval by the clinical reviewer |
| Log | Record date/time, user, code version (commit), CSV version/fingerprint, number of patients, distribution of probabilities, any anomalies and human interventions | Every use | Developer / maintainer; the data owner records the CSV version |

---

## 9. Governance and human oversight (T6)

| Role | Responsibility | Possible actions |
|---|---|---|
| Developer / maintainer | Maintains code, versions and documentation | Fixes bugs, updates the model, keeps the logs |
| Clinical reviewer | Judges whether the output is clinically plausible | Reports errors, requests audits, **overrides the automatic flag** |
| Data owner | Checks provenance and quality of the CSV | Approves new data versions, documents changes |

---

## 10. Results and limitations

**Results:**
- the pipeline is reconstructible: seed, folds, grid, hyperparameters and threshold are in the notebook;
- every choice is documented with the reason and the section where it was made;
- limits and risks are listed.

**Limitations:**
- Active monitoring (T3) and periodic audit (T4) are not in place.
- A structured log of uses (T5) is not available.
- Governance roles (T6) have not been assigned.
- The threshold has not been validated clinically, and performance on a cohort other than SEER has not been assessed.
- The cross-validation values come from separate procedures and do not constitute a single evaluation of the calibrated model.

---

## 11. How to reproduce

1. Use **Python 3.14.3** with the pinned dependencies listed in `requirements.txt`: `numpy==2.5.4`, `pandas==3.1.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `shap==0.54.1`, `imbalanced-learn==0.14.2`, `packaging==26.3`.
2. Open `breast_cancer_last.ipynb` in this environment. The grid passes `l1_ratio` directly (scikit-learn ≥ 1.8); on older versions the notebook falls back to `penalty`.
3. Keep `SEER Breast Cancer Dataset .csv` in the same folder as the notebook. On Colab, mount Drive; the fallback path is `/content/drive/MyDrive/Neuroengineering/SEER Breast Cancer Dataset .csv`. The `google.colab` import is optional and used only on Colab.
4. Run all cells from the top. The grid and the nested cross-validation take a few minutes.
5. Check the run against the saved reference values: test AUROC `0.711`, AUPRC `0.334`, Brier `0.107`; test mean predicted / observed risk `0.141 / 0.137`; training OOF mean predicted / observed risk `0.138 / 0.137`; threshold `0.1278`.
6. If the code, data or environment changes, update the revision history in this document.

---
## Notebook Revision history

| Date | Who | What changed |
|---|---|---|
| 14 Dec 2026 | Project team | Robustness extended with the distance from the decision threshold for the patients who change risk class; fairness extended with the exact pairwise tests for Race and Age |
| 3 Dec 2026 | Project team | Final revision: notebooks merged with unified section numbering, all outputs saved and checked, provenance notes and text aligned, library versions pinned |
| 27 Nov 2026 | Project team | FUTURE-AI assessment section added: explainability (coefficients, SHAP), fairness by race, age and marital status, robustness to splits and perturbed inputs, usability |
| 20 Nov 2026 | Project team | Final pipeline restructured: hyperparameter grid (`C`, `l1_ratio`, `class_weight`), nested cross-validation, sigmoid calibration inside each fold, Youden threshold on calibrated OOF, final test evaluation and DCA |
| 12 Nov 2026 | Project team | First draft of the pipeline: data import, 5-year survival label, exclusion of censored patients, train/test split, preprocessing (cumulative encoding, one-hot, scaling) and preliminary model comparison |
