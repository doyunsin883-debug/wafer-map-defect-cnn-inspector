# Wafer Review Decision Support: End-to-End Data Science Record

[한국어 전체 기록](FINAL_TECHNICAL_RECORD_KR.md) · [English poster](../output/pdf/wafer_final_project_poster_3pages_en.pdf) · [Measured experiment artifacts](../results/review_v1)

## 1. Context and individual contribution

This is a **four-member, semester-long project in InFact, a campus academic society at Gachon University**. **Shin Do-yun contributed topic selection, data analysis, CNN modeling, and industrial-engineering decision evaluation.** Other members' detailed assignments and contribution percentages are not reconstructed without shared records. This wafer project is separate from the author's five-member ASF competition project.

The midterm work covered wafer-map data preparation, nine-pattern CNN implementation, and a web inspection interface. The final extension reused that GitHub implementation and added a new frozen split, actual training and evaluation, probability calibration, review-policy comparisons, and a time-budget optimization experiment. The newly measured results should not be presented as if they had already been available throughout the semester.

## 2. Reasoning: from a pattern classifier to a decision system

Two wafers can have the same fail-die fraction but different spatial patterns. A central cluster, an edge ring, and a line pattern are not represented adequately by one scalar failure rate. A CNN provides a way to learn neighboring die relationships while a map viewer lets a person inspect the source data.

A second question follows: even if the model is accurate, which predictions should a reviewer inspect first? Model errors remain, while review capacity is limited. This connects classification with **quality engineering, decision analysis, and resource allocation**.

```mermaid
flowchart TD
    Q[Equal fail rates can hide different patterns] --> D[Validate public maps and labels]
    D --> M[Train nine-class CNN]
    M --> E[Measure errors and class weaknesses]
    E --> U[Human review capacity is limited]
    U --> C[Calibrate probability estimates]
    C --> P[Select cases within count or time budgets]
    P --> R[Compare residual errors, assumed loss, workload]
    R --> L[Record gains and unfavorable results]
```

## 3. Data-science use-case specification

**Objective:** support the selection of already-tested wafer maps for human review of their assigned pattern. **Unit of analysis:** one wafer map. This is not a physical electrical retest or an automatic shipment/disposal decision.

| ID | Actor and action | Inputs → outputs | Implemented acceptance condition |
|---|---|---|---|
| UC-01 | Analyst validates data | NPZ → eligible maps, labels, audit | Shape, label, die-code checks; file SHA-256 recorded |
| UC-02 | Developer trains model | Training/validation sets → weights, history | Validation-loss model selection, no test tuning |
| UC-03 | Analyst evaluates and calibrates | Calibration/test sets → metrics, matrix, probability CSV | Separate calibration set and class-wise reports |
| UC-04 | Reviewer chooses workload and policy | Fraction, assumed cost, policy → ranked list, evaluation | No truth used for selection; comparable budgets |
| UC-05 | Reviewer inspects map | Selected item → 52×52 map, prediction, confidence | Traceable source index |
| UC-06 | Evaluator reveals labels | Checkbox → true labels in table | Offline evaluation only; truth is unavailable in actual operation |
| UC-07 | Analyst regenerates report | Measured files → tables, PNGs, report | No invented values |
| UC-08 | Operator monitors production | Real arrivals and review logs → alerts/retraining | Future work: no production server, accounts, or monitoring implemented |

**UC-04 normal sequence:** a completed prediction CSV and held-out maps exist; the user selects a review fraction, policy, and cost assumption; the server reads saved probabilities; a policy ranks cases and chooses `floor(fraction × N)`; only after selection are labels used to evaluate residual errors; the UI shows up to 40 items, not the entire selected population; selecting an item renders its source map; the optional truth toggle exposes labels for evaluation.

If experiments are incomplete, the API returns HTTP 503 with a message. An out-of-range map position returns 400. Changing the policy does not retrain the CNN. The application does not collect actual human correction decisions.

```mermaid
flowchart LR
    A[Analyst / developer] --> U1([Validate data])
    A --> U2([Train, calibrate, evaluate])
    A --> U3([Generate report])
    B[Review user] --> U4([Choose policy and capacity])
    B --> U5([Inspect recommended maps])
    C[Offline evaluator] --> U6([Reveal truth])
    subgraph S[Implemented system boundary]
      U1 --> U2 --> U3
      U2 --> U4 --> U5 --> U6
    end
```

This Mermaid diagram expresses use-case relationships; it is not a claim of strict UML-tool compliance.

## 4. Requirements and acceptance evidence

| Requirement | Implementation | Verification |
|---|---|---|
| Do not silently reinterpret die code 3 | `wafer_data.py` | Whole affected maps quarantined; original unit tests |
| Prevent identical maps crossing splits | `prepare` in `run_review_experiment.py` | D4 canonical hashes; cross-split exact duplicates = 0 |
| Separate probability calibration | Same experiment script | Dedicated 789-map set in manifest |
| Compare models fairly | Same script | Identical train/test IDs for CNN and random forest |
| Select without ground truth | `review_policy.py` | Scores accept probabilities and costs, not labels |
| Satisfy simulated time budgets | `optimize_budget` | Solver and independent artifact checks; violations = 0 |
| State actual serving scope | `review_app.py` and UI | Saved test-prediction replay is disclosed |
| Preserve traceability | `results/review_v1` | Predictions, IDs, split hashes, metrics, solver status |

## 5. Data dictionary and preparation

Source: [MixedWM38 research repository](https://github.com/Junliangwangdhu/WaferMap). `arr_0` has shape `(38015,52,52)`: 0 is outside wafer, 1 is a passing die, and 2 is a failing die. `arr_1` has eight binary defect flags. An all-zero row maps to Normal; one active flag indicates a single pattern; multiple flags indicate mixed defects. This project models **Normal plus eight single-pattern classes**.

| Field | Meaning | Interpretation boundary |
|---|---|---|
| source_index | Original NPZ row | Not a generated internal sequence number |
| class_id | Normal=0, eight patterns=1–8 | Pattern label, not a process root cause |
| canonical_hash | Minimum SHA-256 over four rotations and their reflections | Detects exact D4 equivalence, not all near-duplicates |
| split | train / validation / calibration / test | Different, non-interchangeable purposes |
| p_0 … p_8 | Calibrated class probabilities | Evaluated under the public dataset distribution |
| simulated_review_units | Assumed 1/2/3-unit duration | Not measured minutes |

The selection is 38,015 raw maps → 8,015 normal/single candidates after excluding 30,000 mixed cases → 7,910 after excluding 105 maps with undocumented code 3 → **7,890 after removing 20 exact/D4 duplicates**. No conflicting-label duplicate groups were found.

The provider states that GAN-generated maps supplement classes. Row-level measured/generated provenance was not available. The dataset must not be described as entirely independent factory measurements. Exact duplicate screening does not identify every related generated sibling.

Inputs use the existing `0/1/2 ÷ 2` encoding and an added channel dimension. This is a numerical encoding, not proof that the physical meanings have equal distances. A future comparison could use one-hot die-state channels.

Stratified seed-42 splits contain 4,733 training, 1,184 validation, 789 calibration, and 1,184 test maps. Lot-, equipment-, and time-separated external validation was not possible because those metadata were unavailable.

## 6. CNN concept, architecture, and training algorithm

A convolutional neural network shares small filters over positions to learn local spatial relationships. Its input here is a die-state array, not a microscope photograph.

| Layer | Output | Purpose |
|---|---|---|
| Input | 52×52×1 | Preserve die geometry |
| Conv2D 32, 3×3, same, ReLU | 52×52×32 | Learn local features; ReLU introduces nonlinearity |
| MaxPool 2×2 | 26×26×32 | Reduce spatial size using local maxima |
| Conv2D 64 + pooling | 13×13×64 | Combine features over a wider neighborhood |
| Conv2D 128 + pooling | 6×6×128 | Extract higher-level features |
| Global average pooling | 128 | Average each feature map, reducing parameters |
| Dense128 + ReLU + Dropout0.3 | 128 | Combine features and regularize training |
| Dense9 + Softmax | 9 | Produce normalized nine-class scores |

```mermaid
flowchart LR
    I[52x52x1] --> C1[Conv32 + ReLU] --> P1[Pool 26x26]
    P1 --> C2[Conv64 + ReLU] --> P2[Pool 13x13]
    P2 --> C3[Conv128 + ReLU] --> P3[Pool 6x6]
    P3 --> G[Global average] --> D[Dense128 + Dropout] --> S[Softmax9]
```

Sparse categorical cross-entropy penalizes low assigned probability for the true class. Adam updates weights using gradients; its initial learning rate is 0.001. Balanced class weights are calculated only from training labels to increase rare-class loss contributions. Batch size is 64 and the limit is 30 epochs. EarlyStopping uses validation loss with patience 5 and restores the best weights; ReduceLROnPlateau uses patience 2 and factor 0.5. The test set does not select the weights.

The reference model is a 200-tree random forest with balanced class weights and seed 42, using flattened 2,704-die vectors. It combines randomized decision trees and provides a fixed baseline. Neither the forest nor the CNN was exhaustively hyperparameter-optimized.

## 7. How the confusion matrix and Macro-F1 were calculated

`M[a,b]` counts maps whose true class is a and predicted class is b. The diagonal contains 1,133 of 1,184 cases: **accuracy = 1133/1184 = 95.6926%**.

For class k, `TP=M[k,k]`, `FN=row_sum−TP`, and `FP=column_sum−TP`. Precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)`, and F1 is `2TP/(2TP+FP+FN)`. **Macro-F1 is the arithmetic mean of the nine class F1 values**, giving rare classes equal weight rather than weighting by sample count.

For Edge-Loc, `TP=117, FN=33, FP=4`. Precision is `117/121=96.69%`; recall is `117/150=78%`; F1 is `234/271≈0.8635`. Of the 33 missed Edge-Loc cases, 18 were labeled Edge-Ring and 15 Scratch. A high precision value alone would hide this recall weakness.

| Model | Accuracy | Macro-F1 | Log loss | ECE, 10 bins |
|---|---:|---:|---:|---:|
| Random forest | 89.61% | 0.9028 | 0.6870 | 0.3267 |
| CNN | 95.69% | 0.9524 | 0.1271 | 0.0142 |
| CNN + temperature scaling | 95.69% | 0.9524 | 0.1254 | 0.0098 |

![Measured test confusion matrix](../results/review_v1/confusion_matrix.png)

## 8. Probability calibration

A 90% softmax score is not automatically a 90% real-world correctness rate. Temperature scaling holds the model fixed and computes `softmax(log(p)/T)`. SciPy bounded scalar optimization selects T in [0.1,10] by calibration-set log loss. A common positive temperature preserves class order, so classification accuracy stays unchanged.

Log loss assesses probability assigned to the true class. Ten-bin ECE aggregates gaps between mean confidence and empirical correctness within confidence bins. These are different measures and neither alone proves every aspect of calibration. Both decreased on this test. Factory prevalence and distribution changes could invalidate that calibration.

## 9. Review policies and resource optimization

The default assignment is `h_i=argmax p_i`. A correct label has cost 0; predicting Normal for a defect-pattern map has assumed cost c in {1,5,10}; other pattern errors have cost 1. This is a **pattern-assignment loss assumption**, not the measured financial loss of shipping faulty chips.

Expected loss is `r_i=Σ_y p_i(y)C(y,h_i)`; uncertainty is `u_i=1−max p_i`. With equal duration and a count limit K, selecting the K largest scores maximizes the corresponding score sum. Sorting takes approximately O(N log N); MILP is unnecessary in that equal-time case. When c=1, expected loss equals uncertainty.

For unequal assumed durations:

$$\max_{z_i\in\{0,1\}}\sum_i r_i z_i \quad\text{subject to}\quad \sum_i t_i z_i\le B.$$

This is a 0-1 knapsack formulation solved using SciPy `milp` / HiGHS, with a 15-second limit and target relative MIP gap 0.001. Actual status and gap are recorded rather than labeling every termination as exact optimality. A loss-per-time greedy baseline is also evaluated. Durations of 1/2/3 units come from training-set fail-die-count tertiles and are **not measured review times**.

Human recovery rates of 100/95/90% are expected-value scenarios: selected errors are corrected at that rate and otherwise retain the original model decision. Actual human review and newly introduced human mistakes were not observed.

| Condition | Measured/simulated outcome | Meaning |
|---|---|---|
| No review | 51 errors, 4.31% | Original classifier test errors |
| Equal count, 20%, perfect recovery | Uncertainty and expected-loss policies each leave 9 errors, 0.76% | Random selection leaves 40.3 on average across 30 seeds |
| Cost-sensitive count policies | Same residual outcomes for c=1/5/10 | No demonstrated extra advantage over uncertainty |
| 10% simulated time, c=5 | Uncertainty 16 errors, MILP 17 | Expected-loss optimization can be worse in realized errors |
| 20% simulated time, c=5 | Uncertainty 9, MILP and greedy 5 | No realized-error improvement over greedy here |

The 30 random selections share one test set; they are not 30 independent manufacturing trials. This test has zero defect-to-Normal misclassifications, limiting what the realized cost sensitivity can establish.

## 10. Sequence, components, and deployment model

```mermaid
sequenceDiagram
    actor User as Review user
    participant UI as Browser
    participant API as Flask review_app
    participant Store as Saved test CSV
    participant Policy as review_policy
    User->>UI: Choose fraction, policy, cost
    UI->>API: GET /api/review
    API->>Store: Read probabilities and source IDs
    API->>Policy: Score and select without truth
    Policy-->>API: Selected positions
    API->>API: Evaluate residuals after selection using truth
    API-->>UI: Recommendations and metric JSON
    User->>UI: Select item
    UI->>API: GET /api/map/position
    API-->>UI: Saved 52x52 map
    UI-->>User: Canvas die-state rendering
```

```mermaid
flowchart TB
    subgraph Local[Implemented deployment: local workstation]
      subgraph Batch[Offline experiment process]
        N[Public NPZ] --> Q[wafer_data validation]
        Q --> T[TensorFlow CNN training]
        T --> K[Calibration and test]
        K --> F[Weights, CSV, JSON, held-out maps]
        K --> O[Policies and SciPy MILP]
        O --> R[Report and posters]
      end
      subgraph Serving[Local web simulator]
        F --> A[Flask port 5001]
        A --> P[Recompute probability-based selection]
        A --> B[Browser Canvas and tables]
      end
    end
    Future[Future: hosted server, authentication, review logs, monitoring] -. requires implementation .-> Serving
```

The actual review server binds to `127.0.0.1:5001` and reads saved held-out predictions. The original `app.py` is a separate single-map inspector that can load a model file. The new review interface does not retrain the CNN per request, communicate with equipment, or execute production decisions. No database, cloud deployment, authentication, or monitoring has been implemented. Deployment architecture and batch training are separate concepts.

## 11. Iteration and failures

| Observation | Decision and correction | Remaining limitation |
|---|---|---|
| GitHub documented unverified metrics, while local metadata reported 94.18% | Train a new auditable split instead of adopting an unverified old score | No direct improvement claim over that historical run |
| Undocumented die state 3 | Quarantine complete maps; do not guess PASS/FAIL meaning | Provider clarification is still needed |
| Twenty duplicates survived eligibility screening | Keep one representative per D4 canonical group | Near-duplicate GAN siblings may remain |
| Raw softmax confidence may mislead | Fit temperature on separate calibration cases | Factory prevalence and drift remain untested |
| Expected-loss ranking matched uncertainty outcomes | Retain the null result | Additional cost-policy value is not established |
| MILP increased actual errors under one budget | Distinguish expected objective and realized errors | Real costs and times are needed before increasing complexity |
| Replay UI could resemble live inference | Disclose saved-test replay in UI and docs | Online operation requires separate validation |

Execution also required resolving a network restriction when cloning GitHub and installing missing test/PDF tools into local isolated folders. Those packaging issues are documented separately from the semester's scientific reasoning rather than inflated into major research discoveries.

## 12. Verification and reproduction

Six unit tests passed: three original data tests plus probability-cost scoring, temperature argmax preservation, and a small knapsack instance checked by exhaustive enumeration. `verify_review_artifacts.py` checks cross-split hash uniqueness, class presence, budget feasibility, Flask JSON responses, zero-review behavior, and map retrieval. Passing software checks does not establish factory performance.

Follow [the execution guide](FINAL_PROJECT_GUIDE_KR.md). Raw NPZ data, held-out map arrays, and trained weights remain outside Git. Derived predictions, split manifests, evaluation tables, source code, and actual package versions are included. The measured run used CPU and TensorFlow 2.22.0rc0. Only one training seed was run; training variation and external generalization remain open.

## 13. Prioritized next steps

1. Replace assumed duration, human recovery, and error costs with measured review records.
2. Obtain independent lot/time-separated data with generated/measured provenance.
3. Investigate Edge-Loc versus Edge-Ring/Scratch errors and label quality.
4. Redesign as multi-label learning before including the 30,000 mixed-pattern maps.
5. Run shadow review before any production use; then add logging, authentication, and monitoring.

## References

- [MixedWM38 data and research provenance](https://github.com/Junliangwangdhu/WaferMap)
- [TensorFlow Conv2D](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2D)
- [scikit-learn F1 score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [SciPy MILP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)
