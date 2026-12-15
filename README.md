<div align="center">

# WAFER MAP · QUALITY REVIEW DECISION SUPPORT
## 웨이퍼 결함 분류에서 품질검토 의사결정까지

**가천대학교 InFact 교내 학회 · 4인 · 한 학기 프로젝트**<br/>
**Gachon University InFact · four-member, semester-long academic-society project**

Python · TensorFlow/Keras · CNN · Calibration · SciPy MILP · Flask

[한국어 전체 기술기록](docs/FINAL_TECHNICAL_RECORD_KR.md) · [Full English technical record](docs/FINAL_TECHNICAL_RECORD_EN.md)<br/>
[한국어 3장 PDF](output/pdf/wafer_final_project_poster_3pages.pdf) · [English 3-page PDF](output/pdf/wafer_final_project_poster_3pages_en.pdf)<br/>
[실험 결과](results/review_v1/REPORT_KR.md) · [실행 안내](docs/FINAL_PROJECT_GUIDE_KR.md) · [English README](README_EN.md)

</div>

## 1. 프로젝트와 내 역할 / Project and contribution

반도체 검사 후 각 다이를 정상·불량으로 기록한 **52×52 웨이퍼 맵**에서 9개 패턴을 분류하는 CNN을 구현하고, **사람이 모두 확인할 수 없을 때 어떤 예측부터 검토할지** 비교하는 시스템으로 확장했습니다. 같은 불량률에도 위치와 모양이 다를 수 있다는 질문에서 출발했습니다.

We classify nine patterns in **52×52 post-test die-state maps**, then compare which predictions should receive limited human review. Equal fail-die rates can hide different spatial structures. The output connects classification to resource allocation and operating-policy evaluation.

**신도윤 / Shin Do-yun:** 주제 선정, 데이터 분석, CNN 모델링, 산업공학적 의사결정 평가를 담당했습니다. / Contributed topic selection, data analysis, CNN modeling, and industrial-engineering decision evaluation. 다른 팀원의 미확인 담당·기여율은 임의로 배분하지 않습니다. / Other members' unverified assignments and percentages are not reconstructed.

공개 데이터 내부 실험과 로컬 시뮬레이터이며, 실제 공정 원인·수율 개선·공장 운영을 실증한 것은 아닙니다. / This is an internal public-data study and local simulator; process causes, yield gains, and production operation have not been demonstrated.

## 2. 전체 사고와 진행 흐름 / Reasoning and workflow

```mermaid
flowchart TD
    A[같은 불량률, 다른 위치 패턴<br/>Same fail rate, different geometry] --> B[공개 데이터 검증·정제<br/>Validate and clean]
    B --> C[학습·검증·보정·테스트 분리<br/>Separate four data roles]
    C --> D[CNN·랜덤포레스트 비교<br/>Compare two models]
    D --> E[오류와 확신도 평가<br/>Evaluate errors and confidence]
    E --> F[검토 인력이 제한된다면?<br/>What if review capacity is limited?]
    F --> G[무작위·불확실성·예상손실 정책<br/>Compare review policies]
    G --> H[시간 예산 MILP<br/>Optimize assumed time budgets]
    H --> I[웹 비교·한계·불리한 결과 기록<br/>Viewer and evidence, including failures]
```

중간발표에서는 데이터·CNN 코드·검사 UI를 다뤘습니다. 최종발표 확장은 그 코드를 가져와 새 분할로 실제 학습·평가한 결과입니다. 기존 로컬 모델의 94.18% 메타데이터를 새 성능으로 재사용하지 않았습니다.

The midterm covered data, CNN implementation, and an inspection UI. The final extension actually trained and evaluated that architecture with a new traceable split. The historical local metadata score of 94.18% was not adopted as the new result.

## 3. 3장으로 읽는 프로젝트 / Three-page visual guide

### 한국어 포스터

1장은 전체 흐름과 실제 라벨 표본, 2장은 데이터와 모델 검증, 3장은 검토 의사결정과 상충관계입니다. PDF는 텍스트 검색·선택이 가능하고, 이미지는 클릭해 확대할 수 있습니다.

![한국어 1장: 전체 흐름과 9개 패턴](output/pdf/poster_page_01.png)
![한국어 2장: 데이터, CNN, 혼동행렬](output/pdf/poster_page_02.png)
![한국어 3장: 검토정책과 최적화](output/pdf/poster_page_03.png)

<details>
<summary><b>English posters — expand to read all three pages</b></summary>

The pages explain the question and source patterns, data and measured model quality, and review allocation with unfavorable results. A searchable English PDF is linked above.

![English 1: workflow and source patterns](output/pdf/poster_page_01_en.png)
![English 2: data and model evaluation](output/pdf/poster_page_02_en.png)
![English 3: review allocation and limitations](output/pdf/poster_page_03_en.png)

</details>

## 4. 데이터와 패턴 / Data and pattern meaning

[MixedWM38](https://github.com/Junliangwangdhu/WaferMap)의 `arr_0`는 맵, `arr_1`은 8개 결함의 이진 표시입니다. 다이 값은 0=바깥, 1=정상, 2=불량입니다. 사진이 아닌 전기검사 결과 지도입니다. 제공자는 GAN 생성 맵을 일부 포함했다고 설명하므로 모든 표본을 독립적인 공장 실측으로 해석하지 않습니다.

These are die-state maps and defect flags, not microscope photographs. The provider states that GAN-generated maps supplement the data; row-level measured/generated provenance is unavailable.

| 단계 / Stage | 수 / Maps | 처리 / Decision |
|---|---:|---|
| 원본 / Raw | 38,015 | Includes mixed patterns |
| 정상·단일 / Normal + single | 8,015 | Exclude 30,000 mixed-pattern maps |
| 값 검증 / Valid states | 7,910 | Quarantine 105 maps with undocumented code 3 |
| 중복 제거 / Deduplicated | **7,890** | Remove 20 exact / rotation / reflection duplicates |
| 학습·검증·보정·테스트 / Four splits | **4,733 / 1,184 / 789 / 1,184** | Stratified, seed 42; IDs and hashes saved |

Normal은 불량 다이가 0개라는 뜻이 아니라 지배적 패턴이 없는 클래스입니다. 포스터의 그림은 학습 집합에서 설명용으로 고른 실제 라벨 표본이며 모델 예측이 아닙니다. [원본 인덱스와 선정 기준](output/pdf/pattern_example_provenance.json)

Normal does not require zero failing dies. Poster maps are illustrative labeled training examples, not CNN predictions or equipment diagnoses.

## 5. 방법·이론·실제 성능 / Methods, concepts, and results

| 기법 / Method | 개념과 역할 / Concept and role |
|---|---|
| CNN | 작은 필터를 공유해 인접 다이 특징 학습 / Shared filters learn local spatial features |
| Random forest | 여러 결정트리를 결합한 기준 모델 / Ensemble reference model, 200 trees |
| Class weighting | 드문 클래스의 학습 손실 기여 증가 / Training-only rare-class weighting |
| Temperature scaling | 별도 집합에서 확신도 보정 / Separate-set confidence calibration preserving argmax |
| Confusion matrix·Macro-F1 | 오류 위치와 클래스별 성능 확인 / Locate errors and weight classes equally |
| Review ranking | 같은 건수 안에서 검토 대상 선택 / Rank under equal review capacity |
| MILP / Knapsack | 서로 다른 가정시간과 예산 고려 / Allocate unequal assumed durations |
| Flask·Canvas | 추천과 원본 맵 연결 / Saved-test inspection and policy comparison |

CNN 구조는 `Conv32 → pooling → Conv64 → pooling → Conv128 → pooling → global average → Dense128 → Dropout0.3 → Softmax9`입니다. Adam, cross-entropy, 검증 loss 기반 early stopping으로 학습했습니다. / The model uses Adam, cross-entropy, and validation-loss early stopping. Final test labels do not train or calibrate it.

| 모델 / Model | Accuracy | Macro-F1 | Log loss | ECE |
|---|---:|---:|---:|---:|
| Random forest | 89.61% | 0.9028 | 0.6870 | 0.3267 |
| CNN | **95.69%** | **0.9524** | 0.1271 | 0.0142 |
| CNN + calibration | **95.69%** | **0.9524** | **0.1254** | **0.0098** |

**산출 예시 / Worked calculation:** 혼동행렬의 행은 실제값, 열은 예측입니다. / Rows are true labels; columns are predictions. Edge-Loc: `TP=117, FN=33, FP=4`. Precision `117/121=96.69%`, recall `117/150=78%`, F1 `234/271≈0.8635`. **Macro-F1 = 9개 F1의 산술평균 / arithmetic mean of the nine class F1 values.** CNN accuracy: `1133/1184=95.6926%`.

층별 형상, 손실함수, Adam, 확률 보정, 지표 계산과 알고리즘의 상세 설명은 [한국어 전체 기록](docs/FINAL_TECHNICAL_RECORD_KR.md) / [Full English record](docs/FINAL_TECHNICAL_RECORD_EN.md)에 있습니다.

## 6. 산업공학적 의사결정 / Industrial-engineering decisions

확률로 먼저 선정한 뒤 정답으로 평가합니다. 236개(약 20%)를 검토하고 선택된 오류를 사람이 완전히 교정하면, 불확실성·예상손실 정책은 각각 잔여 오류 **9건(0.76%)**, 무작위 30개 시드 평균은 **40.3건**입니다. 원래 오류는 51건(4.31%)입니다. / Selection precedes truth-based evaluation. Under perfect recovery, reviewing 236 cases leaves 9 errors for both ranked policies, versus 40.3 for random selection on average and 51 without review.

**불리한 결과 / Negative results:** 같은 건수에서 비용정책의 추가 이득은 없었습니다. 가정시간 10% 예산에서는 불확실성 16건, MILP 17건으로 MILP가 불리했습니다. 20%에서는 9건 대 5건이지만 탐욕법도 5건입니다. / Cost-sensitive count ranking did not improve over uncertainty. MILP was worse at 10% assumed time and did not outperform greedy selection in realized errors at 20%.

시간·비용·사람 교정률은 가정이며 실제 검토 실험이 아닙니다. / Durations, costs, and human recovery are scenario assumptions, not measured human-review outcomes.

## 7. 유스케이스·시퀀스·배치 구조 / Use cases, sequence, deployment

```mermaid
flowchart LR
    A[분석자 / Analyst] --> U1([검증·학습·평가<br/>Validate, train, evaluate])
    A --> U2([보고서 생성<br/>Generate reports])
    B[검토자 / Reviewer] --> U3([정책·검토량 선택<br/>Choose policy and capacity])
    B --> U4([추천 맵 확인<br/>Inspect recommendations])
    C[평가자 / Evaluator] --> U5([정답 공개<br/>Reveal truth])
    U1 --> U3 --> U4 --> U5
```

```mermaid
sequenceDiagram
    actor User as 사용자 / User
    participant UI as Browser
    participant API as Flask
    participant Policy as Review policy
    User->>UI: 정책·비율 / Policy and fraction
    UI->>API: GET /api/review
    API->>Policy: 확률로 선정 / Select using probabilities
    Policy-->>API: 선정 인덱스 / Selected IDs
    API->>API: 선정 후 평가 / Evaluate after selection
    API-->>UI: 목록·지표 / List and metrics
    User->>UI: 맵 선택 / Select map
    UI->>API: GET /api/map/position
    API-->>UI: 52x52 map
```

```mermaid
flowchart TB
    subgraph PC[현재 배치 / Local workstation]
      NPZ[Public NPZ] --> Train[오프라인 학습·보정 / Offline training]
      Train --> Files[가중치·CSV·JSON / Artifacts]
      Files --> App[Flask 127.0.0.1:5001]
      App --> UI[Browser and Canvas]
      Files --> Report[보고서·포스터 / Reports and posters]
    end
    Future[운영 서버·인증·모니터링 / Future production services] -. 미구현 / Not implemented .-> App
```

Mermaid 유스케이스 관계도이며 정식 UML 도구 출력을 주장하지 않습니다. UC-01~08 명세, 예외와 수용조건, 구성요소·분석모델은 한·영 전체 기록에서 설명합니다. / Full use-case specifications, exceptions, acceptance criteria, analysis models, and architecture are explained in both records.

## 8. 시행착오·검증·남은 한계 / Iteration, checks, limitations

| 확인한 문제 / Observation | 수정과 배움 / Response |
|---|---|
| 과거 성능의 재현 기록 부족 / Insufficient old evidence | 새 분할·예측 장부로 측정 / New traceable evaluation |
| 값 3과 중복 / Invalid states and duplicates | 임의 변환 대신 격리·중복 제거 / Quarantine and deduplicate |
| 높은 정확도에도 Edge-Loc 취약 / Weak class despite high accuracy | 클래스별 오류 분석 / Inspect per-class errors |
| 비용정책 추가 효과 없음 / No extra cost-policy benefit | 우월성을 가정하지 않고 결과 보존 / Retain the null result |
| MILP 예상값과 실현 성과 차이 / Expected vs realized loss | 목적값과 운영 성과를 구분 / Evaluate both |

단위 테스트 **6개 통과**, 분할 간 정확한 D4 중복 **0**, 시간 예산 위반 **0**을 확인했습니다. 실제 검토시간·사람 오류·외부 로트·공정 원인·수율 개선은 미검증입니다. / Six tests passed, with zero exact cross-split D4 duplicates and zero budget violations. Real workload, reviewer behavior, external generalization, and yield impact remain unverified.

## 9. 실행과 자료 / Run and artifacts

```powershell
python -m pip install -r requirements-review.txt
python run_review_experiment.py --data "path/to/MixedWM38.npz" --epochs 30
python build_review_report.py
python verify_review_artifacts.py
python review_app.py
```

Open **http://127.0.0.1:5001**. 신규 화면은 저장된 테스트 예측에서 정책을 재계산합니다. / The new UI recomputes policies from saved held-out predictions, not live factory data. Source arrays and weights remain outside Git. Actual versions are in `review_environment_versions.json`; the run used CPU and TensorFlow 2.22.0rc0.

- [한국어 전체 기술기록](docs/FINAL_TECHNICAL_RECORD_KR.md) / [English full record](docs/FINAL_TECHNICAL_RECORD_EN.md)
- [모든 조건과 실험 결과](results/review_v1) / [All experiment artifacts](results/review_v1)
- [중간발표 시점 보관본](README_MIDTERM_ARCHIVE.md) / [Preserved midterm snapshot](README_MIDTERM_ARCHIVE.md)
- [InFact 활동 맥락](docs/INFACT_ACTIVITY.md) / [InFact context](docs/INFACT_ACTIVITY.md)

생성형 AI는 코드·검증 보조·문서 편집에 사용했습니다. 실제 실행 결과와 향후 계획을 구분합니다. / Generative AI assisted coding, verification, and documentation. Measured results and proposed work are distinguished.
