# Wafer Classification and Review Decision Support

**Gachon University InFact campus academic society · four members · one semester.**

Shin Do-yun contributed **topic selection, data analysis, CNN modeling, and industrial-engineering decision evaluation**. This is a student research prototype and final-project extension, not a production system.

[Bilingual README](README.md) · [Full English lifecycle record](docs/FINAL_TECHNICAL_RECORD_EN.md) · [한국어 전체 기록](docs/FINAL_TECHNICAL_RECORD_KR.md) · [English poster PDF](output/pdf/wafer_final_project_poster_3pages_en.pdf)

## The project in three posters

![Question, workflow, and genuine source patterns](https://raw.githubusercontent.com/doyunsin883-debug/wafer-map-defect-cnn-inspector/main/assets/final_diagrams/mobile_poster_page_01_en.png)
![Data audit, models, and confusion matrix](https://raw.githubusercontent.com/doyunsin883-debug/wafer-map-defect-cnn-inspector/main/assets/final_diagrams/mobile_poster_page_02_en.png)
![Review allocation and limitations](https://raw.githubusercontent.com/doyunsin883-debug/wafer-map-defect-cnn-inspector/main/assets/final_diagrams/mobile_poster_page_03_en.png)

## Question and evidence

Wafers with the same fail-die fraction can have different spatial patterns. We classify nine patterns with a CNN, then ask which outputs should receive limited human review. The technical record follows the entire data-science lifecycle from use-case specifications and requirements to model theory, evaluation calculations, optimization, sequence/deployment diagrams, implementation, actual setbacks, and future validation.

The source contains 38,015 maps, including mixed patterns and some GAN-generated examples. Screening, invalid-state quarantine, and exact/D4 deduplication yield 7,890 cases. Training/validation/calibration/test counts are 4,733/1,184/789/1,184.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Random forest | 89.61% | 0.9028 |
| CNN | 95.69% | 0.9524 |

Temperature scaling leaves labels unchanged while test log loss decreases from 0.1271 to 0.1254 and ECE from 0.0142 to 0.0098. Edge-Loc recall is only 78%, illustrating why overall accuracy is insufficient.

With 236 reviews and perfect correction assumed, uncertainty and expected-loss rankings each leave 9 of 51 original errors; random selection leaves 40.3 on average across 30 selection seeds. No extra count-policy benefit over uncertainty was demonstrated. MILP leaves 17 errors at 10% assumed time versus 16 for uncertainty; at 20%, both MILP and greedy selection leave 5 versus 9 for uncertainty.

These are a single-seed internal evaluation and simulated review, not factory trials. Time, cost, and human recovery are assumptions. External lots, actual review behavior, process causes, and yield gains remain unverified.

## Run

```powershell
python -m pip install -r requirements-review.txt
python run_review_experiment.py --data "path/to/MixedWM38.npz" --epochs 30
python build_review_report.py
python verify_review_artifacts.py
python review_app.py
```

Open `http://127.0.0.1:5001`. The viewer recomputes selections using saved held-out probabilities and renders original maps. Raw arrays and weights stay outside Git; derived predictions, split IDs, metrics, code, and versions are recorded. Read [the full English record](docs/FINAL_TECHNICAL_RECORD_EN.md) for concepts, formulas, use cases, and diagrams.
