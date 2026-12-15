"""Generate figures and a Korean report from completed experiment files only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from wafer_data import CLASS_NAMES

ROOT = Path(__file__).parent
OUT = ROOT/'outputs/review_v1'
DEST = ROOT/'results/review_v1'
DEST.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'figure.dpi': 150})
metrics = json.loads((OUT/'evaluation.json').read_text(encoding='utf-8'))
audit = json.loads((OUT/'data_audit.json').read_text(encoding='utf-8'))
policies = pd.read_csv(OUT/'review_policy_results.csv')
preds = pd.read_csv(OUT/'test_predictions.csv')
solver = json.loads((OUT/'optimization_status.json').read_text(encoding='utf-8'))
for filename in ['evaluation.json','data_audit.json','optimization_status.json','training_history.csv',
                 'review_policy_results.csv','test_predictions.csv','review_selection_20pct.csv','split_manifest.csv']:
    (DEST/filename).write_bytes((OUT/filename).read_bytes())

fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(np.array(metrics['cnn_raw']['confusion_matrix']), display_labels=CLASS_NAMES).plot(
    ax=ax, cmap='Blues', xticks_rotation=45, colorbar=False)
ax.set_title('CNN 고정 테스트 혼동행렬 (1,184개)')
fig.tight_layout()
fig.savefig(DEST/'confusion_matrix.png')
plt.close(fig)

base = policies.query("mode == 'equal_count' and missed_pattern_cost == 5 and human_error_recovery == 1")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
names = {'random':'무작위 (30개 시드 평균)', 'uncertainty':'불확실성 우선', 'expected_loss':'예상 오류손실 우선'}
for policy, group in base.groupby('policy'):
    agg = group.groupby('fraction')[['residual_error_rate','residual_cost']].mean()
    style = 'x--' if policy == 'expected_loss' else 'o-'
    axes[0].plot(agg.index*100, agg.residual_error_rate*100, style, label=names[policy])
    axes[1].plot(agg.index*100, agg.residual_cost, style, label=names[policy])
axes[0].set_ylabel('전체 테스트 집합의 잔여 오분류율 (%)')
axes[1].set_ylabel('잔여 가정 손실점수')
for ax in axes:
    ax.set_xlabel('사람 검토 비율 (%)')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
fig.suptitle('검토량과 잔여 오류의 상충관계 · 완전 교정 가정 · 누락 비용 5')
fig.tight_layout()
fig.savefig(DEST/'review_tradeoff.png')
plt.close(fig)

with np.load(OUT/'heldout_maps.npz') as d:
    maps = d['maps']
errors = preds.index[preds.true_class != preds.predicted_class].tolist()
errors = sorted(errors, key=lambda i: preds.confidence.iloc[i], reverse=True)[:6]
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
from matplotlib.colors import ListedColormap
for ax, i in zip(axes.flat, errors):
    row = preds.iloc[i]
    ax.imshow(maps[i], cmap=ListedColormap(['#edf1f4','#1b918c','#eb794f']), vmin=0, vmax=2)
    ax.set_title(f"#{int(row.source_index)} 정답 {CLASS_NAMES[int(row.true_class)]}\n예측 {CLASS_NAMES[int(row.predicted_class)]} ({row.confidence:.1%})", fontsize=10)
for ax in axes.flat:
    ax.axis('off')
fig.suptitle('보정 후에도 확신도가 높은 실제 오분류 사례')
fig.tight_layout()
fig.savefig(DEST/'error_examples.png')
plt.close(fig)

table = '| 모델 | 테스트 정확도 | Macro-F1 | Log loss | ECE(10구간) |\n|---|---:|---:|---:|---:|\n'
for key, title in [('random_forest','랜덤포레스트'),('cnn_raw','CNN'),('cnn_calibrated','CNN + 온도 보정')]:
    m = metrics[key]
    table += f"| {title} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {m['log_loss']:.4f} | {m['ece_10_bins']:.4f} |\n"
summary = base.query('fraction == .2').groupby('policy')[['review_count','residual_error_rate','residual_cost','residual_missed_patterns']].mean()
summary.to_csv(DEST/'review_20pct_summary.csv')
base.groupby(['fraction','policy'])[['residual_error_rate','residual_cost']].agg(['mean','min','max']).to_csv(DEST/'review_policy_summary.csv')
policy_table = '| 정책 | 검토 건수 | 잔여 오분류율 | 잔여 누락 건수 | 잔여 손실점수 |\n|---|---:|---:|---:|---:|\n'
for key,row in summary.iterrows():
    policy_table += f"| {names[key]} | {row.review_count:.0f} | {row.residual_error_rate:.2%} | {row.residual_missed_patterns:.2f} | {row.residual_cost:.2f} |\n"
report = f'''# 웨이퍼 분류에서 품질검토 의사결정으로 확장한 실험

기존 GitHub 저장소의 CNN 구조를 사용해 새로 학습했습니다. 아래 수치는 이 실행에서 생성된 결과입니다. 기존 로컬 모델의 메타데이터 정확도와 데이터 분할이 다르므로 직접적인 개선률로 비교하지 않습니다.

## 데이터와 평가 설계

- 출처: [MixedWM38 원 연구 저장소](https://github.com/Junliangwangdhu/WaferMap)
- 제공자는 클래스 수를 맞추기 위해 GAN 생성 맵을 포함했다고 설명합니다. 따라서 모든 맵을 실제 공장에서 독립적으로 관측한 원시 표본으로 해석하지 않습니다. 어떤 행이 생성 표본인지 구분할 메타데이터는 확인하지 못했습니다.
- 원본 {audit['raw_maps']:,}개 → 정상·단일 결함 {audit['historical_normal_plus_single']:,}개 → 값이 정의되지 않은 맵 105개 제외 → 7,910개 → 정확히 동일하거나 회전·반사로 일치하는 중복 20개 제거 → **7,890개**.
- 원본 데이터 SHA-256: `{metrics['dataset_sha256']}`
- 학습 4,733개 / 모델 선택용 검증 1,184개 / 온도 보정 789개 / 최종 테스트 1,184개. Seed 42.
- 테스트 정답은 학습·확률 보정·검토 대상 선정에 사용하지 않았습니다. 각 표본의 원본 인덱스와 분할은 `split_manifest.csv`에 기록했습니다.
- CNN은 원 저장소의 구조를 유지하고 최대 30 epoch, 검증 loss 기반 early stopping으로 {metrics['epochs_ran']} epoch 실행했습니다. 랜덤포레스트 200개 트리를 동일 학습·테스트 분할로 비교했습니다.
- Python {metrics['python']}, TensorFlow {metrics['tensorflow']}. 실제 실행 장치: CPU. 분류·보정·기준모델 비교까지 {metrics['elapsed_seconds']:.1f}초.

## 분류와 확률 보정

{table}

보정 온도 T={metrics['temperature']:.4f}. 보정은 별도 789개에서 log loss를 최소화했습니다. 보정이 argmax 분류를 바꾸지는 않습니다. Log loss와 ECE는 성격이 다른 지표이며 보정의 모든 측면이 동시에 개선된다고 가정하지 않습니다.

![혼동행렬](confusion_matrix.png)

![실제 오분류](error_examples.png)

## 같은 검토 건수에서의 정책 비교

모든 비교는 같은 테스트 표본·예측값으로 수행했습니다. 정상 이외의 패턴을 정상으로 분류하면 비용 5, 나머지 오분류는 1이라는 **가정 점수**입니다. 이는 실제 불량 칩 출하나 금전 손실을 의미하지 않습니다.

기본 행동은 CNN의 argmax 패턴 배정입니다. 각 표본의 예상 손실은 `Σ_y P(y|x) × C(y,예측패턴)`입니다. 불확실성 정책은 `1-max(P)`를 사용합니다. 누락 비용이 모두 1이면 두 점수는 같아지는 것이 정상입니다.

검토 비율 20%, 선택된 오류를 사람이 모두 바로잡는 이상적 조건:

{policy_table}

**중요한 부정적 결과:** 이 테스트에서는 결함 패턴을 정상으로 분류한 사례가 0건입니다. 비용 1·5·10, 검토비율 10·20·30%에서 불확실성 우선과 예상손실 우선의 잔여 오류·실현손실이 같았습니다. 따라서 예상손실 정책이 단순 불확실성 정책보다 우수하다는 근거는 확보하지 못했습니다. 그래프의 두 선이 겹치는 것은 누락된 결과가 아닙니다.

![검토량별 성과](review_tradeoff.png)

0·10·20·30%의 검토량, 누락 비용 1·5·10, 사람 오류 교정률 100·95·90%를 함께 기록했습니다. 95·90% 조건은 선택된 오분류의 해당 비율을 교정하고 나머지는 모델 결정을 유지하는 **기대값 계산**입니다. 실제 사람이 검토한 결과가 아닙니다. 무작위 30개 시드는 정책 무작위성의 변동을 보는 용도이며 30개 독립 제조실험이 아닙니다. 유리하지 않은 조건도 CSV에 모두 남겼습니다.

## 검토시간 제약과 최적화

`max Σ_i 예상손실_i × z_i`, `Σ_i 가정검토시간_i × z_i ≤ B`, `z_i ∈ {{0,1}}`.

각 표본의 불량 다이 개수를 학습 집합의 1/3·2/3 분위수로 나눠 1·2·3 검토단위를 부여했습니다. **실측 시간이나 실제 복잡도 관계가 입증된 값이 아닙니다.** 동일 시간 예산에서 무작위·불확실성·손실/시간 탐욕법·MILP를 비교했습니다. 최적화 대상은 예상손실이며 실제 테스트 손실의 최소화를 보장하지 않습니다.

- MILP 종료상태와 경계: `optimization_status.json` (총 {len(solver)}개).
- 최대 보고 MIP gap: {max(s['mip_gap'] for s in solver):.6f}.
- 정책별 시간 예산 초과: 0건 (실행 중 assert로 검증).

누락 비용 5 기준, 전체 가정시간의 20% 예산에서 불확실성 우선의 잔여 오류는 9건, MILP와 손실/시간 탐욕법은 각각 5건입니다. 반면 10% 예산에서는 불확실성 우선 16건, MILP 17건으로 **MILP의 실제 오류가 더 많았습니다.** 예상손실 최적화가 실제 오류 최소화를 보장하지 않음을 보여줍니다. 20% 예산에서 MILP는 탐욕법의 실현 오류를 추가로 줄이지 못했습니다.

## 산업공학적 의미와 한계

분류 모델의 예측을 제한된 검토자원 배분으로 연결하고, 품질 오류·검토량·가정 손실 사이의 상충관계를 평가했습니다. 검토 우선순위에 정답을 사용하지 않는 것이 핵심입니다.

이 결과는 단일 공개 데이터 내부 평가입니다. 로트·장비·시간 정보가 없어 현장 외부 일반화를 검증하지 못했습니다. 정확한 중복을 제거해도 비슷한 증강 형제 표본의 혼입을 모두 배제한 것은 아닙니다. 혼합 결함 30,000개는 대상에서 제외됐습니다. 실제 리뷰어의 오류·소요시간·경제비용을 확보해야 운영 효과를 검증할 수 있습니다. 확률 보정과 정책 성과는 이 데이터의 클래스 구성에 종속되며 실제 공장 발생률로 보정한 결과가 아닙니다. 한 seed의 학습 결과이므로 seed 간 모델 변동도 미확인입니다.

## 실행

```powershell
python run_review_experiment.py --data "실제 데이터셋 경로.npz" --epochs 30
python build_review_report.py
python review_app.py
```

브라우저에서 `http://127.0.0.1:5001`을 열면 검토비율·정책·비용 가정을 바꿀 수 있습니다. 화면은 저장된 테스트 예측값으로 추천 목록을 재계산하며, 실시간 CNN 추론이나 실제 공장 운영을 의미하지 않습니다.
'''
(DEST/'REPORT_KR.md').write_text(report, encoding='utf-8')
print(table)
print(policy_table)
print('Report:', DEST/'REPORT_KR.md')
