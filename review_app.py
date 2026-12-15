"""Interactive held-out experiment viewer, not a live fab deployment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from review_policy import cost_matrix, expected_loss, top_k
from wafer_data import CLASS_NAMES

app = Flask(__name__)
OUT = Path(__file__).parent/'outputs/review_v1'


@app.get('/')
def home():
    return render_template('review.html')


@app.get('/api/review')
def review():
    if not (OUT/'evaluation.json').exists():
        return jsonify(error='실험이 아직 완료되지 않았습니다.'), 503
    table = pd.read_csv(OUT/'test_predictions.csv')
    p = table[[f'p_{j}' for j in range(9)]].to_numpy()
    y, pred = table.true_class.to_numpy(), table.predicted_class.to_numpy()
    fraction = min(.5, max(0., request.args.get('fraction', .2, type=float)))
    missed_cost = min(20., max(1., request.args.get('cost', 5., type=float)))
    policy = request.args.get('policy', 'expected_loss')
    risk = expected_loss(p, cost_matrix(missed_cost))
    scores = risk if policy == 'expected_loss' else 1-p.max(axis=1)
    if policy == 'random':
        scores = np.random.default_rng(42).random(len(y))
    chosen = top_k(scores, int(len(y)*fraction))
    mask = np.zeros(len(y), dtype=bool)
    mask[chosen] = True
    costs = cost_matrix(missed_cost)[y, pred]
    results = []
    for i in chosen[:40]:
        results.append(dict(position=int(i), source_index=int(table.source_index.iloc[i]),
            prediction=CLASS_NAMES[pred[i]], truth=CLASS_NAMES[y[i]],
            confidence=float(p[i].max()), expected_loss=float(risk[i]),
            correct=bool(y[i] == pred[i])))
    return jsonify(total=len(y), review_count=len(chosen),
        baseline_errors=int(np.sum(y != pred)), residual_errors=int(np.sum((y != pred) & ~mask)),
        baseline_cost=float(costs.sum()), residual_cost=float(costs[~mask].sum()),
        samples=results, metrics=json.loads((OUT/'evaluation.json').read_text(encoding='utf-8')),
        assumptions='고정 테스트 집합 · 검토자가 선택된 오분류를 100% 교정하는 이상적 시나리오 · 비용은 가정 점수')


@app.get('/api/map/<int:position>')
def wafer(position):
    with np.load(OUT/'heldout_maps.npz') as data:
        if not 0 <= position < len(data['maps']):
            return jsonify(error='invalid position'), 400
        return jsonify(map=data['maps'][position].astype(int).tolist())


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=False)
