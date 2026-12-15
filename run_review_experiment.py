"""Frozen split -> CNN -> held-out calibration -> finite review experiments."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '4')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from wafer_data import CLASS_NAMES, load_eligible
from review_policy import calibrate, cost_matrix, expected_loss, top_k, greedy_budget, optimize_budget


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def metrics(y, p):
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    ece = 0.
    for lo in np.linspace(0, .9, 10):
        mask = (conf >= lo) & (conf < lo + .1 + (1e-9 if lo > .89 else 0))
        if mask.any():
            ece += mask.mean() * abs(np.mean(y[mask] == pred[mask]) - conf[mask].mean())
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'log_loss': float(log_loss(y, p, labels=np.arange(9))), 'ece_10_bins': float(ece),
            'confusion_matrix': confusion_matrix(y, pred, labels=np.arange(9)).tolist(),
            'per_class': classification_report(y, pred, labels=np.arange(9),
                target_names=CLASS_NAMES, output_dict=True, zero_division=0)}


def prepare(data, out, seed):
    maps, labels, source_ids, audit = load_eligible(data)
    # D4-equivalent exact maps cannot cross split boundaries. Keep one representative.
    keys = [min(hashlib.sha256(t.astype('uint8').tobytes()).hexdigest()
                for k in range(4) for t in (np.rot90(m, k), np.fliplr(np.rot90(m, k)))) for m in maps]
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    conflicting = [key for key, group in groups.items() if len(set(labels[group])) > 1]
    keep = np.array([group[0] for key, group in groups.items() if key not in conflicting])
    audit.update(duplicate_maps_removed=len(maps)-len(groups),
                 conflicting_groups_removed=len(conflicting), final_unique_maps=len(keep))
    maps, labels, source_ids = maps[keep], labels[keep], source_ids[keep]
    keys = np.asarray(keys)[keep]
    all_ids = np.arange(len(labels))
    dev, test = train_test_split(all_ids, test_size=.15, stratify=labels, random_state=seed)
    dev, calibration = train_test_split(dev, test_size=.10/.85, stratify=labels[dev], random_state=seed)
    train, validation = train_test_split(dev, test_size=.15/.75, stratify=labels[dev], random_state=seed)
    splits = dict(train=train, validation=validation, calibration=calibration, test=test)
    manifest = []
    for name, rows in splits.items():
        for i in rows:
            manifest.append(dict(source_index=int(source_ids[i]), split=name,
                                 class_id=int(labels[i]), canonical_hash=keys[i]))
    pd.DataFrame(manifest).to_csv(out/'split_manifest.csv', index=False)
    assert len(set(np.concatenate(list(splits.values())))) == len(labels)
    write_json(out/'data_audit.json', audit)
    return maps, labels, source_ids, splits, audit


def evaluate_review(y, p, source_ids, maps, train_maps, out, seed):
    n = len(y)
    pred = p.argmax(axis=1)
    uncertainty = 1 - p.max(axis=1)
    # Observable complexity proxy only. Units are simulated, not measured minutes.
    cut = np.quantile(np.sum(train_maps == 2, axis=(1, 2)), [1/3, 2/3])
    times = 1 + np.digitize(np.sum(maps == 2, axis=(1, 2)), cut)
    rows, decisions, solver = [], [], []
    for missed_cost in [1., 5., 10.]:
        costs = cost_matrix(missed_cost)
        risks = expected_loss(p, costs)
        realized = costs[y, pred]
        for fraction in [0., .1, .2, .3]:
            k = int(n * fraction)
            selected = {'uncertainty': top_k(uncertainty, k), 'expected_loss': top_k(risks, k)}
            # Common seeds; random repetitions measure policy randomization only.
            for r in range(30):
                selected[f'random_{r}'] = np.random.default_rng(seed+r).permutation(n)[:k]
            for policy, chosen in selected.items():
                chosen_mask = np.zeros(n, dtype=bool)
                chosen_mask[chosen] = True
                for human_recovery in [1., .95, .9]:
                    residual = 1 - chosen_mask * human_recovery
                    rows.append(dict(mode='equal_count', missed_pattern_cost=missed_cost,
                        fraction=fraction, policy=policy.split('_')[0] if policy.startswith('random_') else policy,
                        repetition=int(policy.split('_')[1]) if policy.startswith('random_') else 0,
                        human_error_recovery=human_recovery, review_count=len(chosen),
                        review_units=int(times[chosen].sum()), budget_units=None,
                        residual_error_rate=float(np.mean((pred != y) * residual)),
                        residual_missed_patterns=float(np.sum((y != 0) * (pred == 0) * residual)),
                        residual_cost=float(np.sum(realized * residual)),
                        baseline_cost=float(realized.sum())))
                if missed_cost == 5. and fraction == .2 and not policy.startswith('random'):
                    decisions.extend(dict(source_index=int(source_ids[i]), policy=policy,
                                          rank=rank+1) for rank, i in enumerate(chosen))
            if fraction > 0:
                budget = int(times.sum() * fraction)
                optimized, status = optimize_budget(risks, times, budget)
                solver.append(dict(missed_pattern_cost=missed_cost, fraction=fraction,
                                   budget_units=budget, **status))
                budget_policies = {'uncertainty': greedy_budget(uncertainty, times, budget),
                    'loss_per_unit': greedy_budget(risks/times, times, budget), 'MILP': optimized,
                    'random': greedy_budget(np.random.default_rng(seed).random(n), times, budget)}
                for policy, chosen in budget_policies.items():
                    residual = np.ones(n)
                    residual[chosen] = 0
                    assert times[chosen].sum() <= budget
                    rows.append(dict(mode='time_budget', missed_pattern_cost=missed_cost,
                        fraction=fraction, policy=policy, repetition=0, human_error_recovery=1.,
                        review_count=len(chosen), review_units=int(times[chosen].sum()), budget_units=budget,
                        residual_error_rate=float(np.mean((pred != y) * residual)),
                        residual_missed_patterns=float(np.sum((y != 0) * (pred == 0) * residual)),
                        residual_cost=float(np.sum(realized * residual)), baseline_cost=float(realized.sum())))
    pd.DataFrame(rows).to_csv(out/'review_policy_results.csv', index=False)
    pd.DataFrame(decisions).to_csv(out/'review_selection_20pct.csv', index=False)
    write_json(out/'optimization_status.json', solver)
    table = pd.DataFrame({'source_index': source_ids, 'true_class': y, 'predicted_class': pred,
        'confidence': p.max(axis=1), 'uncertainty': uncertainty,
        'expected_loss': expected_loss(p, cost_matrix(5.)), 'simulated_review_units': times})
    for j, name in enumerate(CLASS_NAMES):
        table[f'p_{j}'] = p[:, j]
    table.to_csv(out/'test_predictions.csv', index=False)


def run(args):
    start = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data).resolve()
    maps, y, ids, s, audit = prepare(data, out, args.seed)
    print('AUDIT', audit, flush=True)
    print('SPLITS', {k: len(v) for k, v in s.items()}, flush=True)
    x = maps.astype('float32')[..., None]/2
    import tensorflow as tf
    from train_cnn import build_model
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    model = build_model(tf)
    weights = compute_class_weight('balanced', classes=np.arange(9), y=y[s['train']])
    history = model.fit(x[s['train']], y[s['train']], validation_data=(x[s['validation']], y[s['validation']]),
        epochs=args.epochs, batch_size=64, class_weight=dict(enumerate(weights)), verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=.5, min_lr=1e-5),
                   tf.keras.callbacks.CSVLogger(str(out/'training_history.csv'))])
    model.save(out/'wafer_cnn.keras')
    cal_p = model.predict(x[s['calibration']], verbose=0)
    fit = minimize_scalar(lambda log_t: log_loss(y[s['calibration']], calibrate(cal_p, np.exp(log_t)), labels=np.arange(9)),
                          bounds=(np.log(.1), np.log(10.)), method='bounded')
    temperature = float(np.exp(fit.x))
    raw = model.predict(x[s['test']], verbose=0)
    calibrated = calibrate(raw, temperature)
    # Fixed reference model trained on exactly the same training maps.
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=args.seed, n_jobs=4)
    rf.fit(x[s['train']].reshape(len(s['train']), -1), y[s['train']])
    rf_p = rf.predict_proba(x[s['test']].reshape(len(s['test']), -1))
    report = {'cnn_raw': metrics(y[s['test']], raw), 'cnn_calibrated': metrics(y[s['test']], calibrated),
              'random_forest': metrics(y[s['test']], rf_p), 'temperature': temperature,
              'epochs_ran': len(history.history['loss']), 'elapsed_seconds': time.perf_counter()-start,
              'split_counts': {k: len(v) for k, v in s.items()}, 'seed': args.seed,
              'dataset_sha256': hashlib.file_digest(data.open('rb'), 'sha256').hexdigest(),
              'dataset_source': 'https://github.com/Junliangwangdhu/WaferMap',
              'python': platform.python_version(), 'tensorflow': tf.__version__,
              'devices': [str(d) for d in tf.config.list_physical_devices()],
              'limitations': ['Single source holdout, not fab/lot/time external validation',
                  'Exact D4 duplicate removal cannot rule out all augmented siblings',
                  'Review cost and duration are scenario assumptions; no measured economic savings',
                  'Human recovery scenarios are expected values, not observed reviewer outcomes']}
    evaluate_review(y[s['test']], calibrated, ids[s['test']], maps[s['test']], maps[s['train']], out, args.seed)
    write_json(out/'evaluation.json', report)
    write_json(out/'local_config.json', {'data': str(data)})
    np.savez_compressed(out/'heldout_maps.npz', maps=maps[s['test']])
    print(json.dumps({k: {m: v[m] for m in ['accuracy','macro_f1','log_loss']} for k,v in report.items() if isinstance(v,dict) and 'accuracy' in v}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default='outputs/review_v1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=30)
    run(parser.parse_args())
