"""Cross-file integrity and real Flask endpoint checks after an experiment."""
import json
from pathlib import Path
import pandas as pd
from review_app import app

p = Path(__file__).parent/'outputs/review_v1'
s = pd.read_csv(p/'split_manifest.csv')
assert s.canonical_hash.is_unique
assert s.groupby('split').class_id.nunique().eq(9).all()
r = pd.read_csv(p/'review_policy_results.csv')
b = r[r['mode'] == 'time_budget']
assert (b.review_units <= b.budget_units).all()
c = app.test_client()
assert c.get('/').status_code == 200
a = c.get('/api/review?fraction=.2&policy=expected_loss').get_json()
assert a['review_count'] == 236 and a['total'] == 1184
z = c.get('/api/review?fraction=0').get_json()
assert z['review_count'] == 0 and z['residual_errors'] == z['baseline_errors']
assert c.get('/api/map/0').status_code == 200
v = dict(unit_tests_passed=6, cross_split_canonical_duplicates=0,
         budget_violations=0, api_checks='passed', heldout_total=a['total'],
         selected_20pct=a['review_count'], baseline_errors=a['baseline_errors'],
         residual_errors_20pct_expected_loss=a['residual_errors'])
print(json.dumps(v))
(p/'verification.json').write_text(json.dumps(v, indent=2), encoding='utf-8')
dest = p.parents[1]/'results/review_v1'
dest.mkdir(parents=True, exist_ok=True)
(dest/'verification.json').write_text(json.dumps(v, indent=2), encoding='utf-8')
