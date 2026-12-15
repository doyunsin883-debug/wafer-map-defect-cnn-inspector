import itertools
import numpy as np
from review_policy import calibrate, cost_matrix, expected_loss, optimize_budget, top_k


def test_risk_is_probability_weighted_cost_for_fixed_prediction():
    p = np.array([[.6, .4, 0, 0, 0, 0, 0, 0, 0], [.1, .9, 0, 0, 0, 0, 0, 0, 0]])
    assert np.allclose(expected_loss(p, cost_matrix(5)), [2., .1])
    assert top_k(expected_loss(p, cost_matrix(5)), 1).tolist() == [0]


def test_temperature_preserves_argmax_and_probabilities():
    p = np.array([[.1, .7, .2]])
    c = calibrate(p, 2.)
    assert c.argmax() == p.argmax()
    assert np.allclose(c.sum(axis=1), 1)
    assert c.max() < p.max()


def test_budget_solver_against_complete_enumeration():
    scores = np.array([9., 6., 5., 3.])
    times = np.array([4, 3, 2, 1])
    chosen, status = optimize_budget(scores, times, 5)
    feasible = [sum(scores[i] for i in range(4) if mask[i])
                for mask in itertools.product([0, 1], repeat=4)
                if sum(times[i]*mask[i] for i in range(4)) <= 5]
    assert times[chosen].sum() <= 5
    assert np.isclose(scores[chosen].sum(), max(feasible))
    assert status['mip_gap'] == 0
