"""Review decisions use probabilities only; ground truth is evaluation-only."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import softmax


def calibrate(probabilities, temperature):
    return softmax(np.log(np.clip(probabilities, 1e-12, 1)) / temperature, axis=1)


def cost_matrix(missed_pattern_cost=5.0):
    # Rows = true map pattern; columns = assigned pattern. Not physical die yield.
    cost = np.ones((9, 9)) - np.eye(9)
    cost[1:, 0] = missed_pattern_cost
    return cost


def expected_loss(probabilities, costs):
    predicted = probabilities.argmax(axis=1)
    return np.sum(probabilities * costs[:, predicted].T, axis=1)


def top_k(scores, k):
    order = np.argsort(-np.asarray(scores), kind='stable')
    return order[:int(k)]


def greedy_budget(scores, times, budget):
    selected, used = [], 0
    for i in np.argsort(-np.asarray(scores), kind='stable'):
        if used + times[i] <= budget:
            selected.append(int(i))
            used += int(times[i])
    return np.array(selected, dtype=int)


def optimize_budget(scores, times, budget):
    result = milp(-np.asarray(scores), integrality=np.ones(len(scores)),
                  bounds=Bounds(0, 1),
                  constraints=LinearConstraint(np.asarray(times)[None, :], -np.inf, budget),
                  options={'time_limit': 15, 'mip_rel_gap': 0.001})
    if result.x is None:
        raise RuntimeError(f'No feasible review solution: {result.message}')
    chosen = np.flatnonzero(result.x > .5)
    if np.sum(times[chosen]) > budget + 1e-6:
        raise AssertionError('Review budget exceeded')
    return chosen, {'solver_status': int(result.status),
                    'solver_message': result.message,
                    'mip_gap': float(result.mip_gap),
                    'expected_gain': float(np.sum(np.asarray(scores)[chosen]))}
