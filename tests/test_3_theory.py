import numpy as np

from extended.demos import sample_demos
from extended.gridworld import GridWorld
from extended.iqlearn import fit_exact, fit_from_demos
from extended.soft_rl import expected_return, occupancy, soft_policy, soft_value_iteration

GAMMA, ALPHA = 0.9, 5.0

def setup():
    env = GridWorld()
    _,_, pi_E = soft_value_iteration(env.P, env.R, GAMMA)
    rho_E = occupancy(env.P, pi_E, env.p0, GAMMA)
    return env, pi_E, rho_E

def test_3a_concavity_same_policy_from_any_init():
    env, _, rho_E = setup()

    # We only check visited states, because in other way, only the init pput the value and might be different
    visited = rho_E.sum(axis=1) > 1e-3 
    policies = [soft_policy(fit_exact(rho_E, env.P, GAMMA, ALPHA, seed=k, init_std=1.0))[0] for k in range(5)]
    for pi in policies[1:]:
        assert np.max(np.abs(pi[visited] - policies[0][visited])) < 1e-2

