# Verification of Lemma 3.2

import numpy as np
from extended.gridworld import GridWorld
from extended.soft_rl import inverse_soft_bellman, soft_value_iteration, logsumexp

GAMMA = 0.9


def test_true_reward_is_recovered():
    env = GridWorld()
    Q, _, _ = soft_value_iteration(env.P, env.R, GAMMA)
    r = inverse_soft_bellman(Q, env.P, GAMMA)    

    assert np.allclose(r, env.R, atol=1e-6)

def test_random_reward_with_slippery_dynamics():

    env = GridWorld(slip=0.3)
    R = np.random.default_rng(0).normal(size=(env.S, env.A))
    Q, _, _ = soft_value_iteration(env.P, R, GAMMA)
    r = inverse_soft_bellman(Q, env.P, GAMMA)    

    assert np.allclose(r, R, atol=1e-6)

def test_logsumexp_and_policy_are_normalized():
    assert np.allclose(logsumexp(np.array([[1., 2., 3.]]), axis=1), 3.40760596)
    env = GridWorld()
    Q, _, pi = soft_value_iteration(env.P, env.R, GAMMA)
    assert np.allclose(pi.sum(axis=1), 1.0)