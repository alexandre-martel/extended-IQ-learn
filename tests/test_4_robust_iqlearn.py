import numpy as np
import torch

from extended.baselines import behavioral_cloning
from extended.demos import sample_demos
from extended.gridworld import GridWorld
from extended.iqlearn import iq_loss
from extended.iqlearn_robust import fit_robust, iq_loss_weighted
from extended.soft_rl import expected_return, soft_policy, soft_value_iteration

# !! Corrected AI Generated Test !!

GAMMA, ALPHA = 0.9, 5.0

def setup():
    env = GridWorld()
    _, _, pi_E = soft_value_iteration(env.P, env.R, GAMMA)
    return env, pi_E


def test_weighted_loss_with_unit_weights_equals_iq_loss():
    rng = np.random.default_rng(0)
    n = 50
    s, a, s2 = (torch.as_tensor(rng.integers(k, size=n)) for k in (25, 5, 25))
    done = torch.zeros(n, dtype=torch.float64)
    Q = torch.randn(25, 5, dtype=torch.float64)
    w = torch.ones(n, dtype=torch.float64)
    assert torch.allclose(iq_loss_weighted(Q, s, a, s2, done, w, GAMMA, ALPHA),
                          iq_loss(Q, s, a, s2, done, GAMMA, ALPHA))


def test_demos_record_noise_rate():
    env, pi_E = setup()
    demos = sample_demos(env, pi_E, n_traj=50, horizon=20, noise=0.3, seed=0)
    assert abs(demos["noisy"].mean() - 0.3) < 0.03
    assert not sample_demos(env, pi_E, 5, 20, noise=0.0)["noisy"].any()


def test_bc_on_clean_demos_reaches_expert():
    env, pi_E = setup()
    demos = sample_demos(env, pi_E, n_traj=30, horizon=20, seed=0)
    pi = behavioral_cloning(demos, env.S, env.A)
    assert np.allclose(pi.sum(axis=1), 1.0)
    ret_E = expected_return(env.P, env.R, pi_E, env.p0, GAMMA)
    assert expected_return(env.P, env.R, pi, env.p0, GAMMA) > 0.95 * ret_E


def test_robust_downweights_harmful_noise_and_recovers_expert():
    env, pi_E = setup()
    demos = sample_demos(env, pi_E, n_traj=30, horizon=20, noise=0.3, seed=0)
    Q, w, _ = fit_robust(demos, env.S, env.A, GAMMA, ALPHA, eta0=0.3, beta=3.0)
    harmful = demos["noisy"] & (pi_E[demos["s"], demos["a"]] < 0.1)   # bruit qui contredit l'expert
    assert w[harmful].mean() < 0.2 < 0.6 < w[~demos["noisy"]].mean()
    ret_E = expected_return(env.P, env.R, pi_E, env.p0, GAMMA)
    assert expected_return(env.P, env.R, soft_policy(Q)[0], env.p0, GAMMA) > 0.95 * ret_E