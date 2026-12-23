import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from extended.iqlearn import iq_loss



OFFICIAL = Path(__file__).resolve().parents[1] / "third_party" / "IQ-Learn" / "iq_learn"
GAMMA, ALPHA = 0.9, 0.5





@pytest.mark.skipif(not (OFFICIAL / "iq.py").exists(), reason="clone officiel absent")
def test_same_value_as_official_iq_loss():
    sys.path.insert(0, str(OFFICIAL))
    from iq import iq_loss as official_iq_loss

    # We decided tu uses random values for Q instead of 0 because because
    # there is less chance to have an invisible error because the values
    # nullify each other or anything. Transitions do not need to be realistics,
    # we just verify the formula, not the learning.
    rng = np.random.default_rng(0)
    n = 64
    s = torch.as_tensor(rng.integers(25, size=n))
    a = torch.as_tensor(rng.integers(5, size=n))
    s2 = torch.as_tensor(rng.integers(25, size=n))
    done = torch.zeros(n, dtype=torch.float64)
    Q = torch.randn(25, 5, dtype=torch.float64)
    V = torch.logsumexp(Q, dim=1)

    # We use :
        # divergence chi
        # The loss is the expert value (calculated on the expert transitions)
        # chi=False and regularize=False because we do not handle for tests these additionnal terms to chi
        # grad_pen=False is only usefull for W1 according to the paper
        # alpha is the strengh of the penalty chi

    # These SimpleNameSpace are used to stick to their architecture because their function call
    # actually agent.args.method (like agent.getV(obs), agent.gamma, ..)
    method = SimpleNamespace(div="chi", chi=False, loss="value_expert", grad_pen=False, regularize=False, alpha=0.5)
    agent = SimpleNamespace(args=SimpleNamespace(method=method), gamma=0.9, getV=lambda obs: V[obs])

    # They use (n, 1) tennsors and we use (n,) so we need to reshape
    col = lambda x: x.reshape(-1, 1)

    # All our transition comes from the expert, not the agent, so we put one evrywhere
    is_expert = torch.ones(n, 1, dtype=torch.bool)   

    # Their output is obs, next_obs, action, env_reward, done, is_expert
    # but wu use env_reward = None because iqlearn never use the true reward
    batch = (s, s2, col(a), None, col(done), is_expert)

    theirs, _ = official_iq_loss(agent, col(Q[s, a]), col(V[s]), col(V[s2]), batch)
    ours = iq_loss(Q, s, a, s2, done, GAMMA, ALPHA)

    # Final test (PASSED)
    assert torch.allclose(ours, theirs, atol=1e-10)
