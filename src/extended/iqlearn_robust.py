# The idea is to weight every expert transition by w_j, which is the probability of coming trully from the expert
# We train IQlearn weighting each transition with W_i
# We recalculate W_i with the learn policy with Bayes formula 
#   = "probability that expert have chosen this action" / "probability of this action, wherever it's coming from"

import torch
import numpy as np
from extended.soft_rl import soft_policy
from extended.iqlearn import phi_chi2, train

def iq_loss_weighted(Q, s, a, s_next, done, w, gamma, alpha):
    V = torch.logsumexp(Q, dim=1)
    y = (1 - done) * gamma * V[s_next]
    r = Q[s, a] - y
    term_expert = (w * phi_chi2(r, alpha)).sum() / w.sum() # The new ponderation is here
    term_value = (V[s] - y).mean()                         # Not here because this is still true for noisy and not noisy trajectories      
    return -(term_expert - term_value)

def fit_robust(demos, S, A, gamma=0.9, alpha=5.0, eta0=0.2, beta=3.0, em_rounds=6,
               steps=600, lr=0.1, estimate_eta=False):
    s = torch.as_tensor(demos["s"], dtype=torch.long)
    a = torch.as_tensor(demos["a"], dtype=torch.long)
    s2 = torch.as_tensor(demos["s_next"], dtype=torch.long)
    done = torch.as_tensor(demos["done"], dtype=torch.float64)

    w = np.ones(len(demos["s"]))
    eta, Q = eta0, np.zeros((S, A))

    for _ in range(em_rounds):
        wt = torch.as_tensor(w, dtype=torch.float64)
        Q = train(lambda Q_: iq_loss_weighted(Q_, s, a, s2, done, wt, gamma, alpha), S, A, steps=steps, lr=lr)
        pi_beta, _ = soft_policy(beta * Q)
        p = (1 - eta) * pi_beta[demos["s"], demos["a"]]
        w = p / (p + eta / A)

        if estimate_eta:
            eta = float(np.clip(1 - w.mean(), 1e-3, 0.9))

    return Q, w, eta