import numpy as np
import torch
import torch.nn as nn

def phi_chi2(r, alpha):
    return r - r**2 / (4*alpha)

def iq_loss(Q, s, a, s_next, done, gamma, alpha):
    V = torch.logsumexp(Q, axis=-1)   
    y = (1 - done)*gamma*V[s_next]                
    r = Q[s, a] - y
    
    term_expert = torch.mean(phi_chi2(r, alpha))     
    term_value = torch.mean(V[s] - y)
    
    return -(term_expert - term_value)

# Specific test for our GridWorld where we have P and rho_E
def iq_loss_exact(Q, rho_E, P, gamma, alpha):
    V = torch.logsumexp(Q, dim=1)
    EV_next = P @ V                                       
    r = Q - gamma * EV_next
    term_expert = (rho_E * phi_chi2(r, alpha)).sum()
    term_value = ((V[:, None] - gamma * EV_next) * rho_E).sum()                                
    return -(term_expert - term_value)

def train(loss_fn, S, A, steps=3000, lr=0.05, seed=0, init_std=0.0):

    torch.manual_seed(seed)
    Q = (init_std * torch.randn(S, A, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([Q], lr=lr)

    for _ in range(steps):
        loss = loss_fn(Q)
        opt.zero_grad()      
        loss.backward()
        opt.step()

    return Q.detach().numpy()

def fit_from_demos(demos, S, A, gamma=0.9, alpha=0.5, **train_kwargs):
    s = torch.as_tensor(demos["s"], dtype=torch.long)          
    a = torch.as_tensor(demos["a"], dtype=torch.long)     
    s2 = torch.as_tensor(demos["s_next"], dtype=torch.long)
    done = torch.as_tensor(demos["done"], dtype=torch.float64)
    return train(lambda Q: iq_loss(Q, s, a, s2, done, gamma, alpha), S, A, **train_kwargs)


def fit_exact(rho_E, P, gamma=0.9, alpha=0.5, **train_kwargs):
    S, A = rho_E.shape
    rho = torch.as_tensor(rho_E, dtype=torch.float64)
    Pt = torch.as_tensor(P, dtype=torch.float64)
    return train(lambda Q: iq_loss_exact(Q, rho_E, P, gamma, alpha), S, A, **train_kwargs)
