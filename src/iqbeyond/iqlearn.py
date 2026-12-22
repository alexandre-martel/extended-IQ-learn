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