import numpy as np

def logsumexp(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)

def soft_policy(Q):
    """ Soft optimal policy, it tranforms a Q_expert table in a policy pi_expert and 
    a value V to recreate a real expert"""

    V = logsumexp(Q, axis=-1)
    pi = np.exp(Q - V[:, None])
    return pi, V


    

def soft_value_iteration(P, R, gamma, tol=1e-10, max_iter=100_000):
    """Apply soft bellmann in a loop until convergence to obtain optimal Q for a given r
    This is actually the expert creation."""

    Q = np.zeros_like(R, dtype=float)
    for _ in range(max_iter):
        V = logsumexp(Q, axis=-1)
        Q_new = R + gamma* P@V

        if np.max(np.abs(Q_new - Q)) < tol: 
            Q = Q_new         
            break
        Q = Q_new

    pi, V = soft_policy(Q)
    return Q, V, pi
    

def inverse_soft_bellman(Q, P, gamma):
    """ DO the opposite way and find the implicit reward r from a Q table"""
    return Q - gamma* P @ (logsumexp(Q, axis=-1))


# For eval purpose

def occupancy(P, pi, p0, gamma):
    """frequency of every couple (s, a) (for eval purpose)"""
    S = P.shape[0]
    A =  P.shape[1]
    P_pi = np.zeros((S, S))
    for s in range(S):
        for t in range(S):          
            for a in range(A):
                P_pi[s, t] += pi[s, a] * P[s, a, t]

    d = (1 - gamma) * np.linalg.solve(np.eye(S) - gamma * P_pi.T, p0)
    return d[:, None] * pi                                     

def expected_return(P,R, pi, p0, gamma):
    """Score of a policy under the true Reward R (for eval purpose)"""

    S = P.shape[0]
    P_pi = np.einsum("sa,sat->st", pi, P)                   
    r_pi = (pi * R).sum(axis=1)                              
    v = np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi)      
    return float(p0 @ v)                                     