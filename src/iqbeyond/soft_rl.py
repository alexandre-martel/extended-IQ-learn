import numpy as np

def logsumexp(x, axis=-1):
    m= np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m)))).squeeze(axis)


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


def occupancy(P, piu, p0, gamma):
    """frequency of every couple (s, a) (for eval purpose)"""

def expected_return(P,R,p0, gamma):
    """Score of a policy under the true Reward R (for eval purpose)"""