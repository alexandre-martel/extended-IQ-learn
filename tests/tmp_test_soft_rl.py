import numpy as np
from iqbeyond.gridworld import GridWorld
from iqbeyond.soft_rl import *

print(logsumexp(np.array([[1., 2., 3.]]), axis=1))   # [3.4076]
print(logsumexp(np.array([[1000., 1000.]]), axis=1)) # [1000.6931], pas inf

env = GridWorld()
Q, V, pi = soft_value_iteration(env.P, env.R, 0.9)
print(pi[20].round(3))    # [0.495 0.003 0.003 0.495 0.003] : haut ou droite, à égalité
print(V[4].round(3))      # 116.094
rho = occupancy(env.P, pi, env.p0, 0.9)
print(rho.sum())          # 1.0
print(expected_return(env.P, env.R, pi, env.p0, 0.9))              # 37.27
print(expected_return(env.P, env.R, np.full((25, 5), 0.2), env.p0, 0.9))  # -10.84 (politique au hasard)