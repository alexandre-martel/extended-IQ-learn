from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from extended.demos import sample_demos
from extended.gridworld import ACTIONS, GridWorld
from extended.iqlearn import fit_from_demos
from extended.soft_rl import expected_return, inverse_soft_bellman, soft_policy, soft_value_iteration

GAMMA, ALPHA = 0.9, 5.0

env = GridWorld()
_, _, pi_E = soft_value_iteration(env.P, env.R, GAMMA)
demos = sample_demos(env, pi_E, n_traj=30, horizon=20, seed=0)
Q = fit_from_demos(demos, env.S, env.A, GAMMA, ALPHA)
pi, _ = soft_policy(Q)

r_hat = inverse_soft_bellman(Q, env.P, GAMMA)

_, _, pi_retrained = soft_value_iteration(env.P, r_hat, GAMMA)

for name, p in [("expert", pi_E), ("IQ-Learn", pi), ("Retrained on r_hat", pi_retrained)]:
    print(f"{name}: {expected_return(env.P, env.R, p, env.p0, GAMMA)}")


# AI generated ! be carefull
#.     V
def draw(ax, values, title, policy=None):
    im = ax.imshow(values.reshape(env.size, env.size), cmap="RdYlGn")
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046)
    if policy is not None:                                   
        for s in range(env.S):
            r, c = env.coords(s)
            dr, dc = ACTIONS[int(policy[s].argmax())]
            if (dr, dc) != (0, 0) and s != env.idx(*env.goal):
                ax.arrow(c, r, 0.3 * dc, 0.3 * dr, head_width=0.15, color="k")  
    ax.set_xlim(-0.5, env.size - 0.5); ax.set_ylim(env.size - 0.5, -0.5)


fig, axes = plt.subplots(1, 3, figsize=(13, 4))
draw(axes[0], env.state_reward(), "True reward + expert", pi_E)
draw(axes[1], (pi * r_hat).sum(axis=1), "New Reward calculated", pi)
draw(axes[2], np.log(np.bincount(demos["s"], minlength=env.S) + 1), "Expert visits (log)")
plt.tight_layout()
Path("results").mkdir(exist_ok=True)
plt.savefig("results/00_sanity_check.png", dpi=120)
print("registered image: results/00_sanity_check.png")