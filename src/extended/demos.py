import numpy as np

def sample_demos(env, pi, n_traj, horizon=20, noise=0.0, seed=0):

    if noise<0.0 or noise > 1:
        raise ValueError("noise is not in [0,1]")
    
    rng = np.random.default_rng(seed)

    trajs_s = []
    trajs_a = []
    trajs_s2 = []
    done = [0]*(n_traj*horizon)
    noisy_list = []
    for _ in range(n_traj):

        s = rng.choice(env.S, p=env.p0)
        for _ in range(horizon):
            is_noisy = rng.random() < noise
            if is_noisy:
                a = rng.integers(env.A)
            else:
                a = rng.choice(env.A, p=pi[s])

            noisy_list.append(is_noisy)
            s2 = rng.choice(env.S, p=env.P[s, a])

            trajs_a.append(a)
            trajs_s.append(s)
            trajs_s2.append(s2)
            s = s2

    return {
    "s": np.array(trajs_s),
    "a": np.array(trajs_a),
    "s_next": np.array(trajs_s2),
    "done": np.zeros(n_traj * horizon),
    "noisy": np.array(noisy_list), 
    }