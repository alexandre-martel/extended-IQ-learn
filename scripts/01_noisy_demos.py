import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from extended.baselines import behavioral_cloning
from extended.demos import sample_demos
from extended.gridworld import GridWorld
from extended.iqlearn import fit_from_demos
from extended.iqlearn_robust import fit_robust
from extended.soft_rl import expected_return, occupancy, soft_policy, soft_value_iteration

# !! Corrected AI Generated Script!!
GAMMA, ALPHA = 0.9, 5.0
NOISES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = range(5)
N_TRAJ, HORIZON = 30, 20

env = GridWorld()
_, _, pi_E = soft_value_iteration(env.P, env.R, GAMMA)
d_E = occupancy(env.P, pi_E, env.p0, GAMMA).sum(axis=1)
ret_E = expected_return(env.P, env.R, pi_E, env.p0, GAMMA)


def ret(pi):
    return expected_return(env.P, env.R, pi, env.p0, GAMMA)

def tv(pi):
    return float(np.sum(d_E * 0.5 * np.abs(pi_E - pi).sum(axis=1)))

def iq(demos):
    return soft_policy(fit_from_demos(demos, env.S, env.A, GAMMA, ALPHA, steps=600, lr=0.1))[0]


METHODS = ["BC", "IQ-Learn", "EM, estimated eta", "Robust Beta=1", "Robust Beta=3", "Robust Beta=10", "Oracle"]
results = {m: {"return": np.zeros((len(NOISES), len(SEEDS))), "tv": np.zeros((len(NOISES), len(SEEDS)))} for m in METHODS}
eta_hat = np.zeros((len(NOISES), len(SEEDS)))

for i, noise in enumerate(NOISES):
    for j, seed in enumerate(SEEDS):
        demos = sample_demos(env, pi_E, N_TRAJ, HORIZON, noise=noise, seed=seed)
        eta = max(noise, 0.05)   # We assume eta is known
        clean = {k: v[~demos["noisy"]] for k, v in demos.items()}

        Q_em, _, eta_hat[i, j] = fit_robust(demos, env.S, env.A, GAMMA, ALPHA, eta0=0.2, beta=1.0, estimate_eta=True)
        policies = {
            "BC": behavioral_cloning(demos, env.S, env.A),
            "IQ-Learn": iq(demos),
            "EM, estimated eta": soft_policy(Q_em)[0],
            "Robust Beta=1": soft_policy(fit_robust(demos, env.S, env.A, GAMMA, ALPHA, eta0=eta, beta=1.0)[0])[0],
            "Robust Beta=3": soft_policy(fit_robust(demos, env.S, env.A, GAMMA, ALPHA, eta0=eta, beta=3.0)[0])[0],
            "Robust Beta=10": soft_policy(fit_robust(demos, env.S, env.A, GAMMA, ALPHA, eta0=eta, beta=10.0)[0])[0],
            "Oracle": iq(clean),
        }
        for m, pi in policies.items():
            results[m]["return"][i, j] = ret(pi)
            results[m]["tv"][i, j] = tv(pi)
    print(f"bruit {noise:.1f} : " + " | ".join(f"{m} {results[m]['return'][i].mean():.1f}" for m in METHODS)
          + f" | eta estimé {eta_hat[i].mean():.3f}")

out = Path("results")
out.mkdir(exist_ok=True)
summary = {m: {k: {"mean": v.mean(axis=1).round(3).tolist(), "std": v.std(axis=1).round(3).tolist()}
               for k, v in r.items()} for m, r in results.items()}
summary["eta_hat"] = {"mean": eta_hat.mean(axis=1).round(4).tolist(), "std": eta_hat.std(axis=1).round(4).tolist()}
summary["noises"] = NOISES
summary["expert_return"] = ret_E
(out / "track3_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


STYLE = {
    "BC": dict(color="#9AA5B1", ls="--", marker="s"),
    "IQ-Learn": dict(color="#1B2A41", ls="-", marker="o"),
    "EM, estimated eta": dict(color="#5C6B7E", ls=":", marker="x"),
    "Robust Beta=1": dict(color="#E9B384", ls="-", marker="^"),
    "Robust Beta=3": dict(color="#E07A1F", ls="-", marker="^", lw=2.5),
    "Robust Beta=10": dict(color="#A4441A", ls="-", marker="^"),
    "Oracle": dict(color="#2A9D8F", ls="-.", marker="D"),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for m in METHODS:
    for ax, key in [(axes[0], "return"), (axes[1], "tv")]:
        mean, std = results[m][key].mean(axis=1), results[m][key].std(axis=1)
        ax.plot(NOISES, mean, label=m, **STYLE[m])
        ax.fill_between(NOISES, mean - std, mean + std, color=STYLE[m]["color"], alpha=0.12)
axes[0].axhline(ret_E, color="k", lw=1, ls=":", label="Expert (without noise)")
axes[0].set(xlabel="noise proportion in demos", ylabel="return (true reward)", title="Is the task succeded ?")
axes[1].set(xlabel="noise proportion in demos", ylabel="tv distance from the expert", title="DO we still imitate the expert ?")
axes[2].plot(NOISES, NOISES, "k:", label="real proportion")
axes[2].errorbar(NOISES, eta_hat.mean(axis=1), yerr=eta_hat.std(axis=1), color="#5C6B7E", marker="x", label="EM estimated proprtion")
axes[2].set(xlabel="real noise proportion", ylabel="noise proportion", title="Is the noise proportion identifiable ?")
axes[0].legend(fontsize=8, loc="lower left")
axes[2].legend(fontsize=9)
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out / "track3_noisy_demos.png", dpi=150)
print("chart : results/track3_noisy_demos.png | numbers : results/track3_results.json")