# iq-learn-beyond

Extensions of IQ-Learn ([Garg et al., 2021](https://arxiv.org/abs/2106.12142)) in a tabular gridworld:
reward transfer under dynamics shift, robustness to noisy demonstrations, and divergence choice
(KL, mixed regularizers).

## Installation and sanity checks

```bash
uv sync                                  
git clone https://github.com/Div99/IQ-Learn third_party/IQ-Learn  
uv run pytest                            
uv run python scripts/00_sanity_check.py  
```

## Structure

```
src/iqbeyond/
  gridworld.py   grille 5x5, dynamique P[s,a,s'] explicite (slip = glace glissante)
  soft_rl.py     value iteration soft, Bellman inverse, mesure d'occupation (NumPy, exact)
  demos.py       démonstrations d'expert, bruitées si besoin
  iqlearn.py     IQ-Learn tabulaire (chi2, hors ligne) en PyTorch
tests/
  test_1_inverse_bellman.py      lemme 3.2
  test_2_matches_official_loss.py   même perte que le code officiel
  test_3_theory.py               propositions 3.4 à 3.6
scripts/00_sanity_check.py       vraie récompense vs récompense retrouvée
```

## Code officiel

Le code officiel ([Div99/IQ-Learn](https://github.com/Div99/IQ-Learn)) est sous une licence Stanford
qui interdit sa redistribution. Il n'est donc pas inclus ici : le test 2 l'importe depuis un clone
local dans `third_party/`, que git ignore.
