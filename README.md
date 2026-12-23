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

## Official code

Available here : [Div99/IQ-Learn](https://github.com/Div99/IQ-Learn))
