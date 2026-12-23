import torch
from iqbeyond.iqlearn import iq_loss
N = 10
s = torch.zeros(N, dtype=torch.long); a = s.clone(); s2 = s.clone()
done = torch.zeros(N, dtype=torch.float64)
Q = torch.zeros(25, 5, dtype=torch.float64)
print(iq_loss(Q, s, a, s2, done, 0.9, 5.0).item())   # 1.7143