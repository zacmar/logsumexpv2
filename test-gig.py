import torch

import logsumexpv2 as lse
import torch as th

dtype = th.float32
device = 'cuda'

a = 20 + th.randn((32, 48, 16, 16), dtype=dtype, device=device)
b = 20 + th.randn((32, 48, 16, 16), dtype=dtype, device=device)
p = 0.5 * th.ones_like(a)

res = lse.gig_sampler(a, b, p)
print(torch.allclose(a, res))
