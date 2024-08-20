import logsumexpv2 as lse
import math
import torch as th

vmin = -1
vmax = 1
nfeatures = 8
ncomponents = 125
sigma = (vmax - vmin) / (ncomponents - 1)
sigmas = sigma * th.ones((nfeatures, ncomponents),
                         dtype=th.float64,
                         device='cuda')

mus = th.linspace(vmin, vmax, ncomponents, dtype=th.float64, device='cuda')
mus = mus[None].repeat(nfeatures, 1)
mus += th.randn_like(mus) * 1e-2
weights = th.rand((nfeatures, ncomponents), dtype=th.float64, device='cuda') + 1e-5 * th.rand((nfeatures, ncomponents), dtype=th.float64, device='cuda')
sigmas += th.randn_like(sigmas) * 1e-4


def f(x):
    print(x[:, :, None].shape)
    print(mus[None, :, :, None, None].shape)
    d = x[:, :, None] - mus[None, :, :, None, None]
    return -th.logsumexp(
        -(d / sigmas[None, :, :, None, None])**2 / 2 + th.log(
            weights[None, :, :, None, None] / th.sqrt(2 * math.pi * sigmas[None, :, :, None, None]**2)
        ),
        dim=2
    )


b = 16
h, w = 32, 32
x = th.randn(b, nfeatures, h, w, dtype=th.float64, device='cuda', requires_grad=True)
sigmas.requires_grad = True
mus.requires_grad = True
weights.requires_grad = True

f_th = f(x)
dxf_th = th.autograd.grad(f_th.sum(), x, create_graph=True)[0]
dxdxf_th = th.autograd.grad(dxf_th.sum(), x, retain_graph=True)[0]

dsf_th = th.autograd.grad(f_th.sum(), sigmas, retain_graph=True)[0]
dsdxf_th = th.autograd.grad(dxf_th.sum(), sigmas, retain_graph=True)[0]

dmf_th = th.autograd.grad(f_th.sum(), mus, retain_graph=True)[0]
dmdxf_th = th.autograd.grad(dxf_th.sum(), mus, retain_graph=True)[0]

dwf_th = th.autograd.grad(f_th.sum(), weights, retain_graph=True)[0]
dwdxf_th = th.autograd.grad(dxf_th.sum(), weights)[0]

f_cu, dxf_cu = lse.pot_act(x, weights, mus, sigmas)
dxdxf_cu = th.autograd.grad(dxf_cu.sum(), x, retain_graph=True)[0]

dsf_cu = th.autograd.grad(f_cu.sum(), sigmas, retain_graph=True)[0]
dsdxf_cu = th.autograd.grad(dxf_cu.sum(), sigmas, retain_graph=True)[0]

dmf_cu = th.autograd.grad(f_cu.sum(), mus, retain_graph=True)[0]
dmdxf_cu = th.autograd.grad(dxf_cu.sum(), mus, retain_graph=True)[0]

dwf_cu = th.autograd.grad(f_cu.sum(), weights, retain_graph=True)[0]
dwdxf_cu = th.autograd.grad(dxf_cu.sum(), weights)[0]

assert th.allclose(f_th, f_cu)

assert th.allclose(dxf_th, dxf_cu)
assert th.allclose(dxdxf_th, dxdxf_cu)

assert th.allclose(dsf_th, dsf_cu)
assert th.allclose(dsdxf_th, dsdxf_cu)

assert th.allclose(dmf_th, dmf_cu)
assert th.allclose(dmdxf_th, dmdxf_cu)

assert th.allclose(dwf_th, dwf_cu)
assert th.allclose(dwdxf_th, dwdxf_cu)

res = lse.categorical_sampler(x, weights, mus, sigmas)
print(res)
print(res.dtype)
print(th.min(res).item())
print(th.max(res).item())
print(res.shape)
