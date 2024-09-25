import torch
from networkx.algorithms.isomorphism.matchhelpers import allclose
from tqdm import tqdm

import logsumexpv2 as lse
import torch as th
import matplotlib.pyplot as plt
import time

# Random generator taken from: https://github.com/getian107/PRScsx/blob/master/gigrnd.py
"""
Random variate generator for the generalized inverse Gaussian distribution.
Reference: L Devroye. Random variate generation for the generalized inverse Gaussian distribution.
           Statistics and Computing, 24(2):239-246, 2014.

"""

import math

from numpy import random


def psi(x, alpha, lam):
    f = -alpha * (math.cosh(x) - 1.0) - lam * (math.exp(x) - x - 1.0)
    return f


def dpsi(x, alpha, lam):
    f = -alpha * math.sinh(x) - lam * (math.exp(x) - 1.0)
    return f


def g(x, sd, td, f1, f2):
    if (x >= -sd) and (x <= td):
        f = 1.0
    elif x > td:
        f = f1
    elif x < -sd:
        f = f2

    return f


def gigrnd(a, b, p):
    # setup -- sample from the two-parameter version gig(lam,omega)
    a = float(a)
    b = float(b)
    # NOTE: Quick hack to assure that b is never zero
    b = max(b, 1e-7)
    p = float(p)
    lam = p
    omega = math.sqrt(a * b)

    if lam < 0:
        lam = -lam
        swap = True
    else:
        swap = False

    alpha = math.sqrt(math.pow(omega, 2) + math.pow(lam, 2)) - lam

    # find t
    x = -psi(1.0, alpha, lam)
    if (x >= 0.5) and (x <= 2.0):
        t = 1.0
    elif x > 2.0:
        if (alpha == 0) and (lam == 0):
            t = 1.0
        else:
            t = math.sqrt(2.0 / (alpha + lam))
    elif x < 0.5:
        if (alpha == 0) and (lam == 0):
            t = 1.0
        else:
            t = math.log(4.0 / (alpha + 2.0 * lam))

    # find s
    x = -psi(-1.0, alpha, lam)
    if (x >= 0.5) and (x <= 2.0):
        s = 1.0
    elif x > 2.0:
        if (alpha == 0) and (lam == 0):
            s = 1.0
        else:
            s = math.sqrt(4.0 / (alpha * math.cosh(1) + lam))
    elif x < 0.5:
        if (alpha == 0) and (lam == 0):
            s = 1.0
        elif alpha == 0:
            s = 1.0 / lam
        elif lam == 0:
            s = math.log(1.0 + 1.0 / alpha + math.sqrt(1.0 / math.pow(alpha, 2) + 2.0 / alpha))
        else:
            s = min(1.0 / lam, math.log(1.0 + 1.0 / alpha + math.sqrt(1.0 / math.pow(alpha, 2) + 2.0 / alpha)))

    # find auxiliary parameters
    eta = -psi(t, alpha, lam)
    zeta = -dpsi(t, alpha, lam)
    theta = -psi(-s, alpha, lam)
    xi = dpsi(-s, alpha, lam)

    p = 1.0 / xi
    r = 1.0 / zeta

    td = t - r * eta
    sd = s - p * theta
    q = td + sd

    # random variate generation
    while True:
        U = random.random()
        V = random.random()
        W = random.random()
        if U < q / (p + q + r):
            rnd = -sd + q * V
        elif U < (q + r) / (p + q + r):
            rnd = td - r * math.log(V)
        else:
            rnd = -sd + p * math.log(V)

        f1 = math.exp(-eta - zeta * (rnd - t))
        f2 = math.exp(-theta + xi * (rnd + s))
        if W * g(rnd, sd, td, f1, f2) <= math.exp(psi(rnd, alpha, lam)):
            break

    # transform back to the three-parameter version gig(p,a,b)
    rnd = math.exp(rnd) * (lam / omega + math.sqrt(1.0 + math.pow(lam, 2) / math.pow(omega, 2)))
    if swap:
        rnd = 1.0 / rnd

    rnd = rnd / math.sqrt(a / b)
    return rnd


def fpdf_gig(a, b, p, z):
    # Basic sanity checks
    assert a > 0.
    # assert b > 0.
    assert torch.all(z > 0.)

    return z ** (p - 1) * torch.exp(-0.5 * (a * z + b / z))


def gig_test_main():
    # Define the parameters of the distribution
    a, b, p = 0.8264462809917354, 1., .5

    # Generate samples
    dtype = torch.float32

    a_ten = a * th.ones((32, 48, 36, 36), dtype=dtype, device=device)
    b_ten = b * th.ones((32, 48, 36, 36), dtype=dtype, device=device)
    p_ten = p * th.ones_like(a_ten)

    print('Sampling...')
    samples1, _ = lse.gig_sampler(a_ten, b_ten, p_ten)
    samples1 = samples1.reshape(-1).cpu()
    samples2, _ = lse.gig_sampler(a_ten, b_ten, p_ten)
    samples2 = samples2.reshape(-1).cpu()
    print('Fixed random seed:', torch.allclose(samples1, samples2))

    samples, _ = lse.gig_sampler(a_ten, b_ten, p_ten)
    samples = samples.reshape(-1).cpu()
    num_samples = a_ten.numel()
    # The following line does sampling on CPU if required:
    # samples = torch.tensor([gigrnd(a, b, p) for _ in range(num_samples)])
    print('Done!')

    # Sort the samples
    samples, _ = torch.sort(samples)

    # Compute histogram
    counts, bins = torch.histogram(samples, bins=10_000)

    # Construct computation grid
    xmin, xmax, n = 1e-6, 20., 10_000
    x = torch.linspace(xmin, xmax, n, dtype=dtype)
    dx = torch.diff(x)[0]

    # Compute ground-truth
    f_gt = fpdf_gig(a, b, p, x)
    f_gt /= torch.sum(f_gt * dx)

    # Histogram / PDF
    plt.figure(figsize=(10, 10))
    plt.plot(x, f_gt, label='Ground-truth')
    plt.hist(bins[:-1], bins, weights=counts, density=True, label='Sample histogram')
    plt.xlabel('$x$')
    plt.ylabel('Probability Density')
    plt.title('Generalized inverse Gaussian sampling check')
    plt.xlim([xmin, xmax])
    plt.ylim(bottom=0.)
    plt.legend()
    plt.tight_layout()

    # CDF
    # Compute the two CDFs
    cdf = torch.cumsum(f_gt, dim=0) / torch.sum(f_gt)
    emp_cdf = torch.cumsum(torch.ones_like(samples), dim=0) / num_samples

    plt.figure(figsize=(10, 10))
    plt.plot(x, cdf, label='Ground-truth')
    plt.plot(samples, emp_cdf, '--', label='Sample')
    plt.xlabel('$x$')
    plt.title('Generalized inverse Gaussian sampling check')
    plt.ylabel('Cumulative Density')
    plt.xlim([xmin, xmax])
    plt.ylim(bottom=0.)
    plt.legend()
    plt.tight_layout()
    plt.show()


def gig_benchmark_main():
    print()
    print(80 * '*')
    print('Benchmarking the GIG sampler for 32 x 48 x 36 x 36 tensors')
    print(80 * '*')

    # Benchmark Laplace distributions with parameter b from 10^(-3) to 10^3
    for b_lap in torch.logspace(-3, 3, 7):
        # Linspace responses in the range [-1., 1.]
        shape = (32, 48, 36, 36)
        numel = 32 * 48 * 36 * 36
        u = torch.linspace(-1., 1., numel, dtype=torch.float32, device='cuda').reshape(shape)

        # Construct the parameters of the gig distribution
        a = 1. / (b_lap ** 2) * torch.ones_like(u)
        b = (u ** 2)
        b = torch.maximum(b, 1e-6 * torch.ones_like(u))
        p = 0.5 * torch.ones_like(b)

        t_start = time.time()
        samples, iters = lse.gig_sampler(a, b, p)
        samples = samples.reshape(-1).cpu()
        t_stop = time.time()

        print()
        print(f'Laplace b:                      {b_lap:.3f}')
        print(f'Total time:                     {t_stop - t_start:.6f}')
        print(f'Iterations (min, mean, max):    ({torch.min(iters).item()}, {torch.mean(iters.to(torch.float32)).item():2.3f}, {torch.max(iters).item()})')
        print(f'Sample values (min, mean, max): ({torch.min(samples).item()}, {torch.mean(samples).item()}, {torch.max(samples).item()})')
    print()
    print('Done!')
    print(80 * '*')


if __name__ == '__main__':
    # CUDA entry point
    dtype = th.float32
    device = 'cuda'

    # Check the sampler implementation
    # gig_test_main()

    # Benchmark the sampler implementation
    gig_benchmark_main()
