import torch
from logsumexpv2_cuda_ext import act
from torch.autograd.function import once_differentiable

__all__ = ['activation']


class LogSumExpPotAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, mus, sigmas):
        ctx.save_for_backward(x, weights, mus, sigmas)
        f, f_prime, max_exp = act.lse_forward(x, weights, mus, sigmas)
        ctx.max_exp = max_exp
        return f, f_prime

    @once_differentiable
    @staticmethod
    def backward(ctx, grad_out, grad_out_prime):
        x, weights, mus, sigmas = ctx.saved_tensors
        grad_x, grad_weights, grad_mus, grad_sigmas = act.lse_backward(
            x,
            weights,
            grad_out,
            grad_out_prime,
            mus,
            sigmas,
            ctx.max_exp,
        )
        return grad_x, grad_weights, grad_mus, grad_sigmas


def pot_act(
        x: torch.Tensor,
        weights: torch.Tensor,
        mus: torch.Tensor,
        sigmas: torch.Tensor,
) -> list[torch.Tensor]:
    return LogSumExpPotAct.apply(x, weights, mus, sigmas)


def categorical_sampler(x, weights, mus, sigmas):
    return act.categorical_sampler(x, weights, mus, sigmas)

def gig_sampler(a, b, p):
    # Basic sanity checks
    assert torch.all(a > 0).item()
    assert torch.all(b > 0).item()
    assert torch.all(p > 0).item()

    assert a.shape == b.shape == p.shape
    assert a.dtype == b.dtype == p.dtype

    return act.gig_sampler(a, b, p)
