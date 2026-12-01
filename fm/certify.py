"""auto_LiRPA certification and PGD lower bounds for FM-1.

Region: B(x0, eps) = {x : ||x - x0||_inf <= eps} intersected with the input domain [lo, hi]
(UCI digits are min-max scaled to [0, 1]).

certify_delta  -> sound upper bound  delta(x0) >= sup_{x in B} ||f_T(x) - f_S(x)||_inf
certify_top1   -> True if, for every x in B, teacher and student both predict c = argmax f_T(x0)
pgd_delta      -> empirical lower bound on the same sup (a point actually reached in B)
pgd_disagree   -> searches for x in B where argmax f_T(x) != argmax f_S(x)
"""
import time

import torch

from fm.nets import DiffNet, JointNet, top1_spec


def _bounded(net, x0, device):
    from auto_LiRPA import BoundedModule
    return BoundedModule(net, torch.zeros_like(x0[:1]).to(device), device=device,
                         bound_opts={"verbosity": 0, "optimize_bound_args": {"iteration": 20, "lr_alpha": 0.1}})


def _region(x0, eps, lo, hi):
    from auto_LiRPA import BoundedTensor, PerturbationLpNorm
    xl = torch.clamp(x0 - eps, lo, hi)
    xu = torch.clamp(x0 + eps, lo, hi)
    return BoundedTensor(x0, PerturbationLpNorm(norm=float("inf"), x_L=xl, x_U=xu))


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def certify_delta(teacher, student, x0, eps, method="CROWN", lo=0.0, hi=1.0, device="cpu", alpha_iters=20):
    """-> dict(delta[B], lb[B,K], ub[B,K], time_s) for D = f_T - f_S on a batch of regions."""
    net = DiffNet(teacher, student).to(device).eval()
    x0 = x0.to(device)
    bm = _bounded(net, x0, device)
    if method.lower() == "alpha-crown":
        bm.set_bound_opts({"optimize_bound_args": {"iteration": alpha_iters, "lr_alpha": 0.1}})
    _sync(device)
    t = time.time()
    lb, ub = bm.compute_bounds(x=(_region(x0, eps, lo, hi),), method=method)
    _sync(device)
    dt = time.time() - t
    delta = torch.maximum(ub, -lb).max(dim=1).values
    return dict(delta=delta.detach().cpu(), lb=lb.detach().cpu(), ub=ub.detach().cpu(), time_s=dt)


def certify_top1(teacher, student, x0, c, eps, method="CROWN", lo=0.0, hi=1.0, device="cpu", alpha_iters=20):
    """-> dict(certified[B] bool, margin_lb[B] (min over the 2(K-1) spec rows), time_s)."""
    net = JointNet(teacher, student).to(device).eval()
    x0 = x0.to(device)
    K = teacher[-1].out_features
    C = top1_spec(c, K).to(device)
    bm = _bounded(net, x0, device)
    if method.lower() == "alpha-crown":
        bm.set_bound_opts({"optimize_bound_args": {"iteration": alpha_iters, "lr_alpha": 0.1}})
    _sync(device)
    t = time.time()
    lb, _ = bm.compute_bounds(x=(_region(x0, eps, lo, hi),), C=C, method=method, bound_upper=False)
    _sync(device)
    dt = time.time() - t
    m = lb.min(dim=1).values.detach().cpu()
    return dict(certified=(m > 0), margin_lb=m, time_s=dt)


def _project(x, x0, eps, lo, hi):
    return torch.max(torch.min(x, torch.clamp(x0 + eps, lo, hi)), torch.clamp(x0 - eps, lo, hi))


def pgd_delta(teacher, student, x0, eps, steps=100, restarts=3, lo=0.0, hi=1.0, seed=0, device="cpu"):
    """Max over 2K signed objectives +-D_i and random restarts. -> dict(delta_lb[B], x_star[B, d])."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    teacher, student = teacher.to(device).eval(), student.to(device).eval()
    x0 = x0.to(device)
    B, d = x0.shape
    K = teacher[-1].out_features
    sign = torch.cat([torch.eye(K), -torch.eye(K)]).to(device)  # (2K, K)
    best = torch.full((B,), -1.0, device=device)
    best_x = x0.clone()
    xc = x0[:, None, :].expand(B, 2 * K, d)
    alpha = 2.5 * eps / steps
    with torch.no_grad():  # the centre itself is a valid point
        best = (teacher(x0) - student(x0)).abs().max(1).values
    for r in range(restarts):
        noise = (torch.rand((B, 2 * K, d), generator=g) * 2 - 1).to(device) * eps
        x = _project(xc + (noise if r > 0 else 0 * noise), xc, eps, lo, hi).clone()
        for _ in range(steps):
            x.requires_grad_(True)
            D = teacher(x.reshape(-1, d)) - student(x.reshape(-1, d))
            obj = (D.reshape(B, 2 * K, K) * sign).sum(-1)
            grad, = torch.autograd.grad(obj.sum(), x)
            x = _project(x.detach() + alpha * grad.sign(), xc, eps, lo, hi)
        with torch.no_grad():
            val = (teacher(x.reshape(-1, d)) - student(x.reshape(-1, d))).abs().max(1).values.reshape(B, 2 * K)
            v, i = val.max(1)
            upd = v > best
            best = torch.where(upd, v, best)
            best_x[upd] = x[upd, i[upd]]
    return dict(delta_lb=best.cpu(), x_star=best_x.cpu())


def pgd_disagree(teacher, student, x0, c, eps, steps=100, restarts=2, lo=0.0, hi=1.0, seed=0, device="cpu"):
    """Tries to make one net leave class c while the other stays: objectives T_j - T_c and S_j - S_c.
    -> found[B] bool (a point in B where the Top-1 predictions differ was found)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    teacher, student = teacher.to(device).eval(), student.to(device).eval()
    x0, c = x0.to(device), c.to(device)
    B, d = x0.shape
    K = teacher[-1].out_features
    found = torch.zeros(B, dtype=torch.bool, device=device)
    with torch.no_grad():
        found |= teacher(x0).argmax(1) != student(x0).argmax(1)
    xc = x0[:, None, :].expand(B, 2 * K, d)
    j = torch.arange(K, device=device).repeat(2)  # objective o: (net o // K, class o % K)
    which = torch.arange(2 * K, device=device) // K
    alpha = 2.5 * eps / steps
    for r in range(restarts):
        noise = (torch.rand((B, 2 * K, d), generator=g) * 2 - 1).to(device) * eps
        x = _project(xc + (noise if r > 0 else 0 * noise), xc, eps, lo, hi).clone()
        for _ in range(steps):
            x.requires_grad_(True)
            xf = x.reshape(-1, d)
            T, S = teacher(xf).reshape(B, 2 * K, K), student(xf).reshape(B, 2 * K, K)
            out = torch.where(which[None, :, None] == 0, T, S)
            obj = out.gather(2, j[None, :, None].expand(B, 2 * K, 1)).squeeze(2) - \
                out.gather(2, c[:, None, None].expand(B, 2 * K, 1)).squeeze(2)
            grad, = torch.autograd.grad(obj.sum(), x)
            x = _project(x.detach() + alpha * grad.sign(), xc, eps, lo, hi)
        with torch.no_grad():
            xf = x.reshape(-1, d)
            dis = (teacher(xf).argmax(1) != student(xf).argmax(1)).reshape(B, 2 * K)
            found |= dis.any(1)
    return found.cpu()
