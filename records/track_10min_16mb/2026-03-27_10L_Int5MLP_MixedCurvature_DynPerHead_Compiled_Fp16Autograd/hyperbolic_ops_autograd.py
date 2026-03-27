"""
Custom autograd wrappers for hyperbolic ops.

The wrappers let us keep the forward backend swappable while attacking backward
overhead by recomputing the op inside a single autograd node. This keeps the
public signatures aligned with model.py and avoids importing model.py here.
"""

import os
import warnings
from typing import Callable, Optional

import torch

_SIMPLIFICATION_MODE = os.environ.get('HYPERBOLIC_OP_SIMPLIFICATION', 'off').lower()
if _SIMPLIFICATION_MODE not in {'off', 'safe_linear'}:
    warnings.warn(
        f"Unknown HYPERBOLIC_OP_SIMPLIFICATION='{_SIMPLIFICATION_MODE}', falling back to 'off'.",
        RuntimeWarning,
        stacklevel=2,
    )
    _SIMPLIFICATION_MODE = 'off'

try:
    _SIMPLIFICATION_TOL = float(os.environ.get('HYPERBOLIC_OP_SIMPLIFICATION_TOL', '1e-3'))
except ValueError:
    warnings.warn(
        "Invalid HYPERBOLIC_OP_SIMPLIFICATION_TOL; falling back to 1e-3.",
        RuntimeWarning,
        stacklevel=2,
    )
    _SIMPLIFICATION_TOL = 1e-3


def _abs_max(value) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return 0.0
        finite_mask = torch.isfinite(value)
        if not finite_mask.any():
            return float('inf')
        return float(value.detach()[finite_mask].abs().max().item())
    return abs(float(value))


def _safe_linear_guard(*values) -> bool:
    if _SIMPLIFICATION_MODE != 'safe_linear':
        return False
    return all(_abs_max(value) <= _SIMPLIFICATION_TOL for value in values if value is not None)


def _safe_linear_mobius(x, y, c, n_head=None):
    return x + y


def _reduce_like(grad, ref):
    if not isinstance(grad, torch.Tensor):
        return grad
    if not isinstance(ref, torch.Tensor):
        return grad
    if grad.shape == ref.shape:
        return grad
    while grad.ndim > ref.ndim:
        grad = grad.sum(dim=0)
    for dim, size in enumerate(ref.shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad.reshape(ref.shape)


def _clamp_mask(c):
    if not isinstance(c, torch.Tensor):
        return None
    return ((c > 1e-4) & (c < 1.0)).to(c.dtype)


def _scalar_mobius_vjp(
    grad_out,
    x,
    y,
    c_used,
    x_ns,
    y_ns,
    ip,
    num,
    den,
    *,
    need_x=True,
    need_y=True,
    need_c=True,
):
    den_eps = den + 1e-9
    a = grad_out / den_eps
    gx = torch.sum(a * x, dim=-1, keepdim=True)
    gy = torch.sum(a * y, dim=-1, keepdim=True)
    t = torch.sum(grad_out * num, dim=-1, keepdim=True) / (den_eps * den_eps)

    alpha = 1.0 + 2.0 * c_used * ip + c_used * y_ns
    beta = 1.0 - c_used * x_ns

    grad_x = None
    if need_x:
        grad_x = alpha * a + 2.0 * c_used * (gx - gy - c_used * y_ns * t) * x - 2.0 * c_used * t * y

    grad_y = None
    if need_y:
        grad_y = beta * a + 2.0 * c_used * (gx - c_used * x_ns * t) * y - 2.0 * c_used * t * x

    grad_c = None
    if need_c:
        grad_c = gx * (2.0 * ip + y_ns) + gy * (-x_ns) - t * (2.0 * ip + 2.0 * c_used * x_ns * y_ns)
    return grad_x, grad_y, grad_c


def _expmap_scalar_multiplier_and_grads(
    x_ns,
    v_ns,
    c_used,
    sf_x,
    v_norm,
    sqrt_c,
    tanh_arg,
    coeff,
    *,
    need_dx=False,
    need_dv=False,
    need_dc=False,
):
    eps = 1e-9
    denom_x = 1.0 + c_used * x_ns + eps
    tanh_val = coeff * (sqrt_c + eps)
    dcoeff_dr = (1.0 - tanh_val * tanh_val) / (sqrt_c + eps)
    dr_dq = 0.5 / (tanh_arg + eps)
    dsf_dxns = -2.0 * c_used / (denom_x * denom_x)
    ds_dcoeff = 1.0 / (v_norm + eps)
    dvnorm_dvns = 0.5 / (v_norm + eps)
    ds_dxns = None
    if need_dx or need_dc:
        dsf_dc = -2.0 * x_ns / (denom_x * denom_x)
    if need_dx:
        dq_dxns = 0.5 * c_used * v_ns * dsf_dxns
        dcoeff_dxns = dcoeff_dr * dr_dq * dq_dxns
        ds_dxns = ds_dcoeff * dcoeff_dxns
    ds_dvns = None
    if need_dv:
        dq_dvns = 0.5 * c_used * sf_x
        dcoeff_dvns = dcoeff_dr * dr_dq * dq_dvns
        ds_dvns = ds_dcoeff * dcoeff_dvns - coeff * dvnorm_dvns / ((v_norm + eps) * (v_norm + eps))
    ds_dc = None
    if need_dc:
        dq_dc = 0.5 * sf_x * v_ns + 0.5 * c_used * v_ns * dsf_dc
        dcoeff_dc = dcoeff_dr * dr_dq * dq_dc - tanh_val / ((sqrt_c + eps) * (sqrt_c + eps)) * (0.5 / (sqrt_c + eps))
        ds_dc = ds_dcoeff * dcoeff_dc
    return ds_dxns, ds_dvns, ds_dc


def _logmap_scalar_multiplier_and_grads(
    x_ns,
    mob_ns,
    c_used,
    sf_x,
    sqrt_c,
    mob_norm,
    arctanh_arg,
    t,
    *,
    need_dx=False,
    need_dmob=False,
    need_dc=False,
):
    eps = 1e-9
    denom_x = 1.0 + c_used * x_ns + eps
    denom_t = sf_x * sqrt_c + eps
    atanh_mask = (arctanh_arg < 0.9999).to(arctanh_arg.dtype)
    atanh_val = torch.atanh(arctanh_arg)
    d_atanh_du = atanh_mask / (1.0 - arctanh_arg * arctanh_arg + eps)
    du_dq = 0.5 / (arctanh_arg + eps)
    dsf_dxns = -2.0 * c_used / (denom_x * denom_x)
    inv_mob_norm = 1.0 / (mob_norm + eps)
    dt_dxns = None
    if need_dx or need_dc:
        dsf_dc = -2.0 * x_ns / (denom_x * denom_x)
        ddenom_dxns = sqrt_c * dsf_dxns
        dA_dxns = -2.0 * ddenom_dxns / (denom_t * denom_t)
        dt_dxns = dA_dxns * atanh_val * inv_mob_norm
    dt_dmobns = None
    if need_dmob:
        dB_dmobns = (d_atanh_du * du_dq * c_used) * inv_mob_norm - atanh_val * inv_mob_norm * inv_mob_norm * (0.5 / (mob_norm + eps))
        dt_dmobns = (2.0 / denom_t) * dB_dmobns
    dt_dc = None
    if need_dc:
        ddenom_dc = sqrt_c * dsf_dc + sf_x * (0.5 / (sqrt_c + eps))
        dA_dc = -2.0 * ddenom_dc / (denom_t * denom_t)
        dB_dc = (d_atanh_du * du_dq * mob_ns) * inv_mob_norm
        dt_dc = dA_dc * atanh_val * inv_mob_norm + (2.0 / denom_t) * dB_dc
    return dt_dxns, dt_dmobns, dt_dc


def _reduce_per_head_like(grad, ref, cache):
    if not isinstance(grad, torch.Tensor) or not isinstance(ref, torch.Tensor):
        return grad
    if not cache.get('per_head', False):
        return _reduce_like(grad, ref)
    if ref.ndim == 1:
        if grad.ndim == 4:
            grad = grad.sum(dim=(0, 1, 3))
        elif grad.ndim == 3:
            grad = grad.sum(dim=(0, 1))
        return grad.reshape(ref.shape)
    if ref.ndim == 2:
        if grad.ndim == 4:
            grad = grad.sum(dim=1).sum(dim=-1, keepdim=True)
        elif grad.ndim == 3:
            grad = grad.sum(dim=1, keepdim=True)
        return grad.reshape(ref.shape)
    return _reduce_like(grad, ref)


def _mobius_backward(ctx, grad_out):
    x = ctx.x
    y = ctx.y
    c = ctx.c
    cache = ctx.cache
    if cache.get('per_head', False):
        n_head = cache['n_head']
        hs = cache['hs']
        B, T, C = x.shape
        x = x.view(B, T, n_head, hs)
        y = y.view(B, T, n_head, hs)
        grad_out = grad_out.view(B, T, n_head, hs)
    x_ns = cache['x_ns']
    y_ns = cache['y_ns']
    ip = cache['ip']
    num = cache['num']
    den = cache['den']
    c_used = cache['c_used']

    grad_x, grad_y, grad_c = _scalar_mobius_vjp(
        grad_out,
        x,
        y,
        c_used,
        x_ns,
        y_ns,
        ip,
        num,
        den,
        need_x=ctx.need_x,
        need_y=ctx.need_y,
        need_c=ctx.need_c,
    )
    if cache.get('per_head', False):
        B, T, C = ctx.x.shape
        if grad_x is not None:
            grad_x = grad_x.reshape(B, T, C)
        if grad_y is not None:
            grad_y = grad_y.reshape(B, T, C)
    if grad_c is not None:
        if cache.get('per_head', False):
            grad_c = grad_c / float(cache['n_head'])
        grad_c = _reduce_per_head_like(grad_c, c, cache)
        mask = _clamp_mask(c)
        if mask is not None:
            grad_c = grad_c * mask

    return (
        grad_x,
        grad_y,
        grad_c,
    )


def _expmap_backward(ctx, grad_out):
    x = ctx.x
    v = ctx.y
    c = ctx.c
    cache = ctx.cache
    if cache.get('per_head', False):
        n_head = cache['n_head']
        hs = cache['hs']
        B, T, C = x.shape
        x = x.view(B, T, n_head, hs)
        v = v.view(B, T, n_head, hs)
        grad_out = grad_out.view(B, T, n_head, hs)

    x_ns = cache['x_ns']
    v_ns = cache['v_ns']
    z = cache['z']
    z_ns = cache['z_ns']
    xz_ip = cache['xz_ip']
    num = cache['num']
    den = cache['den']
    c_used = cache['c_used']
    s = cache['s']

    grad_x_m, grad_z, grad_c_m = _scalar_mobius_vjp(
        grad_out,
        x,
        z,
        c_used,
        x_ns,
        z_ns,
        xz_ip,
        num,
        den,
        need_x=ctx.need_x,
        need_y=ctx.need_y,
        need_c=ctx.need_c,
    )
    grad_v = s * grad_z if ctx.need_y else None
    grad_s = torch.sum(grad_z * v, dim=-1, keepdim=True) if (ctx.need_x or ctx.need_y or ctx.need_c) else None
    ds_dxns, ds_dvns, ds_dc = _expmap_scalar_multiplier_and_grads(
        x_ns,
        v_ns,
        c_used,
        cache['sf_x'],
        cache['v_norm'],
        cache['sqrt_c'],
        cache['tanh_arg'],
        cache['coeff'],
        need_dx=ctx.need_x,
        need_dv=ctx.need_y,
        need_dc=ctx.need_c,
    )

    grad_x = grad_x_m
    if grad_x is not None and ds_dxns is not None:
        grad_x = grad_x + ds_dxns * 2.0 * x * grad_s
    grad_y = grad_v
    if grad_y is not None and ds_dvns is not None:
        grad_y = grad_y + ds_dvns * 2.0 * v * grad_s
    if cache.get('per_head', False):
        B, T, C = ctx.x.shape
        if grad_x is not None:
            grad_x = grad_x.reshape(B, T, C)
        if grad_y is not None:
            grad_y = grad_y.reshape(B, T, C)

    grad_c = None
    if grad_c_m is not None:
        grad_c = grad_c_m
        if ds_dc is not None:
            grad_c = grad_c + ds_dc * grad_s
        if cache.get('per_head', False):
            grad_c = grad_c / float(cache['n_head'])
        grad_c = _reduce_per_head_like(grad_c, c, cache)
        mask = _clamp_mask(c)
        if mask is not None:
            grad_c = grad_c * mask

    return (
        grad_x,
        grad_y,
        grad_c,
    )


def _logmap_backward(ctx, grad_out):
    x = ctx.x
    u = ctx.y
    c = ctx.c
    cache = ctx.cache
    if cache.get('per_head', False):
        n_head = cache['n_head']
        hs = cache['hs']
        B, T, C = x.shape
        x = x.view(B, T, n_head, hs)
        u = u.view(B, T, n_head, hs)
        grad_out = grad_out.view(B, T, n_head, hs)

    x_ns = cache['x_ns']
    mob_ns = cache['mob_ns']
    mob = cache['mob']
    num = cache['num']
    den = cache['den']
    c_used = cache['c_used']
    t = cache['t']
    grad_t = torch.sum(grad_out * mob, dim=-1, keepdim=True)
    dt_dxns, dt_dmobns, dt_dc = _logmap_scalar_multiplier_and_grads(
        x_ns,
        mob_ns,
        c_used,
        cache['sf_x'],
        cache['sqrt_c'],
        cache['mob_norm'],
        cache['arctanh_arg'],
        t,
        need_dx=ctx.need_x,
        need_dmob=ctx.need_y,
        need_dc=ctx.need_c,
    )

    grad_mob_direct = t * grad_out
    if dt_dmobns is not None:
        grad_mob_direct = grad_mob_direct + dt_dmobns * 2.0 * mob * grad_t

    # Mobius add is applied to (-x, u), so grad wrt x gets a sign flip.
    mob_grad_x, mob_grad_u, grad_c_m = _scalar_mobius_vjp(
        grad_mob_direct,
        -x,
        u,
        c_used,
        x_ns,
        cache['y_ns'],
        cache['ip'],
        num,
        den,
        need_x=ctx.need_x,
        need_y=ctx.need_y,
        need_c=ctx.need_c,
    )
    grad_x = -mob_grad_x if mob_grad_x is not None else None
    grad_y = mob_grad_u

    if grad_x is not None and dt_dxns is not None:
        grad_x = grad_x + dt_dxns * 2.0 * x * grad_t
    if cache.get('per_head', False):
        B, T, C = ctx.x.shape
        if grad_x is not None:
            grad_x = grad_x.reshape(B, T, C)
        if grad_y is not None:
            grad_y = grad_y.reshape(B, T, C)

    grad_c = None
    if grad_c_m is not None:
        grad_c = grad_c_m
        if dt_dc is not None:
            grad_c = grad_c + dt_dc * grad_t
        if cache.get('per_head', False):
            grad_c = grad_c / float(cache['n_head'])
        grad_c = _reduce_per_head_like(grad_c, c, cache)
        mask = _clamp_mask(c)
        if mask is not None:
            grad_c = grad_c * mask

    return (
        grad_x,
        grad_y,
        grad_c,
    )


def _build_wrapper(
    name: str,
    forward_impl: Callable,
    fallback_impl: Callable,
    simplified_impl: Optional[Callable],
    guard_fn: Callable,
    backward_impl: Callable,
):
    class _Op(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, y, c, n_head, c_requires_grad, c_is_clamped):
            ctx.n_head = None if n_head is None or int(n_head) < 0 else int(n_head)
            ctx.need_x = bool(getattr(x, 'requires_grad', False))
            ctx.need_y = bool(getattr(y, 'requires_grad', False))
            ctx.need_c = bool(c_requires_grad)
            ctx.x = x
            ctx.y = y
            ctx.c = c
            out, cache = forward_impl(x, y, c, ctx.n_head, bool(c_is_clamped))
            ctx.cache = cache
            return out

        @staticmethod
        def backward(ctx, grad_out):
            grad_x, grad_y, grad_c = backward_impl(ctx, grad_out)
            return grad_x, grad_y, grad_c, None, None, None

    def wrapper(x, y, c, n_head=None, debug_state=None, stage_prefix=None, c_is_clamped=False):
        if debug_state is not None or stage_prefix is not None:
            out, _ = fallback_impl(x, y, c, n_head, c_is_clamped=c_is_clamped)
            return out

        if simplified_impl is not None and guard_fn(x, y, c, n_head):
            return simplified_impl(x, y, c, n_head)

        if not (
            bool(getattr(x, 'requires_grad', False))
            or bool(getattr(y, 'requires_grad', False))
            or bool(isinstance(c, torch.Tensor) and c.requires_grad)
        ):
            out, _ = fallback_impl(x, y, c, n_head, c_is_clamped=c_is_clamped)
            return out

        c_requires_grad = bool(isinstance(c, torch.Tensor) and c.requires_grad)
        c_tensor = c if isinstance(c, torch.Tensor) else torch.as_tensor(c, device=x.device, dtype=x.dtype)
        return _Op.apply(
            x,
            y,
            c_tensor,
            -1 if n_head is None else int(n_head),
            int(c_requires_grad),
            int(bool(c_is_clamped)),
        )

    return wrapper


def build_autograd_wrappers(
    *,
    forward_ops: dict,
    fallback_ops: dict,
    backward_ops: dict,
):
    return {
        'mobius_addition': _build_wrapper(
            'mobius_addition',
            forward_ops['mobius_addition'],
            fallback_ops['mobius_addition'],
            _safe_linear_mobius if _SIMPLIFICATION_MODE == 'safe_linear' else None,
            lambda x, y, c, n_head: _safe_linear_guard(x, y, c),
            backward_ops['mobius_addition'],
        ),
        'expmap': _build_wrapper(
            'expmap',
            forward_ops['expmap'],
            fallback_ops['expmap'],
            None,
            lambda x, y, c, n_head: False,
            backward_ops['expmap'],
        ),
        'logmap': _build_wrapper(
            'logmap',
            forward_ops['logmap'],
            fallback_ops['logmap'],
            None,
            lambda x, y, c, n_head: False,
            backward_ops['logmap'],
        ),
    }
