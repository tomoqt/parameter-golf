"""
torch.compile-backed hyperbolic ops with custom autograd wrappers.

The exported callables preserve the model.py signatures and keep the compiled
backend isolated from model.py to avoid circular imports.
"""

import warnings

import torch

from hyperbolic_ops_autograd import (
    _expmap_backward,
    _logmap_backward,
    _mobius_backward,
    build_autograd_wrappers,
)

COMPILED_BACKEND_AVAILABLE = False
COMPILED_BACKEND_ERROR = None
_HYPERBOLIC_EPS = 1e-9
_ATANH_ARG_MAX = 0.9999


def _compile(fn, *, fullgraph):
    return torch.compile(fn, mode="default", fullgraph=fullgraph)


def _clamp_curvature(c):
    return torch.clamp(c, min=1e-4, max=1.0)


def _expand_per_head_curvature(c, batch_size, n_head):
    if not isinstance(c, torch.Tensor):
        return None
    if c.ndim == 1 and c.shape[0] == n_head:
        return c.view(1, 1, n_head, 1)
    if c.ndim == 2 and c.shape[0] == batch_size and c.shape[1] == n_head:
        return c.view(batch_size, 1, n_head, 1)
    return None


def _prepare_curvature(c, x, n_head=None, *, c_is_clamped=False):
    c_tensor = c if isinstance(c, torch.Tensor) else torch.as_tensor(c, device=x.device, dtype=x.dtype)
    c_used = c_tensor if c_is_clamped else _clamp_curvature(c_tensor)
    c_for_fast = None
    if n_head is not None:
        c_for_fast = _expand_per_head_curvature(c_used, x.shape[0], n_head)
    return c_used, c_for_fast


def _mobius_forward_impl(x, y, c, n_head=None, c_is_clamped=False):
    c_used, c_for_fast = _prepare_curvature(c, x, n_head=n_head, c_is_clamped=c_is_clamped)
    if c_for_fast is not None:
        B, T, C = x.shape
        hs = C // n_head
        x_r = x.view(B, T, n_head, hs)
        y_r = y.view(B, T, n_head, hs)
        x_ns = torch.sum(x_r * x_r, dim=-1, keepdim=True)
        y_ns = torch.sum(y_r * y_r, dim=-1, keepdim=True)
        ip = torch.sum(x_r * y_r, dim=-1, keepdim=True)
        num = (1.0 + 2.0 * c_for_fast * ip + c_for_fast * y_ns) * x_r + (1.0 - c_for_fast * x_ns) * y_r
        den = 1.0 + 2.0 * c_for_fast * ip + c_for_fast * c_for_fast * x_ns * y_ns
        out = num / (den + _HYPERBOLIC_EPS)
        return out.reshape(B, T, C), {
            'x_ns': x_ns,
            'y_ns': y_ns,
            'ip': ip,
            'num': num,
            'den': den,
            'c_used': c_for_fast,
            'per_head': True,
            'n_head': n_head,
            'hs': hs,
        }

    x_ns = torch.sum(x * x, dim=-1, keepdim=True)
    y_ns = torch.sum(y * y, dim=-1, keepdim=True)
    ip = torch.sum(x * y, dim=-1, keepdim=True)
    num = (1.0 + 2.0 * c_used * ip + c_used * y_ns) * x + (1.0 - c_used * x_ns) * y
    den = 1.0 + 2.0 * c_used * ip + c_used * c_used * x_ns * y_ns
    out = num / (den + _HYPERBOLIC_EPS)
    return out, {
        'x_ns': x_ns,
        'y_ns': y_ns,
        'ip': ip,
        'num': num,
        'den': den,
        'c_used': c_used,
        'per_head': False,
    }


def _expmap_forward_impl(x, v, c, n_head=None, c_is_clamped=False):
    c_used, c_for_fast = _prepare_curvature(c, x, n_head=n_head, c_is_clamped=c_is_clamped)
    if c_for_fast is not None:
        B, T, C = x.shape
        hs = C // n_head
        x_r = x.view(B, T, n_head, hs)
        v_r = v.view(B, T, n_head, hs)
        x_ns = torch.sum(x_r * x_r, dim=-1, keepdim=True)
        v_ns = torch.sum(v_r * v_r, dim=-1, keepdim=True)
        sf_x = 2.0 / (1.0 + c_for_fast * x_ns + _HYPERBOLIC_EPS)
        v_norm = torch.sqrt(v_ns + _HYPERBOLIC_EPS)
        sqrt_c = torch.sqrt(torch.abs(c_for_fast) + _HYPERBOLIC_EPS)
        tanh_arg = torch.sqrt(torch.abs(c_for_fast * sf_x * v_ns / 2.0) + _HYPERBOLIC_EPS)
        coeff = torch.tanh(tanh_arg) / (sqrt_c + _HYPERBOLIC_EPS)
        s = coeff / (v_norm + _HYPERBOLIC_EPS)
        z = s * v_r
        z_ns = torch.sum(z * z, dim=-1, keepdim=True)
        xz_ip = torch.sum(x_r * z, dim=-1, keepdim=True)
        num = (1.0 + 2.0 * c_for_fast * xz_ip + c_for_fast * z_ns) * x_r + (1.0 - c_for_fast * x_ns) * z
        den = 1.0 + 2.0 * c_for_fast * xz_ip + c_for_fast * c_for_fast * x_ns * z_ns
        out = num / (den + _HYPERBOLIC_EPS)
        return out.reshape(B, T, C), {
            'x_ns': x_ns,
            'v_ns': v_ns,
            'sf_x': sf_x,
            'v_norm': v_norm,
            'sqrt_c': sqrt_c,
            'tanh_arg': tanh_arg,
            'coeff': coeff,
            's': s,
            'z': z,
            'z_ns': z_ns,
            'xz_ip': xz_ip,
            'num': num,
            'den': den,
            'c_used': c_for_fast,
            'per_head': True,
            'n_head': n_head,
            'hs': hs,
        }

    x_ns = torch.sum(x * x, dim=-1, keepdim=True)
    v_ns = torch.sum(v * v, dim=-1, keepdim=True)
    sf_x = 2.0 / (1.0 + c_used * x_ns + _HYPERBOLIC_EPS)
    v_norm = torch.sqrt(v_ns + _HYPERBOLIC_EPS)
    sqrt_c = torch.sqrt(torch.abs(c_used) + _HYPERBOLIC_EPS)
    tanh_arg = torch.sqrt(torch.abs(c_used * sf_x * v_ns / 2.0) + _HYPERBOLIC_EPS)
    coeff = torch.tanh(tanh_arg) / (sqrt_c + _HYPERBOLIC_EPS)
    s = coeff / (v_norm + _HYPERBOLIC_EPS)
    z = s * v
    z_ns = torch.sum(z * z, dim=-1, keepdim=True)
    xz_ip = torch.sum(x * z, dim=-1, keepdim=True)
    num = (1.0 + 2.0 * c_used * xz_ip + c_used * z_ns) * x + (1.0 - c_used * x_ns) * z
    den = 1.0 + 2.0 * c_used * xz_ip + c_used * c_used * x_ns * z_ns
    out = num / (den + _HYPERBOLIC_EPS)
    return out, {
        'x_ns': x_ns,
        'v_ns': v_ns,
        'sf_x': sf_x,
        'v_norm': v_norm,
        'sqrt_c': sqrt_c,
        'tanh_arg': tanh_arg,
        'coeff': coeff,
        's': s,
        'z': z,
        'z_ns': z_ns,
        'xz_ip': xz_ip,
        'num': num,
        'den': den,
        'c_used': c_used,
        'per_head': False,
    }


def _logmap_forward_impl(x, u, c, n_head=None, c_is_clamped=False):
    c_used, c_for_fast = _prepare_curvature(c, x, n_head=n_head, c_is_clamped=c_is_clamped)
    if c_for_fast is not None:
        B, T, C = x.shape
        hs = C // n_head
        x_r = x.view(B, T, n_head, hs)
        u_r = u.view(B, T, n_head, hs)
        x_ns = torch.sum(x_r * x_r, dim=-1, keepdim=True)
        y_ns = torch.sum(u_r * u_r, dim=-1, keepdim=True)
        ip = -torch.sum(x_r * u_r, dim=-1, keepdim=True)
        num = (1.0 + 2.0 * c_for_fast * ip + c_for_fast * y_ns) * (-x_r) + (1.0 - c_for_fast * x_ns) * u_r
        den = 1.0 + 2.0 * c_for_fast * ip + c_for_fast * c_for_fast * x_ns * y_ns
        mob_out = num / (den + _HYPERBOLIC_EPS)
        mob_ns = torch.sum(mob_out * mob_out, dim=-1, keepdim=True)
        sf_x = 2.0 / (1.0 + c_for_fast * x_ns + _HYPERBOLIC_EPS)
        sqrt_c = torch.sqrt(torch.abs(c_for_fast) + _HYPERBOLIC_EPS)
        mob_norm = torch.sqrt(mob_ns + _HYPERBOLIC_EPS)
        arctanh_arg = torch.sqrt(torch.abs(c_for_fast * mob_ns) + _HYPERBOLIC_EPS)
        arctanh_arg = torch.clamp(arctanh_arg, max=_ATANH_ARG_MAX)
        t = 2.0 / (sf_x * sqrt_c + _HYPERBOLIC_EPS) * torch.atanh(arctanh_arg) / (mob_norm + _HYPERBOLIC_EPS)
        out = t * mob_out
        return out.reshape(B, T, C), {
            'x_ns': x_ns,
            'y_ns': y_ns,
            'ip': ip,
            'num': num,
            'den': den,
            'c_used': c_for_fast,
            'mob_ns': mob_ns,
            'mob': mob_out,
            'sf_x': sf_x,
            'sqrt_c': sqrt_c,
            'mob_norm': mob_norm,
            'arctanh_arg': arctanh_arg,
            't': t,
            'per_head': True,
            'n_head': n_head,
            'hs': hs,
        }

    x_ns = torch.sum(x * x, dim=-1, keepdim=True)
    y_ns = torch.sum(u * u, dim=-1, keepdim=True)
    ip = -torch.sum(x * u, dim=-1, keepdim=True)
    num = (1.0 + 2.0 * c_used * ip + c_used * y_ns) * (-x) + (1.0 - c_used * x_ns) * u
    den = 1.0 + 2.0 * c_used * ip + c_used * c_used * x_ns * y_ns
    mob_out = num / (den + _HYPERBOLIC_EPS)
    mob_ns = torch.sum(mob_out * mob_out, dim=-1, keepdim=True)
    sf_x = 2.0 / (1.0 + c_used * x_ns + _HYPERBOLIC_EPS)
    sqrt_c = torch.sqrt(torch.abs(c_used) + _HYPERBOLIC_EPS)
    mob_norm = torch.sqrt(mob_ns + _HYPERBOLIC_EPS)
    arctanh_arg = torch.sqrt(torch.abs(c_used * mob_ns) + _HYPERBOLIC_EPS)
    arctanh_arg = torch.clamp(arctanh_arg, max=_ATANH_ARG_MAX)
    t = 2.0 / (sf_x * sqrt_c + _HYPERBOLIC_EPS) * torch.atanh(arctanh_arg) / (mob_norm + _HYPERBOLIC_EPS)
    out = t * mob_out
    return out, {
        'x_ns': x_ns,
        'y_ns': y_ns,
        'ip': ip,
        'num': num,
        'den': den,
        'c_used': c_used,
        'mob_ns': mob_ns,
        'mob': mob_out,
        'sf_x': sf_x,
        'sqrt_c': sqrt_c,
        'mob_norm': mob_norm,
        'arctanh_arg': arctanh_arg,
        't': t,
        'per_head': False,
    }


try:
    _mobius_addition_compiled = _compile(_mobius_forward_impl, fullgraph=True)
    _expmap_compiled = _compile(_expmap_forward_impl, fullgraph=True)
    _logmap_compiled = _compile(_logmap_forward_impl, fullgraph=True)
    COMPILED_BACKEND_AVAILABLE = True
except Exception as exc:
    COMPILED_BACKEND_ERROR = exc
    warnings.warn(
        f"Failed to initialize torch.compile hyperbolic ops ({exc}); native ops will be used.",
        RuntimeWarning,
        stacklevel=2,
    )
    _mobius_addition_compiled = _mobius_forward_impl
    _expmap_compiled = _expmap_forward_impl
    _logmap_compiled = _logmap_forward_impl


_WRAPPERS = build_autograd_wrappers(
    forward_ops={
        'mobius_addition': _mobius_addition_compiled,
        'expmap': _expmap_compiled,
        'logmap': _logmap_compiled,
    },
    fallback_ops={
        'mobius_addition': _mobius_forward_impl,
        'expmap': _expmap_forward_impl,
        'logmap': _logmap_forward_impl,
    },
    backward_ops={
        'mobius_addition': _mobius_backward,
        'expmap': _expmap_backward,
        'logmap': _logmap_backward,
    },
)

mobius_addition = _WRAPPERS['mobius_addition']
expmap = _WRAPPERS['expmap']
logmap = _WRAPPERS['logmap']
mobius_addition_perhead = mobius_addition
expmap_perhead = expmap
logmap_perhead = logmap
