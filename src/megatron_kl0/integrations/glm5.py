"""GLM-5 / GLM-5.3-Flash upstream model and operator adapters."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable, NamedTuple


class LayerLayout(NamedTuple):
    """Per-layer attention and MLP routing topology for GLM-5.3-Flash graph decode."""

    is_kda: bool
    has_router: bool


class BodySegment(NamedTuple):
    """One static piecewise CUDA-graph body segment and its trailing dynamic boundary."""

    name: str
    ops: tuple[tuple[str, int], ...]
    followed_by: tuple[str, int] | None


def get_sparse_mla_module():
    from slime_plugins.models.glm5.ops import sparse_mla

    return sparse_mla


def get_glm5_attention_module():
    from slime_plugins.models.glm5_next import attention

    return attention


def get_glm5_layer_module():
    from slime_plugins.models.glm5_next import glm5_next

    return glm5_next


def get_glm5_ops_module():
    from slime_plugins.models.glm5_next import ops

    return ops


def get_pooled_indexer_topk():
    """Return the currently active ``pooled_indexer_topk`` callable on GLM-5 attention."""
    return get_glm5_attention_module().pooled_indexer_topk


def unwrap_gpt_model(model: Any) -> Any:
    """Unwrap DDP / wrapper containers down to the underlying Megatron GPTModel."""
    cur = model
    while True:
        if hasattr(cur, "module"):
            cur = cur.module
        elif hasattr(cur, "language_model"):
            cur = cur.language_model
        else:
            return cur


def graph_layout(layers: Sequence[Any], attention_module: Any) -> tuple[LayerLayout, ...]:
    """Validate an arbitrary N-layer GLM-5.3-Flash schedule before allocating CUDA graphs.

    Supports any non-empty layer sequence composed of ``KimiDeltaAttention`` or
    ``NopeDSAttention`` blocks paired with either dense MLPs or routed MoE layers
    (e.g. 4L, 8L, 12L, 16L, and full 45L GLM-5.3-Flash including KDA+MoE layers).
    Returns a tuple of ``LayerLayout(is_kda, has_router)`` entries.
    """
    if not layers:
        raise ValueError("GLM-5.3-Flash graph decode requires at least one layer")
    kda_cls = attention_module.KimiDeltaAttention
    dsa_cls = attention_module.NopeDSAttention
    layout: list[LayerLayout] = []
    for idx, layer in enumerate(layers):
        sa = getattr(layer, "self_attention", None)
        is_kda = isinstance(sa, kda_cls)
        is_dsa = isinstance(sa, dsa_cls)
        if is_kda == is_dsa:
            raise ValueError(
                f"Layer {idx} self_attention must be KimiDeltaAttention or NopeDSAttention, "
                f"got {type(sa).__name__}"
            )
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            raise ValueError(f"Layer {idx} is missing mlp")
        has_router = getattr(mlp, "router", None) is not None
        layout.append(LayerLayout(is_kda=is_kda, has_router=has_router))
    return tuple(layout)


def plan_piecewise_segments(
    layout: Sequence[LayerLayout | tuple[bool, bool]],
) -> tuple[BodySegment, ...]:
    """Partition an N-layer ``(is_kda, has_router)`` schedule into static body CUDA-graph segments.

    Dynamic boundaries are inserted at every attention core (``kda_core`` / ``dsa_attend``)
    and every routed MoE layer (``moe_mlp``). Dense MLP layers stay fused inside the static
    body segment between consecutive dynamic boundaries.
    """
    if not layout:
        raise ValueError("GLM-5.3-Flash graph decode requires at least one layer")
    segments: list[BodySegment] = []
    cur_ops: list[tuple[str, int]] = [("embed_expand", 0)]

    def _flush(boundary: tuple[str, int] | None) -> None:
        nonlocal cur_ops
        segments.append(
            BodySegment(
                name=f"seg_{len(segments)}",
                ops=tuple(cur_ops),
                followed_by=boundary,
            )
        )
        cur_ops = []

    for idx, entry in enumerate(layout):
        is_kda, has_router = bool(entry[0]), bool(entry[1])
        cur_ops.append(("attn_pre", idx))
        _flush(("kda_core" if is_kda else "dsa_attend", idx))

        cur_ops.append(("kda_post" if is_kda else "dsa_post", idx))
        if has_router:
            cur_ops.append(("moe_pre", idx))
            _flush(("moe_mlp", idx))
            cur_ops.append(("moe_post", idx))
        else:
            cur_ops.append(("dense_mlp", idx))

    cur_ops.append(("final_head", len(layout) - 1))
    _flush(None)
    return tuple(segments)


def iter_dsa_layers(model: Any) -> list[tuple[str, Any]]:
    """Return all ``(name, module)`` pairs matching ``NopeDSAttention``."""
    attention = get_glm5_attention_module()
    cls = attention.NopeDSAttention
    return [(k, m) for k, m in model.named_modules() if isinstance(m, cls)]


def iter_kda_layers(model: Any) -> list[tuple[str, Any]]:
    """Return all ``(name, module)`` pairs matching ``KimiDeltaAttention``."""
    attention = get_glm5_attention_module()
    cls = attention.KimiDeltaAttention
    return [(k, m) for k, m in model.named_modules() if isinstance(m, cls)]


def rebind_sparse_mla_bwd(
    new_kernel: Callable[..., Any],
    *,
    sparse_mla_module: Any = None,
) -> tuple[Any, Callable[[], None]]:
    """Install ``new_kernel`` on ``sparse_mla.sparse_mla_bwd`` while preserving any observer.

    Returns ``(original_kernel, restore_fn)``.
    """
    mod = sparse_mla_module if sparse_mla_module is not None else get_sparse_mla_module()
    existing_bwd = getattr(mod, "sparse_mla_bwd", None)
    unwrap = getattr(existing_bwd, "_megatron_kl0_unwrap", None)
    orig_kernel = unwrap() if callable(unwrap) else existing_bwd
    rebind = getattr(existing_bwd, "_megatron_kl0_rebind", None)
    if callable(rebind):
        rebind(new_kernel)
    else:
        mod.sparse_mla_bwd = new_kernel

    def _restore() -> None:
        cur = getattr(mod, "sparse_mla_bwd", None)
        cur_rebind = getattr(cur, "_megatron_kl0_rebind", None)
        if callable(cur_rebind):
            cur_rebind(orig_kernel)
        else:
            mod.sparse_mla_bwd = orig_kernel

    return orig_kernel, _restore


def attach_dsa_bwd_observer(ctx: Any, *, sparse_mla_module: Any = None):
    """Wrap active ``sparse_mla.sparse_mla_bwd`` to record call lengths in ``ctx.dsa_bwd_calls``.

    Idempotent: unwraps any previous observer installed by this helper so repeated calls or
    subsequent ``install_kl0()`` kernel replacements never lose observation or double-count.
    """
    mod = sparse_mla_module if sparse_mla_module is not None else get_sparse_mla_module()
    current = mod.sparse_mla_bwd
    unwrap = getattr(current, "_megatron_kl0_unwrap", None)
    if callable(unwrap):
        current = unwrap()

    ctx.dsa_bwd_kernel = current

    def _observe(q, *a, **kw):
        ctx.dsa_bwd_calls.append(q.shape[0])
        return ctx.dsa_bwd_kernel(q, *a, **kw)

    def _rebind(new_kernel):
        ctx.dsa_bwd_kernel = new_kernel
        return _observe

    _observe._megatron_kl0_observer_ctx = ctx
    _observe._megatron_kl0_rebind = _rebind
    _observe._megatron_kl0_unwrap = lambda: ctx.dsa_bwd_kernel

    mod.sparse_mla_bwd = _observe
    print("KERNEL", ctx.rank, current.__module__, getattr(current, "__name__", repr(current)), flush=True)
    return _observe
