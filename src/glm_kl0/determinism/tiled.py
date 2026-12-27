"""Fixed 128-row tiles at module boundaries for sequence-length invariance."""
import torch


def split_forward(mod, tile: int = 128):
    original = mod.forward

    def tiled(x, *args, **kwargs):
        if x.numel() // x.shape[-1] <= tile:
            return original(x, *args, **kwargs)
        dim = 0 if x.size(0) > 1 else 1
        assert x.size(dim) % tile == 0
        chunks = [original(xi, *args, **kwargs) for xi in x.split(tile, dim)]
        if isinstance(chunks[0], tuple):
            assert all(y[1] is None for y in chunks)
            return torch.cat([y[0] for y in chunks], dim), None
        return torch.cat(chunks, dim)

    mod.forward = tiled


def install(model, mode: str, *, tile: int = 128):
    for k, v in model.named_modules():
        if mode == "attn" and ".self_attention." in k and isinstance(v, torch.nn.Linear):
            split_forward(v, tile=tile)
        if mode == "rest" and (
            (k.endswith(".mlp") and type(v).__name__ == "MLP") or k.endswith(".output_layer")
        ):
            split_forward(v, tile=tile)
        if mode == "mlp" and k.endswith(".mlp") and type(v).__name__ == "MLP":
            split_forward(v, tile=tile)
        if mode == "output" and k.endswith(".output_layer"):
            split_forward(v, tile=tile)
