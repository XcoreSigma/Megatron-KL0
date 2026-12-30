"""CPU tests for MoE deterministic Pack/Unpack row mapping and gradient round-trip."""
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is not installed in this environment")
class TestFixedMoEPadding(unittest.TestCase):
    def test_pack_unpack_roundtrip_and_grad(self):
        from megatron_kl0.determinism.fixed_moe import Pack, Unpack, build_pack_indices, compute_padded_sizes

        for counts in ([0, 1, 127, 128, 129, 0, 255, 256, 257, 2048, 2174], [0, 0], [1, 0, 2]):
            sizes = compute_padded_sizes(counts, "floor", capacity=2048)
            ix = build_pack_indices(counts, sizes, device=torch.device("cpu"))
            expected = torch.tensor(
                [j + sum(sizes[:i]) for i, v in enumerate(counts) for j in range(v)],
                dtype=torch.long,
            )
            self.assertTrue(torch.equal(ix, expected))
            for shape in [(sum(counts),), (sum(counts), 8)]:
                x = torch.randn(shape, requires_grad=True)
                padded = Pack.apply(x, ix, sum(sizes))
                padded.retain_grad()
                self.assertTrue(torch.equal(padded[ix], x))
                mask = torch.ones(sum(sizes), dtype=torch.bool)
                mask[ix] = False
                self.assertEqual(int(padded[mask].count_nonzero()), 0)
                y = Unpack.apply(padded, ix)
                delta = torch.randn_like(y)
                y.backward(delta)
                self.assertTrue(torch.equal(x, y))
                self.assertTrue(torch.equal(delta, x.grad))
                self.assertEqual(int(padded.grad[mask].count_nonzero()), 0)

    def test_dynamic_modes_allow_high_ep_counts_while_fixed_modes_enforce_capacity(self):
        from megatron_kl0.determinism.fixed_moe import compute_padded_sizes

        counts = [0, 1, 2174, 4096]
        self.assertEqual(compute_padded_sizes(counts, "active", capacity=2048), [0, 128, 2176, 4096])
        self.assertEqual(compute_padded_sizes(counts, "floor", capacity=2048), [0, 256, 2176, 4096])
        self.assertEqual(compute_padded_sizes(counts, "bucket", capacity=2048), [128, 128, 2176, 4096])
        self.assertEqual(compute_padded_sizes(counts, "native", capacity=2048), counts)
        for fixed_mode in ("fixed", "cap512"):
            with self.assertRaises(AssertionError):
                compute_padded_sizes(counts, fixed_mode, capacity=2048)


if __name__ == "__main__":
    unittest.main()
