"""Regression tests for padded batches in the OSNN model. Requires torch; skipped without it."""
import unittest

try:
    import torch

    from osnn.config import OSNNConfig
    from osnn.model import OSNNSecurityModel
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "requires torch")
class PaddedBatchTests(unittest.TestCase):
    def _model(self):
        cfg = OSNNConfig(vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
                         n_heads=4, ff_multiplier=2, chunk_tokens=8, max_context_tokens=64,
                         num_labels=6, dropout=0.0)
        return OSNNSecurityModel(cfg).eval()

    def test_padding_only_chunks_stay_finite(self):
        torch.manual_seed(0)
        model = self._model()
        ids = torch.zeros((2, 24), dtype=torch.long)
        ids[0] = torch.randint(1, 128, (24,))
        ids[1, :3] = torch.randint(1, 128, (3,))
        mask = torch.zeros_like(ids)
        mask[0] = 1
        mask[1, :3] = 1
        with torch.no_grad():
            out = model(ids, mask)
        self.assertTrue(torch.isfinite(out["logits"]).all())
        self.assertTrue(torch.isfinite(out["chunk_logits"]).all())

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self._model()(torch.zeros((1, 0), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
