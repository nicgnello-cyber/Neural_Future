import unittest
import torch
from neurosleep.model import TinyTransformer, encode, recycle_dormant
from neurosleep.tasks import make_data


class ModelTests(unittest.TestCase):
    def test_shape(self):
        model = TinyTransformer(width=32, depth=1, heads=4)
        self.assertEqual(tuple(model(encode(["m3,7=", "M2,5="])).shape), (2, 14))

    def test_recycle_resets_selected_outgoing_columns(self):
        torch.manual_seed(5)
        model = TinyTransformer(width=32, depth=1, heads=4)
        x = encode(["m3,7=", "M2,5="])
        model.eval()
        # Threshold deliberately high to force recycling for this invariant test.
        result = recycle_dormant(model, x, threshold=100, max_fraction=0.2)
        self.assertGreater(result["recycled"], 0)
        self.assertGreater(int((model.blocks[0].fc2.weight == 0).all(dim=0).sum()), 0)
        self.assertTrue(torch.isfinite(model(x)).all())

    def test_splits_disjoint(self):
        data = make_data(42)
        for task in ("old", "new"):
            seen = []
            for split in ("train", "val", "test"):
                x, y = data[task][split]
                self.assertEqual(len(x), len(y))
                seen += [tuple(item.tolist()) for item in x]
            self.assertEqual(len(seen), len(set(seen)))

if __name__ == "__main__":
    unittest.main()
