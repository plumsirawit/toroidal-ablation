import tempfile
import unittest
from pathlib import Path

import torch

from toroidal.data import TASKS, examples, make_split, split_digest
from toroidal.model import AdditionNet, parameters, periodic_features
from toroidal.run import hardware, plan_runs, set_runtime, train_one


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_runtime(torch.device("cpu"))

    def test_quotient_and_gradients(self):
        for k in (0, 2, 8):
            with self.subTest(k=k):
                model = AdditionNet(8, k, 12, 3, 7, seed=19).double()
                random = torch.Generator().manual_seed(42)
                z = torch.randn(5, 8, generator=random, dtype=torch.float64)
                shift = torch.zeros_like(z)
                if k:
                    shift[:, -k:] = torch.randint(-11, 12, (5, k), generator=random)
                z.requires_grad_()
                shifted = (z.detach() + shift).requires_grad_()
                logits = model.from_latent(z)
                shifted_logits = model.from_latent(shifted)
                torch.testing.assert_close(logits, shifted_logits, rtol=1e-10, atol=1e-10)
                grads = torch.autograd.grad(logits.square().sum(), (z, *model.blocks.parameters(),
                                                                   *model.decoder.parameters()))
                other = torch.autograd.grad(shifted_logits.square().sum(),
                                            (shifted, *model.blocks.parameters(),
                                             *model.decoder.parameters()))
                for first, second in zip(grads, other, strict=True):
                    self.assertTrue(torch.isfinite(first).all().item())
                    torch.testing.assert_close(first, second, rtol=1e-10, atol=1e-10)
                for block in model.blocks:
                    torch.testing.assert_close(block(shifted), block(z) + shift,
                                               rtol=1e-10, atol=1e-10)
                self.assertEqual(periodic_features(z, k).shape, (5, 8 + k))
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 parameters(8, k, 12, 3, 7))
                if not k:
                    self.assertIs(periodic_features(z, 0), z)

    def test_split_is_reproducible_complete_and_disjoint(self):
        split = make_split(61297)
        self.assertEqual(split, make_split(61297))
        self.assertNotEqual(split_digest(split), split_digest(make_split(61298)))
        self.assertEqual(sorted(sum(split.values(), [])), list(range(97 * 97)))
        for ids in split.values():
            self.assertEqual(set(ids), {(idx % 97) * 97 + idx // 97 for idx in ids})
        for task, classes in TASKS.items():
            _, labels = examples(split["train"], task, torch.device("cpu"))
            self.assertEqual(set(labels.tolist()), set(range(classes)))

    def test_short_training_is_reproducible(self):
        config = {
            "d": 8, "depth": 1, "base_width": 12, "batch_size": 32,
            "tasks": ["modular"], "seeds": [19], "learning_rate": 0.003,
            "weight_decay": 0.01, "budget_flops": 500000, "log_every": 1,
            "save_checkpoints": True,
        }
        device = torch.device("cpu")
        spec, = plan_runs(config, [8])
        self.assertGreater(spec["steps"], 0)
        split = make_split(61297)
        with tempfile.TemporaryDirectory() as temporary:
            states = []
            for index in range(2):
                root = Path(temporary) / str(index)
                for folder in ("checkpoints", "logs", "runs"):
                    (root / folder).mkdir(parents=True)
                name = train_one((spec, config, split, "cpu", root, hardware(device)))
                states.append(torch.load(root / "checkpoints" / (name + ".pt"), weights_only=True))
            self.assertEqual(states[0].keys(), states[1].keys())
            for key in states[0]:
                self.assertTrue(torch.equal(states[0][key], states[1][key]))
