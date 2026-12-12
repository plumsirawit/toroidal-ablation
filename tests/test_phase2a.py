"""Gate 0 checks for the invariant transformer and grouped protocol."""
import itertools
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from toroidal.phase2.a.data import TASKS, digest, labels, make_data, unrank
from toroidal.phase2.a.model import Transformer
from toroidal.phase2.a.study import CONFIG, configure_cpu, plan, read_json
from toroidal.phase2.a import train


def setUpModule():
    configure_cpu()


class DataTests(unittest.TestCase):
    def test_unrank(self):
        for size in (2, 5, 8):
            expected = list(itertools.combinations_with_replacement(range(size), 4))
            self.assertEqual(expected, [unrank(i, size) for i in range(len(expected))])

    def test_groups_coverage_and_oracle(self):
        for rank in (1, 2, 3):
            vocabulary, seed, splits = make_data(rank)
            self.assertEqual(seed, 240612)
            self.assertEqual(len(set(map(tuple, vocabulary))), 5 ** rank)
            expected_groups = (46, 12, 12) if rank == 1 else (10000, 2000, 2000)
            seen = set()
            for (name, (inputs, sums)), count in zip(splits.items(), expected_groups):
                groups = {tuple(sorted(row)) for row in inputs}
                self.assertEqual(len(groups), count)
                self.assertFalse(seen.intersection(groups))
                seen.update(groups)
                self.assertEqual(len(set(map(tuple, inputs))), len(inputs))
                independent_sums = vocabulary[inputs[:, 0]].copy()
                for column in inputs[:, 1:].T:
                    independent_sums += vocabulary[column]
                np.testing.assert_array_equal(independent_sums, sums)

                # Intrinsic torus addition in f coordinates followed by cosine heads.
                phases = (vocabulary[inputs] / 5).sum(axis=1)
                class_phases = np.arange(-2, 3) / 5
                logits = np.cos(2 * np.pi * (phases[..., None] - class_phases))
                np.testing.assert_array_equal(logits.argmax(axis=-1), labels(sums, 5))
                if name == "train":
                    for task_rank, classes in TASKS.values():
                        if task_rank == rank:
                            for column in labels(sums, classes).T:
                                self.assertEqual(set(column), set(range(classes)))

            _, _, repeated = make_data(rank)
            self.assertEqual([digest(*parts) for parts in splits.values()],
                             [digest(*parts) for parts in repeated.values()])

    def test_plan_and_parameter_matching(self):
        specs = plan(read_json(CONFIG))
        self.assertEqual(len({spec["id"] for spec in specs}), 448)
        self.assertEqual(sum(spec["tranche"] for spec in specs), 64)
        for spec in (spec for spec in specs if spec["seed"] == 2027):
            actual = train.new_model(spec)
            baseline = train.new_model(dict(spec, k=0, width=128))
            target = sum(p.numel() for p in baseline.parameters())
            slope = spec["depth"] * (2 * spec["d"] + spec["k"] + 1)
            candidates = [abs(spec["parameters"] + (w - spec["width"]) * slope - target)
                          for w in range(1, 129)]
            self.assertEqual(spec["width"], candidates.index(min(candidates)) + 1)
            self.assertEqual(spec["parameters"], sum(p.numel() for p in actual.parameters()))


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(1001)
        self.x = torch.randint(25, (8, 4), generator=rng)
        self.y = torch.randint(5, (8, 2), generator=rng)
        self.rng = rng

    def test_feature_accuracy_and_independent_token_lifts(self):
        for dtype, tolerance in ((torch.float64, 2e-11), (torch.float32, 3e-5)):
            model = Transformer(2, 5, 16, 4, 32, 2027).to(dtype)
            z = model.embed(self.x)
            noise = torch.zeros_like(z)
            noise[..., -4:] = torch.randint(-3, 4, noise[..., -4:].shape, generator=self.rng)
            angle = 2 * math.pi * z[..., -4:].double()
            expected = torch.stack((angle.cos(), angle.sin()), dim=-1).flatten(-2) / (2 * math.pi)
            torch.testing.assert_close(model.features(z)[..., -8:].double(), expected,
                                       atol=tolerance, rtol=0)
            outputs = []
            gradients = []
            for lift in (z, z + noise):
                encoded = model.encode(lift)
                logits = torch.stack([head(model.features(encoded[:, -1])) for head in model.heads], 1)
                loss = F.cross_entropy(logits.flatten(0, 1), self.y.flatten())
                gradients.append(torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True))
                outputs.append((encoded, logits, loss))
            for index, (left, right) in enumerate(zip(*outputs)):
                torch.testing.assert_close(left, right - noise if index == 0 else right,
                                           atol=tolerance, rtol=tolerance)
            for left, right in zip(*gradients):
                torch.testing.assert_close(left, right, atol=tolerance, rtol=tolerance)

    def test_shifted_adam_trajectory(self):
        config = read_json(CONFIG)
        for dtype, tolerance in ((torch.float64, 1e-9), (torch.float32, 2e-4)):
            reference, translated = (Transformer(2, 5, 16, 4, 32, 2027).to(dtype) for _ in range(2))
            shifts = {}
            with torch.no_grad():
                for name in ("token", "position"):
                    parameter = getattr(translated, name)
                    shift = torch.zeros_like(parameter)
                    shift[..., -4:] = torch.randint(-2, 3, shift[..., -4:].shape, generator=self.rng)
                    parameter.add_(shift)
                    shifts[name] = shift
            a, b = (train.optimizer_for(model, config) for model in (reference, translated))
            for step in range(16):
                x, y = self.x.roll(step, 0), self.y.roll(step, 0)
                loss_a = train.update(reference, a, x, y)
                loss_b = train.update(translated, b, x, y)
                self.assertLess(abs(loss_a - loss_b), tolerance)
                for (name, left), (_, right) in zip(reference.named_parameters(), translated.named_parameters()):
                    torch.testing.assert_close(left, right - shifts.get(name, 0), atol=tolerance, rtol=tolerance)
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(a.state[left][key], b.state[right][key],
                                                   atol=tolerance, rtol=tolerance)

    def test_euclidean_reference_and_masks(self):
        model = Transformer(2, 5, 16, 0, 32, 2027).double()
        with torch.no_grad():
            for block in model.blocks:
                block.qkv.bias[32:64].copy_(torch.linspace(-1, 1, 32, dtype=torch.float64))
        z = model.embed(self.x)
        for block in model.blocks:
            normalized = F.layer_norm(z, (16,))
            q, k, v = block.qkv(normalized).chunk(3, dim=-1)
            heads = []
            for query, key, value in zip(q.split(8, -1), k.split(8, -1), v.split(8, -1)):
                heads.append((query @ key.transpose(1, 2) / math.sqrt(8)).softmax(-1) @ value)
            z = z + block.output(torch.cat(heads, -1))
            z = z + block.contract(F.gelu(block.expand(F.layer_norm(z, (16,)))))
        expected = torch.stack([head(z[:, -1]) for head in model.heads], dim=1)
        torch.testing.assert_close(model(self.x), expected, atol=1e-11, rtol=1e-11)
        model(self.x).square().mean().backward()
        for block in model.blocks:
            self.assertEqual(block.qkv.bias.grad[32:64].count_nonzero().item(), 0)
        for k in (0, 4, 16):
            model = Transformer(2, 5, 16, k, 32, 2027)
            mask = torch.ones_like(self.x, dtype=torch.bool)
            mask[:, 1] = False
            altered = self.x.clone()
            altered[:, 1] = (altered[:, 1] + 1) % 25
            self.assertEqual(model(self.x).shape, (8, 2, 5))
            torch.testing.assert_close(model(self.x, mask), model(altered, mask), atol=0, rtol=0)
            mask[:] = False
            self.assertTrue(model(self.x, mask).isfinite().all().item())
        torch.testing.assert_close(Transformer(2, 5, 16, 4, 32, 2027).token,
                                   Transformer(2, 5, 16, 0, 32, 2027).token, atol=0, rtol=0)

    def test_atomic_checkpoint_replay_and_train_val_only(self):
        config = read_json(CONFIG)
        config.update(updates=8, checkpoints=[0, 3, 8], evaluation_interval=1, batch_size=11)
        spec = next(run for run in plan(config) if run["task"] == "A-mod-2" and run["k"] == 2)
        task_hashes = {name: {"hash": name} for name in ("train", "validation")}
        manifest = dict(config=config, data={"tasks": {spec["task"]: task_hashes}}, source={}, backend={})
        x, y = self.x, self.y
        actual_update = train.update
        counter = itertools.count()

        def interrupt(*args):
            if next(counter) == 3:
                raise RuntimeError("simulated interruption")
            return actual_update(*args)

        with tempfile.TemporaryDirectory() as temp:
            clean, resumed = Path(temp) / "clean", Path(temp) / "resumed"
            with patch.object(train, "load_data", return_value=(x, y)) as load:
                train.fit(clean, manifest, "manifest", spec)
                with patch.object(train, "update", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        train.fit(resumed, manifest, "manifest", spec)
                train.fit(resumed, manifest, "manifest", spec)
                self.assertEqual({call.args[2] for call in load.call_args_list}, {"train", "validation"})
            paths = [path / "runs" / spec["id"] / "step-000008.pt" for path in (clean, resumed)]
            a, b = [torch.load(path, weights_only=True) for path in paths]
            for key in a["model"]:
                torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
            for key, state in a["optimizer"]["state"].items():
                for field, value in state.items():
                    torch.testing.assert_close(value, b["optimizer"]["state"][key][field], atol=0, rtol=0)
            for field in ("generator", "order"):
                torch.testing.assert_close(a["sampler"][field], b["sampler"][field], atol=0, rtol=0)
            self.assertEqual(a["sampler"]["cursor"], b["sampler"]["cursor"])
            self.assertEqual(a["best_step"], b["best_step"])


if __name__ == "__main__":
    unittest.main()
