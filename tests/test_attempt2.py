"""Algebra, optimization trajectory, precision, and run-policy checks."""

import copy
import gzip
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from toroidal.attempt2.metrics import evaluate, validation_improves
from toroidal.attempt2.protocol import (DEFAULT_CONFIG, batch_digest, batch_indices, build_model,
                                        config_split, diagnostic_split, plan, read_json, specification,
                                        write_json)
from toroidal.attempt2.train import (StepEngine, make_optimizer, optimizer_updates, runtime,
                                    state_on_cpu, train_run, update)
from toroidal.data import TASKS, examples
from toroidal.model import AdditionNet, periodic_features


CPU = torch.device("cpu")


class Attempt2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime(CPU)
        cls.config = read_json(DEFAULT_CONFIG)
        cls.split = config_split(cls.config)

    def close(self, left, right, tolerance, error):
        maximum = (left - right).abs().max().item()
        error.append(maximum)
        torch.testing.assert_close(left, right, atol=tolerance, rtol=tolerance)

    def test_quotient_invariance_cpu_double(self):
        errors = []
        for d, k in ((1, 0), (1, 1), (5, 2), (100, 100)):
            spec = specification(self.config, d, k, "modular", 52, "core")
            model = build_model(spec, self.config).double()
            rng = torch.Generator().manual_seed(710 + d)
            x = torch.randn((7, d), dtype=torch.float64, generator=rng).requires_grad_()
            shift = torch.zeros_like(x)
            if k:
                shift[:, -k:] = torch.randint(-5, 6, (7, k), generator=rng)
            y = (x.detach() + shift).requires_grad_()
            self.close(periodic_features(x, k), periodic_features(y, k), 2e-10, errors)
            for block in model.blocks:
                self.close(block(x) + shift, block(y), 2e-10, errors)
            logits_x, logits_y = model.from_latent(x), model.from_latent(y)
            self.assertEqual(logits_x.shape, (7, 97))
            self.close(logits_x, logits_y, 2e-10, errors)
            labels = torch.arange(7)
            loss_x, loss_y = [F.cross_entropy(logits, labels) for logits in (logits_x, logits_y)]
            self.close(loss_x, loss_y, 2e-10, errors)
            weights = tuple(model.blocks.parameters()) + tuple(model.decoder.parameters())
            a = torch.autograd.grad(loss_x, (x, *weights))
            b = torch.autograd.grad(loss_y, (y, *weights))
            for left, right in zip(a, b, strict=True):
                self.close(left, right, 2e-10, errors)
            self.assertTrue(all(t.isfinite().all() for t in (*a, *b)))
        print(f"FP64 quotient checks, atol=rtol=2e-10, max absolute error {max(errors):.4g}", flush=True)

    def test_adam_trajectory_and_adamw_negative_control(self):
        config = self.config
        spec = specification(config, 5, 2, "modular", 52, "core")
        left = build_model(spec, config).double()
        right = copy.deepcopy(left)
        shift = torch.zeros_like(left.encoder_a.weight)
        shift[::7, -2:] = torch.tensor([3, -2], dtype=torch.float64)
        with torch.no_grad():
            right.encoder_a.weight.add_(shift)
            right.encoder_b.weight.sub_(shift)
        optimizers = [make_optimizer(model, config["optimizer"], 0.003, CPU) for model in (left, right)]
        for optimizer in optimizers:
            self.assertIs(type(optimizer), torch.optim.Adam)
            self.assertEqual(optimizer.param_groups[0]["betas"], (.9, .999))
            self.assertEqual(optimizer.param_groups[0]["eps"], 1e-8)
            self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0)
        data = examples(self.split["train"], "modular", CPU)
        batches = batch_indices(len(data[0]), 32, 24, spec["seed"])
        errors = []
        for idx in batches:
            a, b = left(data[0][idx]), right(data[0][idx])
            self.close(a, b, 2e-9, errors)
            self.close(F.cross_entropy(a, data[1][idx]), F.cross_entropy(b, data[1][idx]), 2e-9, errors)
            for model, optimizer in zip((left, right), optimizers, strict=True):
                update(model, optimizer, data, idx)
            for (name, a), b in zip(left.named_parameters(), right.parameters(), strict=True):
                if name == "encoder_a.weight":
                    b_expected = a + shift
                elif name == "encoder_b.weight":
                    b_expected = a - shift
                else:
                    b_expected = a
                self.close(b_expected, b, 2e-9, errors)
                for field in ("step", "exp_avg", "exp_avg_sq"):
                    self.close(optimizers[0].state[a][field], optimizers[1].state[b][field], 2e-9, errors)
        print(f"FP64 Adam over 24 steps, atol=rtol=2e-9, max absolute error {max(errors):.4g}", flush=True)
        adamw = [torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
                 for model in (left, right)]
        for model, optimizer in zip((left, right), adamw, strict=True):
            update(model, optimizer, data, batches[0])
        diff = (right.encoder_a.weight - left.encoder_a.weight - shift).abs().max().item()
        self.assertGreater(diff, 8e-5)
        print(f"AdamW negative control, representative error {diff:.4g}", flush=True)

    def test_split_plan_and_uniform_stream(self):
        split = self.split
        self.assertEqual([len(split[name]) for name in ("train", "validation", "test")], [6112, 1649, 1648])
        self.assertEqual(sorted(sum(split.values(), [])), list(range(97**2)))
        for ids in split.values():
            self.assertEqual(set(ids), {(u % 97) * 97 + u // 97 for u in ids})
        for task, count in TASKS.items():
            self.assertEqual(set(examples(split["train"], task, CPU)[1].tolist()), set(range(count)))
        specs = plan(self.config)
        self.assertEqual(len(specs), 1040)
        self.assertEqual(sum(s["tranche"] == "core" for s in specs), 272)
        self.assertEqual(sum(s["tranche"] == "diagnostic" for s in specs), 32)
        self.assertEqual(len({s["run_id"] for s in specs}), 1040)
        start = batch_indices(6112, 256, 49, 52)
        later = batch_indices(6112, 256, 49, 52)
        self.assertEqual(batch_digest(start), batch_digest(later))
        self.assertEqual(start[:23].unique().numel(), 23 * 256)
        for spec in (specs[0], specs[16], specs[-1]):
            self.assertEqual(batch_digest(batch_indices(6112, 256, 49, spec["seed"])),
                             batch_digest(batch_indices(6112, 256, 49, spec["seed"])))
        g = build_model(specification(self.config, 1, 1, "modular", 52, "core"), self.config)
        u = build_model(specification(self.config, 1, 1, "modular", 52, "diagnostic", "uniform"), self.config)
        for (name, a), b in zip(g.named_parameters(), u.parameters(), strict=True):
            self.assertEqual(torch.equal(a, b), not name.startswith("encoder"))

    def test_weighted_metrics_selection_and_restart(self):
        config = {**self.config, "stopping": {"mode": "updates", "steps": 4},
                  "batch_size": 32, "milestones": [2, 4], "log_every": 1}
        spec = specification(config, 1, 1, "modular", 52, "core")
        initial = build_model(spec, config)
        validation = examples(self.split["validation"][:53], "modular", CPU)
        expected = F.cross_entropy(initial(validation[0]), validation[1]).item()
        self.assertAlmostEqual(evaluate(initial, validation, chunk=11)["loss"], expected, places=5)
        split = {key: self.split[key] for key in ("train", "validation")}
        probe = diagnostic_split(split, config)
        self.assertFalse(validation_improves({"validation": {"loss": 1}}, {"validation": {"loss": 1}}))
        with tempfile.TemporaryDirectory() as temp:
            folders = [Path(temp) / sub for sub in ("a", "b")]
            aborted = folders[1] / spec["run_id"] / "attempt-001"
            aborted.mkdir(parents=True)
            write_json(aborted / "status.json", {"state": "running"})
            results = [train_run(folder, spec, config, split, probe, CPU, "eager") for folder in folders]
            self.assertEqual(read_json(aborted / "status.json")["state"], "interrupted")
            self.assertEqual(results[1]["attempt"], "attempt-002")
            states = [torch.load(folder / spec["run_id"] / row["terminal_checkpoint"], weights_only=True)
                      for folder, row in zip(folders, results, strict=True)]
            for key in states[0]:
                self.assertTrue(torch.equal(states[0][key], states[1][key]))
            for folder, row in zip(folders, results, strict=True):
                self.assertEqual(row["terminal"]["step"], 4)
                self.assertEqual(row["terminal"]["examples_processed"], 128)
                with gzip.open(folder / spec["run_id"] / row["curve"], "rt") as stream:
                    history = [json.loads(line) for line in stream]
                self.assertEqual([x["step"] for x in history], list(range(5)))
                self.assertTrue(all("test" not in item for item in history))
                self.assertEqual(min(history, key=lambda x: x["validation"]["loss"])["step"],
                                 row["best_validation_step"])

    def test_one_circle_representation(self):
        model = AdditionNet(1, 1, 88, 3, 97, 52).double()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            angle = torch.arange(97, dtype=torch.float64) / 97
            model.encoder_a.weight[:, 0] = angle
            model.encoder_b.weight[:, 0] = angle
            model.decoder.weight.copy_(10000 * math.tau**2 * periodic_features(angle[:, None], 1))
        result = evaluate(model, examples(list(range(97**2)), "modular", CPU))
        self.assertEqual(result["accuracy"], 1.0)
        self.assertLess(result["loss"], 0.001)
        self.assertGreater(result["margin_quantiles"][0], 1.0)
        print(f"One-circle reference, accuracy 9409/9409, loss {result['loss']:.4g}, "
              f"margin quantiles {result['margin_quantiles']}", flush=True)

    @unittest.skipUnless(os.getenv("ATTEMPT2_TEST_CUDA") == "1", "Enable with ATTEMPT2_TEST_CUDA=1")
    def test_fp32_cuda_eager_and_graph(self):
        device = torch.device("cuda")
        runtime(device)
        errors, quotient_errors = [], []
        for d, k in ((1, 0), (1, 1), (5, 2), (100, 100)):
            spec = specification(self.config, d, k, "modular", 52, "core")
            eager = build_model(spec, self.config, device)
            graph = build_model(spec, self.config, device)
            z = torch.randn(8, d, device=device)
            shift = torch.zeros_like(z)
            if k:
                shift[:, -k:] = 3
            self.close(eager.from_latent(z), eager.from_latent(z + shift), 5e-5, quotient_errors)
            data = examples(self.split["train"], "modular", device)
            indices = batch_indices(len(data[0]), 256, 65, spec["seed"])
            engines = [StepEngine(model, make_optimizer(model, self.config["optimizer"], .003, device),
                                  data, device, mode) for model, mode in ((eager, "eager"), (graph, "graph"))]
            a, b = [engine.run(indices) for engine in engines]
            self.close(a, b, 3e-6, errors)
            for left, right in zip(state_on_cpu(eager).values(), state_on_cpu(graph).values(), strict=True):
                self.close(left, right, 3e-6, errors)
            for left, right in zip(engines[0].optimizer.state.values(), engines[1].optimizer.state.values(), strict=True):
                for field in ("step", "exp_avg", "exp_avg_sq"):
                    self.close(left[field], right[field], 3e-6, errors)
            self.assertTrue(all(optimizer_updates(engine.optimizer) == 65 for engine in engines))
        print(f"FP32 CUDA logit quotient check atol=rtol=5e-5, max {max(quotient_errors):.4g}; "
              f"graph equivalence atol=rtol=3e-6, max {max(errors):.4g}", flush=True)

    @unittest.skipUnless(os.getenv("ATTEMPT2_TEST_CUDA") == "1", "Enable with ATTEMPT2_TEST_CUDA=1")
    def test_fp32_cuda_independent_streams(self):
        from toroidal.attempt2.parallel import StreamGroup
        device = torch.device("cuda")
        runtime(device)
        errors = []
        for d, k in ((1, 0), (1, 1), (5, 2), (100, 100)):
            specs = [specification(self.config, d, k, "modular", seed, "core") for seed in (52, 79, 126)]
            models = [build_model(spec, self.config, device) for spec in specs]
            references = [copy.deepcopy(model) for model in models]
            data = examples(self.split["train"], "modular", device)
            indices = [batch_indices(len(data[0]), 256, 80, spec["seed"]) for spec in specs]
            streams = StreamGroup(models, self.config["optimizer"], .003, data, device)
            grouped = torch.stack(indices, dim=1).to(device)
            norms = torch.cat((streams.run(grouped[:40]), streams.run(grouped[40:])))
            for index, (model, reference) in enumerate(zip(models, references, strict=True)):
                optimizer = make_optimizer(reference, self.config["optimizer"], .003, device)
                single = StepEngine(reference, optimizer, data, device, "graph")
                expected = torch.cat((single.run(indices[index][:40]), single.run(indices[index][40:])))
                self.close(expected, norms[:, index], 3e-6, errors)
                for left, right in zip(reference.parameters(), model.parameters(), strict=True):
                    self.close(left, right, 3e-6, errors)
                for left, right in zip(optimizer.state.values(), streams.engines[index].optimizer.state.values(), strict=True):
                    for field in ("step", "exp_avg", "exp_avg_sq"):
                        self.close(left[field], right[field], 3e-6, errors)
                self.assertEqual(optimizer_updates(optimizer), 80)
            self.assertEqual(streams.updates_completed(), 80)
        print(f"FP32 independent CUDA streams atol=rtol=3e-6, max {max(errors):.4g}", flush=True)

    def resume_comparison(self, device, mode):
        from toroidal.attempt2.checkpoint import create_index, load_pair, verify_optimizer
        from toroidal.attempt2.train import train_group
        config = {**self.config, "stopping": {"mode": "updates", "steps": 80},
                  "milestones": [40, 80], "log_every": 20, "batch_size": 64}
        train = {key: self.split[key] for key in ("train", "validation")}
        probe = diagnostic_split(train, config)
        specs = [specification(config, 5, 2, "modular", seed, "core")
                 for seed in ((52, 79) if mode == "streams" else (52,))]

        def interrupt(spec, record):
            if record["step"] == 40 and spec["seed"] == specs[-1]["seed"]:
                raise InterruptedError("simulated interruption after a committed checkpoint")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            standalone = root / "standalone"
            recovered = root / "recovered"
            reference = train_group(standalone, specs, config, train, probe, device, mode, {})
            with self.assertRaises(InterruptedError):
                train_group(recovered / "runs", specs, config, train, probe, device, mode, {}, interrupt)
            replayed = train_group(recovered / "runs", specs, config, train, probe, device, mode, {})
            write_json(recovered / "plan.json", specs)
            write_json(recovered / "manifest.json", {"config": config, "code_commit": "test",
                       "batch_hashes": {str(row["seed"]): row["batch_hash"] for row in reference}})
            counts = create_index(recovered, recovered / "index.csv", verify=True)
            self.assertEqual(counts["trained_with_complete_adam"], len(specs))
            for expected, actual in zip(reference, replayed, strict=True):
                run_id = expected["run_id"]
                self.assertEqual(actual["attempt"], "attempt-002")
                self.assertEqual(actual["best_validation_step"], expected["best_validation_step"])
                a = standalone / run_id / expected["terminal_checkpoint"]
                b = recovered / "runs" / run_id / actual["terminal_checkpoint"]
                self.assertGreater(verify_optimizer(b.with_suffix(".adam.pt"), 80), 0)
                (model_a, optimizer_a), (model_b, optimizer_b) = load_pair(a), load_pair(b)
                self.assertTrue(all(torch.equal(model_a[key], model_b[key]) for key in model_a))
                for key, values in optimizer_a["state"].items():
                    for field, value in values.items():
                        self.assertTrue(torch.equal(value, optimizer_b["state"][key][field]), (key, field))
                self.assertEqual(expected["terminal"]["train"], actual["terminal"]["train"])
                self.assertEqual(expected["terminal"]["validation"], actual["terminal"]["validation"])
                with gzip.open(b.parents[1] / "curve.jsonl.gz", "rt") as stream:
                    self.assertEqual([json.loads(line)["step"] for line in stream], [0, 20, 40, 60, 80])
            print(f"Checkpoint restart reproduced weights, Adam moments, and metrics exactly on {device}",
                  flush=True)

    def test_resume_adam_checkpoint_cpu(self):
        self.resume_comparison(CPU, "eager")

    @unittest.skipUnless(os.getenv("ATTEMPT2_TEST_CUDA") == "1", "Enable with ATTEMPT2_TEST_CUDA=1")
    def test_resume_adam_checkpoint_cuda(self):
        device = torch.device("cuda")
        runtime(device)
        self.resume_comparison(device, "streams")
