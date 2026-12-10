"""Degree lifts, conditional expectation, execution equality and checkpoint replay."""

import copy
import itertools
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from toroidal.attempt2.train import make_optimizer, optimizer_updates, runtime
from toroidal.data import TASKS, examples
from toroidal.model import AdditionNet, periodic_features
from toroidal.attempt3.model import DegreeNet, conditional_losses, degree_block
from toroidal.attempt3.optimization import DegreeSelection, SearchEngine, conditional_objective, sampled_triple, stochastic_update
from toroidal.attempt3.protocol import (CONFIG, batch_digest, batch_indices, config_split, degree_digest,
                                        degree_stream, diagnostic_split, plan, read_json, scheduled_layer, temperature,
                                        work_counts)
from toroidal.attempt3.runner import Recorder, packet, run_group


CPU = torch.device("cpu")


class Attempt3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime(CPU)
        cls.config = read_json(CONFIG)
        cls.split = config_split(cls.config)

    def assert_close(self, a, b, tolerance, maxima):
        maxima.append((a-b).abs().max().item())
        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)

    def test_quotient_and_degree(self):
        rng = torch.Generator().manual_seed(82)
        for dtype, bound in ((torch.float64, 3e-10), (torch.float32, 2e-3)):
            maxima = []
            model = DegreeNet(1, 23, 97, 52, (1, 1, 1)).to(dtype=dtype)
            z = torch.randn(12, 1, generator=rng, dtype=dtype) / 5
            n = torch.randint(-2, 3, z.shape, generator=rng)
            for degree in range(-4, 5):
                self.assert_close(degree_block(model.blocks[0], z+n, degree) -
                                  degree_block(model.blocks[0], z, degree), (n*degree).to(dtype), bound, maxima)
            # The lift relation composes by multiplication for each of the 729 integer triples.
            triples = torch.cartesian_prod(*[torch.arange(-4, 5)] * 3)
            grid_z = z[0].expand(len(triples), 1)
            a, b = grid_z, grid_z + 1
            for i, block in enumerate(model.blocks):
                d = triples[:, i, None]
                a, b = degree_block(block, a, d), degree_block(block, b, d)
            self.assert_close(b-a, triples.prod(dim=1, keepdim=True).to(dtype), bound, maxima)
            for degrees in ((-4, 3, 4), (0, -4, -1), (2, 1, 2)):
                x = z.detach().requires_grad_()
                y = (z+n).detach().requires_grad_()
                left, right = model.from_latent(x, degrees), model.from_latent(y, degrees)
                self.assert_close(left, right, bound, maxima)
                labels = torch.arange(len(z))
                params = tuple(model.blocks.parameters()) + tuple(model.decoder.parameters())
                losses = [F.cross_entropy(v, labels) for v in (left, right)]
                self.assert_close(*losses, bound, maxima)
                for p, q in zip(torch.autograd.grad(losses[0], (x, *params)),
                                torch.autograd.grad(losses[1], (y, *params)), strict=True):
                    self.assert_close(p, q, bound, maxima)
            fractional = degree_block(model.blocks[0], z+1, .5)-degree_block(model.blocks[0], z, .5)
            self.assertGreater((fractional - fractional.round()).abs().min().item(), .49)
            print(f"Degree lift / loss / gradients {dtype}, tolerance {bound:g}, maximum {max(maxima):.4g}", flush=True)

    def test_original_backbones_and_exact_harmonic(self):
        x = examples(self.split["train"][:15], "modular", CPU)[0]
        for k, degrees in ((0, None), (1, (1, 1, 1))):
            old, new = AdditionNet(1, k, 23, 3, 97, 52), DegreeNet(k, 23, 97, 52, degrees)
            for a, b in zip(old.parameters(), new.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            a, b = old(x), new(x)
            self.assertTrue(torch.equal(a, b))
            for p, q in zip(torch.autograd.grad(a.square().sum(), tuple(old.parameters())),
                            torch.autograd.grad(b.square().sum(), tuple(new.parameters())), strict=True):
                self.assertTrue(torch.equal(p, q))
        model = DegreeNet(1, 23, 97, 52, (4, 1, 1)).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            phases = torch.arange(97, dtype=torch.float64) / 97
            for table in (model.encoder_a, model.encoder_b):
                table.weight[:, 0] = phases / 4
            model.decoder.weight.copy_(1000 * math.tau**2 * periodic_features(phases[:, None], 1))
            pairs, labels = examples(list(range(97**2)), "modular", CPU)
            self.assertTrue(torch.equal(model(pairs).argmax(dim=-1), labels))
            grid = torch.linspace(-.3, 1.3, 50, dtype=torch.float64).unsqueeze(-1)
            torch.testing.assert_close(model.states(grid)[-1], 4*grid, rtol=0, atol=0)

    def test_conditional_gradient(self):
        logits = torch.tensor([-.7, .2, .8], dtype=torch.float64, requires_grad=True)
        losses = torch.tensor([3., 1.1, 4.], dtype=torch.float64, requires_grad=True)
        rate = .057
        objective = conditional_objective(logits, losses, rate)
        result, leakage = torch.autograd.grad(objective, (logits, losses), allow_unused=True)
        self.assertIsNone(leakage)
        p = logits.softmax(dim=0)
        logp = logits.log_softmax(dim=0)
        explicit = p*(losses-(p@losses)) + rate*p*(logp-(p@logp))
        maxima = []
        self.assert_close(result, explicit, 1e-12, maxima)
        basis = torch.eye(3, dtype=torch.float64) * 1e-6
        finite = torch.stack([(conditional_objective(logits+e, losses, rate) -
                               conditional_objective(logits-e, losses, rate)) / 2e-6 for e in basis])
        self.assert_close(finite, result, 4e-9, maxima)
        # Exhaustively average the conditional expectation on a two-layer toy grid.
        other = torch.tensor([.7, -.4, 1.2], dtype=torch.float64).softmax(dim=0)
        grid = torch.arange(9, dtype=torch.float64).reshape(3, 3).square() / 10
        for layer, grid in enumerate((grid, grid.T)):
            weighted = p @ grid @ other
            joint = torch.autograd.grad(weighted, logits, retain_graph=True)[0]
            marginal = sum(other[i] * torch.autograd.grad(
                conditional_objective(logits, grid[:, i], 0.), logits)[0] for i in range(3))
            self.assert_close(joint, marginal, 1e-12, maxima)
        print(f"Conditional formula, joint marginalization and finite differences maximum {max(maxima):.4g}", flush=True)

    def test_invariant_adam_trajectory(self):
        config = self.config
        left = DegreeNet(1, 16, 97, 52).double()
        right = copy.deepcopy(left)
        with torch.no_grad():
            right.encoder_a.weight[::6] += 1
            right.encoder_b.weight[::11] -= 2
        data = examples(self.split["train"][:64], "modular", CPU)
        holders = [DegreeSelection(config, CPU).double() for _ in range(2)]
        opts = [make_optimizer(model, config["optimizer"], .003, CPU) for model in (left, right)]
        stream = degree_stream(52, 12, config["search"]["seed_offset"])
        maxima = []
        for step in range(12):
            slots = 0 if step < 3 else (step - 3) % 3
            dx = [stochastic_update(m, opt, holder, *data, stream[step],
                                    -1 if step < 3 else slots, .06)
                  for m, opt, holder in zip((left, right), opts, holders, strict=True)]
            self.assert_close(*dx, 3e-9, maxima)
            for a, b in zip(holders[0].alpha, holders[1].alpha, strict=True):
                self.assert_close(a, b, 3e-9, maxima)
            for (name, a), b in zip(left.named_parameters(), right.parameters(), strict=True):
                adjust = torch.zeros_like(a)
                if name == "encoder_a.weight":
                    adjust[::6] = 1
                if name == "encoder_b.weight":
                    adjust[::11] = -2
                self.assert_close(a+adjust, b, 3e-9, maxima)
                for f in ("exp_avg", "exp_avg_sq"):
                    self.assert_close(opts[0].state[a][f], opts[1].state[b][f], 3e-9, maxima)
            for a, b in zip(*(h.optimizers for h in holders), strict=True):
                if a.state:
                    for f in ("exp_avg", "exp_avg_sq"):
                        self.assert_close(next(iter(a.state.values()))[f], next(iter(b.state.values()))[f], 3e-9, maxima)
        self.assertEqual([optimizer_updates(o) for o in holders[0].optimizers], [3, 3, 3])
        print(f"Shifted FP64 backbone/degree Adam trajectory tolerance 3e-9, maximum {max(maxima):.4g}", flush=True)

    def test_plan_sampling_schedule_and_split(self):
        config = self.config
        self.assertEqual(len(plan(config)), 256)
        self.assertEqual(len({r["run_id"] for r in plan(config)}), 256)
        self.assertEqual([len(self.split[key]) for key in ("train", "validation", "test")], [6112, 1649, 1648])
        for name, ids in self.split.items():
            self.assertEqual(set(ids), {(i % 97)*97 + i//97 for i in ids}, name)
        for task, count in TASKS.items():
            self.assertEqual(examples(self.split["train"], task, CPU)[1].unique().numel(), count)
        selection = DegreeSelection(config, CPU)
        self.assertEqual(selection.describe()["map_degrees"], [-4, -4, -4])
        stream = degree_stream(52, 1200, config["search"]["seed_offset"])
        values = torch.stack([sampled_triple(selection.alpha, u) for u in stream])
        self.assertEqual(values.shape, (1200,3))
        self.assertEqual(values.dtype, torch.int64)
        self.assertEqual(set(values.flatten().tolist()), set(range(-4,5)))
        self.assertGreater((values[:, 0] != values[:, 1]).sum().item(), 950)
        s = config["search"]
        self.assertEqual([scheduled_layer(i,s) for i in (1,1000,1001,1002,1003,1004,30000)], [-1,-1,0,1,2,0,1])
        self.assertEqual([temperature(i,s) for i in (1000,1001,25000,30000)], [0.,.1,0.,0.])
        self.assertEqual(work_counts(plan(config)[-1], 30000, config)["degree_updates"], [9667,9667,9666])

    def resume(self, device, mode):
        config = {**self.config, "stopping": {"mode": "updates", "steps": 12}, "log_every": 4,
                  "milestones": [0,4,8,12], "batch_size": 16,
                  "search": {**self.config["search"], "warmup": 2, "temperature_end_step": 10}}
        # Use train/validation only, making test access impossible to this runner.
        split = {key: self.split[key] for key in ("train", "validation")}
        probes = diagnostic_split(split, config)
        seed = 52
        batches = batch_indices(len(split["train"]), 16, 12, seed)
        draws = degree_stream(seed, 12, config["search"]["seed_offset"])
        manifest = {"freeze_id": "test", "batch_hashes": {str(seed): batch_digest(batches)},
                    "degree_hashes": {str(seed): degree_digest(draws)}}
        cases = [s for s in plan(config) if s["arm"] in ("F04","S00") and s["seed"] == seed
                 and s["task"] == "modular"]
        original_log = Recorder.log

        def interrupt(recorder, step, *args):
            original_log(recorder, step, *args)
            if step == 4:
                raise InterruptedError("simulated interruption")

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for spec in cases:
                a, b = folder / "complete", folder / "resume"
                run_group(a, [spec], config, split, probes, device, mode, manifest)
                with patch.object(Recorder, "log", interrupt), self.assertRaises(InterruptedError):
                    run_group(b, [spec], config, split, probes, device, mode, manifest)
                run_group(b, [spec], config, split, probes, device, mode, manifest)
                paths = [root / spec["run_id"] for root in (a,b)]
                r, s = [read_json(path / "trained.json") for path in paths]
                for feat in ("train","validation","selection","map_degrees"):
                    self.assertEqual(r["terminal"][feat], s["terminal"][feat])
                self.assertEqual(r["best"]["step"], s["best"]["step"])
                packets = [packet(path / row["terminal_path"]) for path, row in zip(paths,(r,s),strict=True)]
                for key in ("model", "backbone_adam", "degree_adam", "selection"):
                    self.equal_tree(*(item[key] for item in packets))
                if spec["learned"]:
                    def trajectory(folder, row):
                        chunks = sorted((folder / row["attempt"] / "trajectory").glob("*.npz"))
                        return np.concatenate([np.load(path)["degrees"] for path in chunks])
                    np.testing.assert_array_equal(trajectory(paths[0],r), trajectory(paths[1],s))
                self.assertEqual(s["attempt"],"attempt-002")
        print(f"{device} {mode} checkpoint/replay exactly matched weights, moments and MAP metrics", flush=True)

    def equal_tree(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key, value in a.items():
                self.equal_tree(value, b[key])
        elif isinstance(a, (list,tuple)):
            for p,q in zip(a,b,strict=True):
                self.equal_tree(p,q)
        else:
            self.assertEqual(a,b)

    def test_cpu_resume(self):
        self.resume(CPU,"eager")

    @unittest.skipUnless(os.environ.get("ATTEMPT3_TEST_CUDA") == "1", "Requires CUDA")
    def test_cuda_reference_graph_and_resume(self):
        device = torch.device("cuda")
        runtime(device)
        config = self.config
        data = examples(self.split["train"][:512], "modular", device)
        models = [DegreeNet(1, 24, 97, 52).to(device) for _ in range(2)]
        engines = [SearchEngine(model, make_optimizer(model, config["optimizer"], .003, device),
                                DegreeSelection(config, device), data, device, mode)
                   for model, mode in zip(models,("eager","graph"),strict=True)]
        rng = torch.Generator().manual_seed(72)
        indices = torch.randint(0,512,(22,64),generator=rng).to(device)
        draws = degree_stream(52,22,config["search"]["seed_offset"]).to(device)
        maxima = []
        for step in range(22):
            layer = -1 if step < 4 else (step - 4) % 3
            heat = torch.tensor(.08 - step*.002, device=device)
            got = [state.run_step(indices[step],draws[step],layer,heat) for state in engines]
            self.assertTrue(torch.equal(got[0][:3],got[1][:3]))
            self.assert_close(*got, 3e-5, maxima)
        for p,q in zip(models[0].parameters(),models[1].parameters(),strict=True):
            self.assert_close(p,q,3e-5,maxima)
        for left,right in zip(engines[0].selector.alpha,engines[1].selector.alpha,strict=True):
            self.assert_close(left,right,3e-5,maxima)
        for left,right in zip([engines[0].backbone,*engines[0].selector.optimizers],
                             [engines[1].backbone,*engines[1].selector.optimizers],strict=True):
            self.equal_tree(left.state_dict(),right.state_dict())
        print(f"CUDA sampled degrees exact, graph/eager tolerance 3e-5, maximum {max(maxima):.4g}", flush=True)
        self.resume(device,"graph")

    @unittest.skipUnless(os.environ.get("ATTEMPT3_TEST_CUDA") == "1", "Requires CUDA")
    def test_fixed_independent_stream_reference(self):
        from toroidal.attempt2.parallel import StreamGroup
        from toroidal.attempt2.train import StepEngine
        device = torch.device("cuda")
        runtime(device)
        data = examples(self.split["train"][:512], "integer", device)
        maximum = []
        for k,degrees in ((0,None),(1,(-4,1,1)),(1,(0,1,1)),(1,(4,1,1))):
            group = [DegreeNet(k, 24, 193, seed, degrees).to(device) for seed in (52,253)]
            refs = [copy.deepcopy(model) for model in group]
            streams = StreamGroup(group,self.config["optimizer"],.003,data,device)
            batches = torch.stack([batch_indices(512,32,48,seed) for seed in (52,253)],dim=1).to(device)
            concurrent = streams.run(batches)
            for i,model in enumerate(refs):
                optimizer = make_optimizer(model,self.config["optimizer"],.003,device)
                eager = StepEngine(model,optimizer,data,device,"eager").run(batches[:,i])
                self.assert_close(eager,concurrent[:,i],3e-6,maximum)
                self.equal_tree(model.state_dict(),group[i].state_dict())
                self.equal_tree(optimizer.state_dict(),streams.engines[i].optimizer.state_dict())
        print(f"CUDA fixed streams/eager agreement maximum gradient norm error {max(maximum):.4g}",flush=True)
