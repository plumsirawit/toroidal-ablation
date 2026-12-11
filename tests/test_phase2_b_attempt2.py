"""Independent factor routing, panels, replay and inference tests for Attempt 2."""

from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_phase2_b import close
from toroidal.attempt2.train import runtime
from toroidal.phase2.b.data import labels as historical_labels, split_pairs as historical_partition
from toroidal.phase2.b.group import GROUPS
from toroidal.phase2.b.model import GroupNet, loss_for
from toroidal.phase2.b.optimization import Engine, IntrinsicAdam, update
from toroidal.phase2.b.runner import checkpoint_path, curve_rows, packet, resume_point, run_interval
from toroidal.phase2.b.attempt2.__main__ import endpoint_metrics, prepare
from toroidal.phase2.b.attempt2.data import (FITTING, HISTORICAL, OFFSETS, TASKS, bilinear, fit_partition,
                                            labels, panel_table, partition, pilot_panels, vocabulary)
from toroidal.phase2.b.attempt2.model import FACTORS, FactorialAdam
from toroidal.phase2.b.attempt2.protocol import CONFIG, build_model, plan, read_json, spec, state_hash, stream
from toroidal.phase2.b.attempt2.runner import Recorder, fit_group, status
from toroidal.phase2.b.attempt2.stats import attainment, comparisons, effects, summarize


CPU = torch.device("cpu")


def adam_equal(a,b,rtol=0.,atol=0.):
    a,b = deepcopy(a.state_dict()),deepcopy(b.state_dict())
    for state in (a,b):
        for group in state["param_groups"]:
            group.pop("basis",None)
    close(a,b,rtol,atol)


class BranchBAttempt2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime(CPU)
        cls.cfg=read_json(CONFIG)
        cls.seeds=panel_table(cls.cfg["panel_entropy"],cls.cfg["panels"])

    def test_panel_generation_and_targets(self):
        cfg=self.cfg
        resolved=panel_table(cfg["panel_entropy"],cfg["panels"])
        self.assertEqual(resolved,panel_table.__wrapped__(cfg["panel_entropy"],cfg["panels"]))
        self.assertEqual(len(plan(cfg,resolved)),576)
        expected=np.random.SeedSequence(24121102).spawn(48)
        for index,row in enumerate(resolved):
            originals=[int(s.generate_state(1)[0]) for s in expected[index].spawn(3)]
            self.assertEqual(originals,[row[key] for key in HISTORICAL])
            self.assertEqual(sum(row["seed_advances"].values()),0)
            tokens=vocabulary(row["vocabulary"])
            parts,coverage=partition(tokens,row["partition"])
            self.assertGreater(len(coverage),0)
            keys=np.concatenate([p[:,0]*125+p[:,1] for p in parts.values()])
            np.testing.assert_array_equal(np.sort(keys),np.arange(15625))
            group_sets=[{min(a,b)*125+max(a,b) for a,b in p.tolist()} for p in parts.values()]
            self.assertFalse(any(a&b for i,a in enumerate(group_sets) for b in group_sets[i+1:]))
            for j in range(2):
                self.assertEqual(len(np.unique(parts["train"][:,j])),125)
            all_pairs=np.concatenate(list(parts.values()))
            for task,classes in TASKS.items():
                y=labels(tokens,all_pairs,task)
                reversed_y=labels(tokens,all_pairs[:,::-1],task)
                difference=(y!=reversed_y).any(axis=1)
                expected_change=(bilinear(tokens,all_pairs,task)!=0) if task=="B-nc" else np.zeros(len(y),dtype=bool)
                np.testing.assert_array_equal(difference,expected_change)
                for j,n in enumerate(classes):
                    self.assertEqual(len(np.unique(labels(tokens,parts["train"],task)[:,j])),n)
                if task!="B-sym":
                    np.testing.assert_array_equal(y,historical_labels(tokens,all_pairs,task))
        for key,prior in HISTORICAL.items():
            seeds={row[key] for row in resolved}
            self.assertEqual(len(seeds),48)
            self.assertFalse(seeds&prior)
        self.assertEqual(len({p["vocabulary_hash"] for p in resolved}),48)
        self.assertEqual(len({tuple(p["partition_hash"].values()) for p in resolved}),48)
        _,pilot=pilot_panels(cfg,8,resolved)
        for key in HISTORICAL:
            self.assertFalse({row[key] for row in resolved}&{row[key] for row in pilot})
        print("Verified all 48 exact SeedSequence triples, fresh grouped partitions, all 576 cells and label identities.",flush=True)

    def test_oracles(self):
        rows=self.seeds[0]
        tokens=vocabulary(rows["vocabulary"])
        pairs=np.stack(np.unravel_index(np.arange(125**2),(125,125)),axis=1)
        xy=torch.tensor(pairs)
        coords=torch.tensor(tokens,dtype=torch.float64)
        for task in TASKS:
            m=build_model(spec(self.cfg,rows,task,"B10" if task=="B-nc" else "B00")).double()
            features=torch.zeros((125,5),dtype=torch.float64)
            features[:,:3]=coords
            if task=="B-nc":
                features[:,:2]*=math.sqrt(2)
            if task=="B-sym":
                radius=coords[:,:2].square().sum(dim=1)*.5
                features[:,2]-=radius
            with torch.no_grad():
                for table in m.tables:
                    table.copy_(features)
                for block in m.blocks:
                    block.output.weight.zero_()
                if task=="B-sym":
                    # On the integer domain [-4,4], these hinges give x²/2
                    # and y²/2 exactly inside the original width-128 block.
                    block=m.blocks[0]
                    block.input.weight.zero_()
                    block.input.bias.zero_()
                    block.output.bias[2]=23
                    for j in range(2):
                        first=8*j
                        block.input.weight[first:first+8,j]=1
                        block.input.bias[first]=5
                        block.output.weight[2,first]=-3.5
                        for h,knot in enumerate(range(-3,4),first+1):
                            block.input.bias[h]=-knot
                            block.output.weight[2,h]=1
                for j,head in enumerate(m.heads):
                    centers=torch.arange(TASKS[task][j],dtype=torch.float64)-OFFSETS[task][j]
                    head.weight.zero_()
                    head.weight[:,j]=4*centers/(math.sqrt(2) if task=="B-nc" and j<2 else 1)
                    head.bias.copy_(-2*centers.square())
                prediction=torch.stack([a.argmax(-1) for a in m(xy)],dim=1)
            close(prediction,torch.as_tensor(labels(tokens,pairs,task)))
        print("All three deterministic known-coordinate oracles were exact on 15,625 ordered pairs.",flush=True)

    def test_exact_factor_routing_and_historical_regression(self):
        rng=torch.Generator().manual_seed(41)
        pairs=torch.randint(0,18,(256,2),generator=rng)
        y=torch.stack([torch.randint(n,(256,),generator=rng) for n in TASKS["B-nc"]],dim=1)
        dataset=(pairs,y)
        p={"panel":1,"training":1103}
        rows={arm:spec(self.cfg,p,"B-nc",arm) for arm in FACTORS}
        models={arm:build_model(row).double() for arm,row in rows.items()}
        opts={arm:FactorialAdam(m,rows[arm]["O"],self.cfg,CPU) for arm,m in models.items()}
        for arm,m in models.items():
            close(m.state_dict(),models["B00"].state_dict())
            self.assertEqual(sum(q.numel() for q in m.parameters()),5747)
        close(models["B00"](pairs),models["B01"](pairs))
        close(models["B10"](pairs),models["B11"](pairs))
        self.assertFalse(torch.equal(models["B00"](pairs)[2],models["B10"](pairs)[2]))
        for arm,model in models.items():
            row=rows[arm]
            reference=GroupNet("H3xR2" if row["F"] else "R5",128,3,TASKS["B-nc"],1103).double()
            coordinate=not row["O"]
            if coordinate:
                original=IntrinsicAdam(reference,self.cfg,CPU) if not row["F"] else None
            else:
                original=IntrinsicAdam(reference,self.cfg,CPU) if row["F"] else None
            opt=opts[arm]
            for step in range(4):
                idx=torch.arange(256) if step<2 else torch.arange(32,232)
                real=[q for name,q in reference.named_parameters() if name not in ("left.weight","right.weight")]
                if step==0:
                    increments=tuple(torch.nn.Parameter(torch.zeros_like(t)) for t in reference.tables)
                    configured=torch.optim.Adam(({"params":real},{"params":reference.tables if coordinate else increments}),
                                                lr=.003,betas=(.9,.999),eps=1e-8,foreach=True)
                x,truth=pairs[idx],y[idx]
                close(model(x),reference(x),2e-13,2e-14)
                if original is not None:
                    update(reference,original,dataset,idx)
                else:
                    configured.zero_grad(set_to_none=True)
                    if coordinate:
                        loss_for(reference(x),truth).backward()
                    else:
                        geo=GROUPS["H3xR2"]
                        with torch.no_grad():
                            for i in increments:
                                i.zero_()
                        left,right=[geo.product(t.detach(),u) for t,u in zip(reference.tables,increments,strict=True)]
                        z=left[x[:,0]]+right[x[:,1]]  # B01 uses additive fusion and additive residuals.
                        loss_for(reference.from_latent(z),truth).backward()
                    configured.step()
                    if not coordinate:
                        with torch.no_grad():
                            for t,incr in zip(reference.tables,increments,strict=True):
                                t.copy_(geo.product(t,incr))
                update(model,opt,dataset,idx)
                close(model.state_dict(),reference.state_dict(),2e-13,2e-14)
                adam_equal(opt,original or configured,2e-13,2e-14)
            before=state_hash(model)
            optimizer_before=deepcopy(opt.state_dict())
            raw=vocabulary(241210)
            fit=historical_partition(raw,240611)[0]["validation"]
            endpoint_metrics(model,"B-nc",(torch.as_tensor(fit),torch.as_tensor(labels(raw,fit,"B-nc"))))
            self.assertEqual(before,state_hash(model))
            close(optimizer_before,opt.state_dict())
        print("B00/B11 match historical trajectories. All four arms matched independent references including B01 perturbation AD.",flush=True)

    def test_degenerate_dense_adam(self):
        row=spec(self.cfg,self.seeds[0],"B-nc","B00")
        a=build_model(row).double()
        b=deepcopy(a)
        opts=(FactorialAdam(a,1,self.cfg,CPU,geometry=GROUPS["R5"]),FactorialAdam(b,0,self.cfg,CPU))
        pairs=torch.tensor([[i%7,(i//2)%5] for i in range(32)])
        y=torch.tensor([[i%9,i%9,i%25] for i in range(32)])
        for step in range(30):
            idx=torch.arange(16) if step<4 else torch.arange(14,30)
            for m,opt in zip((a,b),opts,strict=True):
                update(m,opt,(pairs,y),idx)
            close(a.state_dict(),b.state_dict(),2e-13,2e-14)
            adam_equal(*opts,2e-13,2e-14)
        print("All 30 abelian updates, unused-row decay and bias-corrected moments matched dense Adam.",flush=True)

    def test_left_gradient_additive_factors(self):
        geo=GROUPS["H3xR2"]
        rng=torch.Generator().manual_seed(194)
        g,p,v=torch.randn((3,17,5),dtype=torch.float64,generator=rng)
        u=torch.zeros_like(g,requires_grad=True)
        target=(geo.product(g,u)*p).sum()
        actual=torch.autograd.grad(target,u)[0]
        predicted=geo.left_gradient(g,p)
        close(actual,predicted,0.,2e-15)
        close(actual[:,2:],p[:,2:])
        h=1e-5
        value=((geo.product(g,h*v)-geo.product(g,-h*v))*p).sum()/(2*h)
        self.assertLess(abs(value.item()-(predicted*v).sum().item()),2e-9)
        print(f"FP64 left-gradient directional discrepancy {abs(value.item()-(predicted*v).sum().item()):.3g}",flush=True)

    def replay(self,device,mode):
        c={**self.cfg,"steps":240,"log_every":40,"milestones":[0,120,240],"probe_count":8}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            panels=prepare(folder/"full",c,self.seeds[:1],folder/"cache")
            prepare(folder/"resume",c,self.seeds[:1],folder/"cache")
            manifest={"config":c,"panels":panels,"freeze_id":"fixture","source_revision":"fixture"}
            for arm in FACTORS:
                row=spec(c,panels[0],"B-nc",arm)
                args=(manifest,device,mode,folder/"cache")
                fit_group(folder/"full",[(row,None)],*args)
                previous_log=Recorder.log
                def interrupt(record, step, *log_args):
                    result=previous_log(record,step,*log_args)
                    if step==120:
                        raise InterruptedError("intentional")
                    return result
                with patch.object(Recorder,"log",interrupt),self.assertRaises(InterruptedError):
                    fit_group(folder/"resume",[(row,None)],*args)
                old=resume_point(folder/"resume"/"runs"/row["run_id"])
                fit_group(folder/"resume",[(row,old)],*args)
                one,two=[folder/root/"runs"/row["run_id"]/name for root,name in
                         (("full","attempt-001"),("resume","attempt-002"))]
                a,b=[packet(checkpoint_path(directory,240)) for directory in (one,two)]
                for field in ("model","adam","best_step","best_validation","next_batch","batch_hash","last_tangent_increment"):
                    close(a[field],b[field])
                keys=("step","train","validation","minibatch_loss","gradient_norm_max")
                for first,second in zip(curve_rows(one/"curve.jsonl.gz"),curve_rows(two/"curve.jsonl.gz"),strict=True):
                    close({k:first.get(k) for k in keys},{k:second.get(k) for k in keys})
                self.assertFalse(list((folder/"full"/"data").glob("*/test.npz")))
                with self.assertRaises(ValueError):
                    fit_partition(folder/"full",1,"test","B-nc",device)
            print(f"Four {device} resumes matched weights, all Adam state, scientific curve values and best selection bitwise.",flush=True)

    def test_cpu_replay(self):
        self.replay(CPU,"eager")

    def test_nonfinite_update_is_recorded(self):
        c={**self.cfg,"steps":40,"log_every":40,"milestones":[0,40],"probe_count":8}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            panels=prepare(root,c,self.seeds[:1],root/"cache")
            row=spec(c,panels[0],"B-add","B01")
            manifest={"config":c,"panels":panels,"freeze_id":"fixture","source_revision":"fixture"}
            observed=np.ones((40,2))
            observed[2,0]=np.inf
            with patch("toroidal.phase2.b.attempt2.runner.run_interval",return_value=[observed]):
                fit_group(root,[(row,None)],manifest,CPU,"eager",root/"cache")
            run=root/"runs"/row["run_id"]
            self.assertEqual(status(run),"failed")
            self.assertEqual(read_json(run/"attempt-001/status.json")["first_failed_step"],3)
            self.assertTrue(checkpoint_path(run/"attempt-001",0).is_file())

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda_streams_and_replay(self):
        cuda=torch.device("cuda")
        runtime(cuda)
        c={**self.cfg,"steps":340,"probe_count":8}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            panels=prepare(folder,c,self.seeds[:2],folder/"cache")
            for arm in FACTORS:
                left,right,orders=[],[],[]
                for panel in panels:
                    row=spec(c,panel,"B-sym",arm)
                    ds=fit_partition(folder,panel["panel"],"train","B-sym",cuda)
                    orders.append(stream(panel,c,folder/"cache").to(cuda))
                    a,b=[build_model(row,cuda) for _ in range(2)]
                    left.append(Engine(a,FactorialAdam(a,row["O"],c,cuda),ds,cuda,"eager",10))
                    right.append(Engine(b,FactorialAdam(b,row["O"],c,cuda),ds,cuda,"graph",10))
                streams=[torch.cuda.Stream() for _ in right]
                concurrent=run_interval(right,streams,orders,0,340,[True,True],cuda)
                for a,b,order,output in zip(left,right,orders,concurrent,strict=True):
                    np.testing.assert_array_equal(a.run(order).cpu().numpy(),output)
                    close(a.model.state_dict(),b.model.state_dict())
                    adam_equal(a.optimizer,b.optimizer)
                self.assertFalse(torch.equal(right[0].model.left.weight,right[1].model.left.weight))
                print(f"{arm} 340-step concurrent CUDA/eager weight, moment and loss/norm discrepancy 0.",flush=True)
        self.replay(cuda,"graph")

    def test_factorial_statistics_and_censoring(self):
        x=effects({"B00":5.,"B10":3.,"B01":4.,"B11":.5})
        self.assertEqual((x["algebra"],x["optimizer"],x["interaction"]),(2.75,1.75,1.5))
        self.assertEqual(x["algebra"]+x["optimizer"],4.5)
        vals=[.06,.08,.10,.20]
        point=summarize(vals,1,.05)
        adj=summarize(vals,11,.05)
        self.assertLess(adj["low"],point["low"])
        self.assertGreater(adj["high"],point["high"])
        self.assertEqual(summarize([-.2,-.2],1,.05)["direction"],"harm")
        self.assertEqual(summarize([.03,.03],1,.05)["practical"],"excluded")
        self.assertIsNone(summarize([1],1,.05)["low"])
        runs=[]
        for p in (1,2):
            for task in TASKS:
                for arm in FACTORS:
                    if p==2 and (task,arm)==("B-nc","B01"):
                        continue
                    runs.append({"panel":p,"task":task,"arm":arm,"test":{"terminal":{
                        "loss":5-.2*int(arm[1])-.3*int(arm[2]),"accuracy":.1,"component_accuracy":[.2]*3}}})
        output,_=comparisons(runs,[{"panel":1},{"panel":2}],self.cfg)
        self.assertEqual(sum(row["family"]=="secondary" for row in output),11)
        primary=next(row for row in output if row["family"]=="primary")
        self.assertEqual(primary["n"],2)
        self.assertEqual(primary["bootstrap_low"],primary["gain"])
        self.assertEqual(next(row["n"] for row in output if row["task"]=="B-nc" and row["effect"]=="optimizer"),1)
        curve=[{"step":i*200,"training_seconds":3*i,"validation":{"accuracy":a}}
               for i,a in enumerate((.79,.81,.83,.9,.98))]
        v={ (row["threshold"],row["consecutive"]):row for row in attainment(curve,self.cfg)}
        self.assertEqual(v[.8,3]["observed_step"],600)
        self.assertFalse(v[.9,3]["event"])


if __name__=="__main__":
    unittest.main()
