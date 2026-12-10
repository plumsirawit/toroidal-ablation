"""Gate 0 algebra, optimizer, categorical oracle, and continuation regressions."""

from copy import deepcopy
import gzip
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from toroidal.attempt2.protocol import batch_digest
from toroidal.attempt2.train import runtime
from toroidal.phase2.b.data import CLASSES, OFFSETS, make_dataset, fit_data, labels, split_pairs, vocabulary
from toroidal.phase2.b.group import GROUPS
from toroidal.phase2.b.model import loss_for
from toroidal.phase2.b.optimization import Engine, IntrinsicAdam, update
from toroidal.phase2.b.protocol import CONFIG, batch_order, build_model, plan, read_json, spec
from toroidal.phase2.b.runner import Recorder, fit_group, packet, resume_point, run_interval


def close(left,right,rtol=0.,atol=0.):
    if isinstance(left,dict):
        if left.keys()!=right.keys():
            raise AssertionError("State keys differ")
        for key in left:
            close(left[key],right[key],rtol,atol)
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True):
            close(a,b,rtol,atol)
    elif isinstance(left,torch.Tensor):
        torch.testing.assert_close(left,right,rtol=rtol,atol=atol)
    elif left!=right:
        raise AssertionError((left,right))


class BranchBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime(torch.device("cpu"))

    def setUp(self):
        self.c=read_json(CONFIG)

    def test_group_identities_and_matrices(self):
        rng=torch.Generator().manual_seed(241219)
        for name,group in GROUPS.items():
            a,b,c=torch.randn((3,90,group.dimensions),dtype=torch.float64,generator=rng)
            p=group.product
            error=(p(p(a,b),c)-p(a,p(b,c))).abs().max().item()
            self.assertLess(error,4e-14)
            close(p(a,group.inverse(a)),group.identity(a),atol=2e-15)
            close(p(a,group.identity(a)),a)
            close(group.log(group.exp(a)),a)
            commutator=p(p(p(a,b),-a),-b)
            expected=torch.zeros_like(a)
            if group.rank:
                expected[:,2*group.rank]=group.central_bracket(a,b)
                self.assertGreater(expected.norm().item(),0.)
            close(commutator,expected,atol=4e-14)
            if name=="H3xR2":
                close(p(a,b)[:,3:],(a+b)[:,3:])
            print(f"{name} FP64 maximum associativity error {error:.3g}",flush=True)
        def matrix(t):
            x,y,z=t.unbind(dim=-1)
            m=torch.eye(3,dtype=t.dtype).repeat(len(t),1,1)
            m[:,0,1],m[:,1,2],m[:,0,2]=x,y,z+.5*x*y
            return m
        group=GROUPS["H3"]
        a,b=torch.randn((2,60,3),dtype=torch.float64,generator=rng)
        close(matrix(group.product(a,b)),matrix(a)@matrix(b),atol=4e-14)
        x=torch.tensor([1.,0.,0.],dtype=torch.float64)
        y=torch.tensor([0.,1.,0.],dtype=torch.float64)
        close(group.product(x,y)-group.product(y,x),torch.tensor([0.,0.,1.],dtype=torch.float64))

    def test_split_plan_and_oracles(self):
        tokens=vocabulary(self.c["vocabulary_seed"])
        partitions, coverage=split_pairs(tokens,self.c["split_seed"])
        all_pairs=np.concatenate(list(partitions.values()))
        self.assertEqual(len(np.unique(all_pairs,axis=0)),15625)
        sets=[{tuple(sorted(pair)) for pair in pairs} for pairs in partitions.values()]
        self.assertFalse(any(a&b for i,a in enumerate(sets) for b in sets[i+1:]))
        self.assertGreater(len(coverage),0)
        rows=plan(self.c)
        self.assertEqual(len({r["run_id"] for r in rows}),120)
        for task,classes in CLASSES.items():
            vals=labels(tokens,partitions["train"],task)
            for j,n in enumerate(classes):
                self.assertEqual(len(np.unique(vals[:,j])),n)
            y=torch.tensor(labels(tokens,all_pairs,task))
            changed=(y != torch.tensor(labels(tokens,all_pairs[:,::-1],task))).any(dim=1)
            self.assertEqual(bool(changed.any()),task=="B-nc")
            oracle_groups=("R3","R5") if task=="B-add" else ("H3","H3xR2","H5")
            for name in oracle_groups:
                m=build_model(spec(self.c,task,name,1103)).double()
                dims=(0,2,4) if name=="H5" else (0,1,2)
                coords=torch.zeros((125,m.group.dimensions),dtype=torch.float64)
                coords[:,dims]=torch.tensor(tokens,dtype=torch.float64)
                if task=="B-nc":
                    coords[:,dims[2]]*=.5
                with torch.no_grad():
                    for table in m.tables:
                        table.copy_(coords)
                    for block in m.blocks:
                        block.output.weight.zero_()
                    for j,head in enumerate(m.heads):
                        cls=torch.arange(classes[j],dtype=torch.float64)-OFFSETS[task][j]
                        head.weight.zero_()
                        head.weight[:,dims[j]]=4*cls*(2 if task=="B-nc" and j==2 else 1)
                        head.bias.copy_(-2*cls.square())
                    prediction=torch.stack([z.argmax(dim=1) for z in m(torch.tensor(all_pairs))],dim=1)
                close(prediction,y)
        for task in CLASSES:
            for d in (3,5):
                self.assertEqual(len({r["parameter_count"] for r in rows if r["task"]==task and r["d"]==d}),1)
        print("Exact categorical oracles checked over all 15,625 pairs for five task/group pairings.",flush=True)

    def test_left_gradient_ad_and_finite_difference(self):
        pairs=torch.tensor([[0,4],[0,4],[14,4],[0,7],[10,7]])
        y=torch.tensor([[0,1,7],[1,2,6],[4,3,2],[2,3,14],[8,2,22]])
        for name in GROUPS:
            m=build_model(spec(self.c,"B-nc",name,1103)).double()
            inputs=m.tables
            loss=loss_for(m(pairs),y)
            storage=torch.autograd.grad(loss,inputs)
            zero=[torch.zeros_like(x,requires_grad=True) for x in inputs]
            def perturbed(deltas):
                a,b=[m.group.product(g,delta) for g,delta in zip(inputs,deltas,strict=True)]
                return loss_for(m.from_latent(m.group.product(a[pairs[:,0]],b[pairs[:,1]])),y)
            exact=torch.autograd.grad(perturbed(zero),zero)
            analytic=[m.group.left_gradient(p,g) for p,g in zip(inputs,storage,strict=True)]
            close(exact,analytic,atol=2e-15)
            close(analytic[0][1],torch.zeros_like(analytic[0][1]))
            directions=[torch.randn(g.shape,dtype=torch.float64,generator=torch.Generator().manual_seed(i))
                        for i,g in enumerate(inputs)]
            h=1e-5
            finite=(perturbed([h*v for v in directions])-perturbed([-h*v for v in directions]))/(2*h)
            expected=sum((a*v).sum() for a,v in zip(analytic,directions,strict=True))
            error=abs(finite-expected).item()
            self.assertLess(error,1e-8)
            print(f"{name} FP64 centered directional gradient discrepancy {error:.3g}",flush=True)

    def test_full_abelian_adam_and_unused_rows(self):
        cpu=torch.device("cpu")
        args=spec(self.c,"B-nc","R3",1103)
        first=build_model(args).double()
        ordinary=deepcopy(first)
        tangent=IntrinsicAdam(first,self.c,cpu,force_tangent=True)
        other=IntrinsicAdam(ordinary,self.c,cpu)
        pairs=torch.tensor([[i%4,(i//2)%7] for i in range(40)])
        y=torch.tensor([[i%9,i%9,i%25] for i in range(40)])
        for step in range(30):
            idx=torch.arange(20)%8+(0 if step<2 else 20)
            update(first,tangent,(pairs,y),idx)
            other.zero_grad()
            predictions=ordinary.from_latent(ordinary.left(pairs[idx,0])+ordinary.right(pairs[idx,1]))
            loss_for(predictions,y[idx]).backward()
            other.adam.step()
            close(first.state_dict(),ordinary.state_dict(),rtol=2e-13,atol=2e-14)
            close(tangent.state_dict(),other.state_dict(),rtol=2e-13,atol=2e-14)
        self.assertEqual({int(v["step"]) for v in tangent.state_dict()["state"].values()},{30})
        self.assertFalse(torch.equal(tangent.adam.state[tangent.increments[0]]["exp_avg"][0],
                                     torch.zeros_like(first.left.weight[0])))
        print("30 FP64 zero-bracket full-network updates matched dense Adam within atol=2e-14, rtol=2e-13.",flush=True)

    def test_memorization_and_fit_label_isolation(self):
        tokens=vocabulary(self.c["vocabulary_seed"])
        splits,_=split_pairs(tokens,self.c["split_seed"])
        cpu=torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            make_dataset(root,self.c,include_test=False)
            self.assertFalse((root/"data/test.npz").exists())
            self.assertEqual(set(fit_data(root,"B-add",cpu)),{"train","validation"})
        selected=np.random.default_rng(241213).choice(len(splits["train"]),32,replace=False)
        x=splits["train"][selected[:12]]
        for task in CLASSES:
            data=torch.tensor(x),torch.tensor(labels(tokens,x,task))
            for name in GROUPS:
                m=build_model(spec(self.c,task,name,1103))
                opt=IntrinsicAdam(m,self.c,cpu)
                index=torch.arange(len(x))
                for _ in range(2000):
                    value=update(m,opt,data,index)
                pred=torch.stack([a.argmax(dim=1) for a in m(data[0])],dim=1)
                self.assertTrue(torch.isfinite(value).all().item())
                self.assertEqual(float((pred==data[1]).all(dim=1).float().mean()),1.,(task,name))
        print("All ten task/group variants memorized the same 12 train-only pairs.",flush=True)

    def resume_case(self,device,mode):
        c={**self.c,"steps":240,"log_every":40,"milestones":[0,120,240],"probe_pairs":6}
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            data=make_dataset(p,c,False)
            for name in ("R3","H3"):
                s=spec(c,"B-nc",name,1103)
                original={"config":c,"data":data,"source_revision":"test","freeze_id":"test",
                          "batch_hashes":{"1103":{"240":batch_digest(batch_order(c,data["partitions"]["train"]["size"],1103,240))}}}
                fit_group(p,p/"full",[(s,None)],c,original,device,mode)
                handler=Recorder.log
                def stop(rec,step,*args):
                    ok=handler(rec,step,*args)
                    if step==120:
                        raise InterruptedError("test")
                    return ok
                with patch.object(Recorder,"log",stop),self.assertRaises(InterruptedError):
                    fit_group(p,p/"resume",[(s,None)],c,original,device,mode)
                point=resume_point(p/"resume"/s["run_id"])
                fit_group(p,p/"resume",[(s,point)],c,original,device,mode)
                a,b=[packet(p/path/s["run_id"]/attempt/"checkpoints/000240.pt")
                     for path,attempt in (("full","attempt-001"),("resume","attempt-002"))]
                for field in ("model","adam","best_validation"):
                    close(a[field],b[field])
        print(f"{device} {mode} 120/240-step resume reproduced weights, moments and validation exactly.",flush=True)

    def test_cpu_resume(self):
        self.resume_case(torch.device("cpu"),"eager")

    def test_width_preserving_horizon_continuation(self):
        c={**self.c,"steps":120,"log_every":40,"milestones":[0,120],"probe_pairs":6,
           "diagnostic":{**self.c["diagnostic"],"additional_milestones":[240]}}
        device=torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            data=make_dataset(root,c,False)
            s=spec(c,"B-add","H3",1103)
            extended=spec(c,"B-add","H3",1103,final_step=240)
            orders={n:batch_order(c,data["partitions"]["train"]["size"],1103,n) for n in (120,240)}
            close(orders[120],orders[240][:120])
            original={"config":c,"data":data,"source_revision":"test","freeze_id":"test",
                      "batch_hashes":{"1103":{str(n):batch_digest(v) for n,v in orders.items()}}}
            fit_group(root,root/"main",[(s,None)],c,original,device,"eager")
            old=resume_point(root/"main"/s["run_id"])
            fit_group(root,root/"branch",[(extended,old)],c,original,device,"eager")
            fit_group(root,root/"full",[(extended,None)],c,original,device,"eager")
            for key in ("model","adam","best_validation"):
                a,b=[packet(root/name/s["run_id"]/"attempt-001/checkpoints/000240.pt")[key]
                     for name in ("branch","full")]
                close(a,b)
        print("Width-preserving continuation reproduced the longer trajectory exactly.",flush=True)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda_graph_independent_trajectories_and_resume(self):
        cuda=torch.device("cuda")
        runtime(cuda)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=make_dataset(root,self.c,False)
            data=fit_data(root,"B-nc",cuda)["train"]
            for name in ("R3","H5"):
                reference,graphs,orders=[],[],[]
                for seed in (1103,1129):
                    r=spec(self.c,"B-nc",name,seed,512 if name=="H5" else 128)
                    orders.append(batch_order(self.c,source["partitions"]["train"]["size"],seed,360).to(cuda))
                    e,g=[build_model(r,cuda) for _ in range(2)]
                    reference.append(Engine(e,IntrinsicAdam(e,self.c,cuda),data,cuda,"eager",10))
                    graphs.append(Engine(g,IntrinsicAdam(g,self.c,cuda),data,cuda,"graph",10))
                streams=[torch.cuda.Stream() for _ in graphs]
                actual=run_interval(graphs,streams,orders,0,360,[True,True],cuda)
                for i,(e,g) in enumerate(zip(reference,graphs,strict=True)):
                    expected=e.run(orders[i]).detach().cpu().numpy()
                    np.testing.assert_array_equal(actual[i],expected)
                    close(e.model.state_dict(),g.model.state_dict())
                    close(e.optimizer.state_dict(),g.optimizer.state_dict())
                self.assertFalse(torch.equal(graphs[0].model.left.weight,graphs[1].model.left.weight))
                print(f"{name} CUDA 360-step two-stream vs eager largest discrepancy 0",flush=True)
        self.resume_case(cuda,"graph")


if __name__=="__main__":
    unittest.main()
