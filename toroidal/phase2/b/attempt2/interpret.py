"""Train-only probes and frozen-weight bracket ablations on matched examples."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from toroidal.phase2.b.group import GROUPS
from toroidal.phase2.b.interpret import token_alignment
from toroidal.phase2.b.runner import checkpoint_path, packet
from .data import FITTING, bilinear, fit_partition
from .protocol import build_model


PROBE_STEPS = (0,1000,5000,10000,20000,30000)
INTERVENTIONS = {"native":(True,True),"remove_fusion":(False,True),
                 "remove_residuals":(True,False),"remove_all":(False,False)}


def select_detailed(runs, n_first):
    selected = {}
    for row in runs:
        if row["panel"]<=n_first:
            selected.setdefault(row["run_id"],[]).append("first_eight")
    for key in sorted({(r["task"],r["arm"]) for r in runs}):
        pool = sorted((r for r in runs if (r["task"],r["arm"])==key),
                      key=lambda r:(r["best"]["validation"]["loss"],r["panel"]))
        for index,label in ((0,"best_validation"),((len(pool)-1)//2,"lower_median_validation"),(-1,"worst_validation")):
            selected.setdefault(pool[index]["run_id"],[]).append(label)
    return selected


def norm(x):
    return float(torch.linalg.vector_norm(x))


def stats(x):
    array = np.asarray(x,dtype=np.float64)
    return {"mean":float(array.mean()),"rms":float(np.sqrt(np.mean(array**2))),
            "q05":float(np.quantile(array,.05)),"q50":float(np.quantile(array,.5)),"q95":float(np.quantile(array,.95)),
            "positive_fraction":float((array>0).mean())}


def uncertainty(actual,prediction):
    return float(np.sqrt(np.square(actual-prediction).mean()))


def predict(x,y,new_x):
    design = np.column_stack((np.ones(len(x)),x))
    fit = np.linalg.lstsq(design,y,rcond=None)[0]
    return np.column_stack((np.ones(len(new_x)),new_x))@fit


def correlation(a,b):
    if np.std(a)==0 or np.std(b)==0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def relation(r, tokens, probes, parts):
    train,val = (parts[name] for name in FITTING)
    t_pairs,v_pairs = (probes[name][0].numpy() for name in FITTING)
    actual_train = bilinear(tokens,t_pairs,r["task"])
    actual_val = bilinear(tokens,v_pairs,r["task"])
    fit = predict(train["brackets"][:,:1],actual_train,val["brackets"][:,:1])
    train_simple,val_simple = (parts[name]["fusion_additive"] for name in FITTING)
    train_full = np.column_stack((train_simple,train["brackets"]))
    val_full = np.column_stack((val_simple,val["brackets"]))
    train_logits,val_logits = train["central_logits"],val["central_logits"]
    return {"validation_bracket_correlation":correlation(val["brackets"][:,0],actual_val),
            "validation_bracket_fit_rmse":uncertainty(actual_val,fit),
            "validation_constant_rmse":uncertainty(actual_val,actual_train.mean()),
            "validation_central_logit_additive_rmse":uncertainty(val_logits,predict(train_simple,train_logits,val_simple)),
            "validation_central_logit_augmented_rmse":uncertainty(val_logits,predict(train_full,train_logits,val_full))}


def local_jacobians(model, before, dtype):
    result = []
    for block,x in zip(model.blocks,before,strict=True):
        def residual(state):
            return model.group.product(state,block.output(F.relu(block.input(state))))
        j = torch.func.vmap(torch.func.jacrev(residual))(x.to(dtype))
        result.append(torch.linalg.svdvals(j).detach().numpy())
    return np.stack(result)


def optimizer_probe(model, saved, row):
    geo = GROUPS["H3xR2"]
    groups = saved["adam"]["param_groups"]
    moments = saved["adam"]["state"]
    records = {}
    for i,group in enumerate(groups):
        rows = [moments[key] for key in group["params"] if key in moments]
        records[f"adam_{i}_first_norm"] = float(sum(norm(m["exp_avg"])**2 for m in rows)**.5)
        records[f"adam_{i}_second_norm"] = float(sum(norm(m["exp_avg_sq"])**2 for m in rows)**.5)
    for j,(table,key) in enumerate(zip(model.tables,groups[1]["params"],strict=True)):
        if saved["last_tangent_increment"]:
            direction = saved["last_tangent_increment"][j]
        elif key in moments:
            m = moments[key]
            config = saved["config"]
            beta1,beta2 = config["betas"]
            t = int(m["step"])
            direction = -config["lr"]*(m["exp_avg"]/(1-beta1**t))/(
                (m["exp_avg_sq"]/(1-beta2**t)).sqrt()+config["eps"])
        else:
            direction = torch.zeros_like(table)
        bracket = .5*geo.central_bracket(table,direction) if row["O"] else torch.zeros_like(direction[:,2])
        delta = direction.clone()
        delta[:,2] += bracket
        records[f"table_{j}_optimizer_basis_update_norm"] = norm(direction)
        records[f"table_{j}_coordinate_update_norm"] = norm(delta)
        for key,value in stats(bracket).items():
            records[f"table_{j}_optimizer_bracket_{key}"] = value
    return records


def metrics(logits,y):
    pred = torch.stack([v.argmax(dim=-1) for v in logits],dim=1)
    acc = (pred==y).float()
    margins = []
    for j,z in enumerate(logits):
        yz = z.gather(1,y[:,j,None]).squeeze(1)
        margins.append(float((yz-z.scatter(1,y[:,j,None],-torch.inf).max(dim=1).values).mean()))
    return {"loss":float(torch.stack([F.cross_entropy(z,y[:,j]) for j,z in enumerate(logits)]).mean()),
            "joint_accuracy":float(acc.prod(dim=1).mean()),"component_accuracy":acc.mean(dim=0).tolist(),
            "margin":margins,"component_logit_rms":[stats(v)["rms"] for v in logits]},pred


def intervention(model, identity, endpoint, probes):
    output = []
    with torch.no_grad():
        for split,(x,y) in probes.items():
            original = None
            for name,(fusion,residual) in INTERVENTIONS.items():
                states,_,_ = model.trace(x,fusion,residual)
                logits = tuple(head(states[-1]) for head in model.heads)
                measures,pred = metrics(logits,y)
                if original is None:
                    original=(logits,measures,pred,states)
                native,native_metrics,native_pred,native_states = original
                if not model.forward_factor:
                    assert all(torch.equal(a,b) for a,b in zip(native,logits,strict=True))
                agreement = (native_pred==pred).all(dim=1).float().mean().item()
                output.append({**identity,"endpoint":endpoint,"split":split,"intervention":name,
                               **measures,"loss_increase":measures["loss"]-native_metrics["loss"],
                               "joint_accuracy_drop":native_metrics["joint_accuracy"]-measures["joint_accuracy"],
                               "component_accuracy_drop":[a-b for a,b in zip(native_metrics["component_accuracy"],
                                                                            measures["component_accuracy"],strict=True)],
                               "prediction_agreement":agreement,"state_difference_rms":[stats(a-b)["rms"]
                                   for a,b in zip(native_states,states,strict=True)]})
    return output


def inspect(job):
    root,run,panel,reasons,out = job
    torch.set_num_threads(1)
    model = build_model(run)
    path = root/"runs"/run["run_id"]/run["attempt"]
    data = {name:fit_partition(root,run["panel"],name,run["task"],torch.device("cpu")) for name in FITTING}
    probes = {name:tuple(a[panel["probes"][name]] for a in data[name]) for name in FITTING}
    tokens = np.load(root/"data"/f"panel-{run['panel']:03d}"/"vocabulary.npy")
    identity = {key:run[key] for key in ("run_id","panel","task","arm","F","O")}
    selected = bool(reasons)
    alignment,mechanism,ablations = [],[],[]
    requested = set(PROBE_STEPS) & {int(p.stem) for p in (path/"checkpoints").glob("*.pt")}
    for step in sorted(requested|{run["terminal"]["step"],run["best"]["step"]}):
        saved = packet(checkpoint_path(path,step))
        model.load_state_dict(saved["model"])
        detail = {}
        with torch.no_grad():
            updates = optimizer_probe(model,saved,run)
            for i,table in enumerate(model.tables):
                p = panel["token_probe"]
                fit = token_alignment(table.numpy(),tokens,p["fit"],p["held_out"])
                alignment.append({**identity,"step":step,"table":i,**fit})
                detail[f"embedding_{i}"] = table.numpy().copy()
        per_split = {}
        for split,(x,y) in probes.items():
            with torch.no_grad():
                states,left,right = model.trace(x)
                logits = tuple(head(states[-1]) for head in model.heads)
                a = (left[0]+right[0]).numpy()
                brackets = torch.stack([.5*model.group.central_bracket(l,r) for l,r in zip(left,right,strict=True)],dim=1)
                residual_center = torch.stack([(l+r)[:,2] if j==0 else r[:,2]
                                              for j,(l,r) in enumerate(zip(left,right,strict=True))],dim=1)
                per_split[split] = {"brackets":brackets.numpy(),"fusion_additive":a,"central_logits":logits[2].numpy()}
                values,prediction = metrics(logits,y)
                summary = {**identity,"step":step,"split":split,"selected":selected,"selection":";".join(reasons),
                           "probe_joint_accuracy":values["joint_accuracy"],"probe_component_accuracy":values["component_accuracy"],
                           "component_margin":values["margin"],"component_logit_rms":values["component_logit_rms"],**updates}
                for j,z in enumerate(states):
                    summary[f"stage_{j}_coordinate_rms"] = z.square().mean(dim=0).sqrt().tolist()
                    summary[f"stage_{j}_state_rms"] = stats(z)["rms"]
                    for key,value in stats(brackets[:,j]).items():
                        summary[f"stage_{j}_bracket_{key}"] = value
                    summary[f"stage_{j}_additive_central_rms"] = stats(residual_center[:,j])["rms"]
                for j,t in enumerate(model.tables):
                    summary[f"table_{j}_coordinate_rms"] = t.square().mean(dim=0).sqrt().tolist()
                    summary[f"table_{j}_coordinate_mean"] = t.mean(dim=0).tolist()
                    summary[f"table_{j}_coordinate_min"] = t.amin(dim=0).tolist()
                    summary[f"table_{j}_coordinate_max"] = t.amax(dim=0).tolist()
                if selected:
                    singular = local_jacobians(model,states[:-1],torch.float32)
                    detail[f"{split}_jacobian_singular"] = singular
                    detail[f"{split}_probe_pairs"] = x.numpy()
                    detail[f"{split}_targets"] = y.numpy()
                    detail[f"{split}_predictions"] = prediction.numpy()
                    detail[f"{split}_states"] = np.stack([z.numpy() for z in states])
                    detail[f"{split}_brackets"] = brackets.numpy()
                    summary["local_jacobian_singular_median"] = np.median(singular,axis=1).tolist()
                else:
                    summary["local_jacobian_singular_median"] = None
            x,y = probes[split]
            training_loss = torch.stack([F.cross_entropy(v,y[:,j]) for j,v in enumerate(model(x))]).mean()
            gradients = torch.autograd.grad(training_loss,model.tables)
            for j,(table,g) in enumerate(zip(model.tables,gradients,strict=True)):
                with torch.no_grad():
                    tangent = GROUPS["H3xR2"].left_gradient(table,g)
                    summary[f"table_{j}_coordinate_gradient_norm"] = norm(g)
                    summary[f"table_{j}_tangent_gradient_norm"] = norm(tangent)
            mechanism.append(summary)
        result = relation(run,tokens,probes,per_split)
        for row in mechanism[-2:]:
            row.update({key:value if row["split"]=="validation" else None for key,value in result.items()})
        if selected:
            np.savez_compressed(out/f"{run['run_id']}-step{step:06d}.npz",**detail)
        for endpoint in ("terminal","best"):
            if run[endpoint]["step"]==step:
                ablations.extend(intervention(model,{**identity,"step":step},endpoint,probes))
    return alignment,mechanism,ablations


def run_probes(root, manifest, runs, out, workers):
    root,out = Path(root),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    panel = {p["panel"]:p for p in manifest["panels"]}
    selections = select_detailed(runs,manifest["config"]["detailed_first_panels"])
    jobs = [(root,row,panel[row["panel"]],selections.get(row["run_id"],[]),out) for row in runs]
    tables = ([],[],[])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(inspect,jobs,chunksize=2):
            for dest,rows in zip(tables,results,strict=True):
                dest.extend(rows)
    return (*tables,selections)
