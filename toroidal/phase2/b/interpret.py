"""Post-hoc alignment, class probes and fixed-weight bracket interventions."""

import numpy as np
import torch

from .data import load_partition
from .metrics import evaluate, phase_traces
from .protocol import build_model, checkpoints
from .runner import checkpoint_path, packet


def affine_readout(x,y,test):
    scaled=np.column_stack((x,np.ones(len(x))))
    coefficients=np.linalg.lstsq(scaled,y,rcond=None)[0]
    predicted=np.column_stack((test,np.ones(len(test))))@coefficients
    return predicted


def token_alignment(weights, coordinates, fit, held):
    fit_x=weights[fit]
    fit_y=coordinates[fit]
    x_c=fit_x.mean(axis=0)
    y_c=fit_y.mean(axis=0)
    x,y=fit_x-x_c,fit_y-y_c
    u,s,vt=np.linalg.svd(x.T@y,full_matrices=False)
    denom=np.square(x).sum()
    scale=s.sum()/denom if denom>0 else 0.
    prediction=scale*(weights[held]-x_c)@(u@vt)+y_c
    target=coordinates[held]
    affine=affine_readout(fit_x,fit_y,weights[held])
    return {"affine_rmse":float(np.sqrt(np.square(affine-target).mean())),
            "similarity_rmse":float(np.sqrt(np.square(prediction-target).mean())),
            "constant_rmse":float(np.sqrt(np.square(y_c-target).mean())),
            "fit_tokens":len(fit),"held_out_tokens":len(held)}


def prototypes(train,y,validation,z,classes):
    clean,within,between=[],[],[]
    for j,n in enumerate(classes):
        counts=np.bincount(y[:,j],minlength=n)
        if not counts.all():
            raise ValueError("Probe fit split is missing a planned class")
        sums=np.zeros((n,train.shape[1]))
        np.add.at(sums,y[:,j],train)
        center=sums/counts[:,None]
        distance=np.square(validation[:,None]-center).sum(axis=-1)
        clean.append(distance.argmin(axis=-1)==z[:,j])
        within.append(float(np.sqrt(np.square(train-center[y[:,j]]).sum(axis=1).mean())))
        separation=np.linalg.norm(center[:,None]-center,axis=-1)
        between.append(float(np.median(separation[np.triu_indices(n,1)])))
    return {"validation_joint_accuracy":float(np.stack(clean).all(axis=0).mean()),
            "validation_component_accuracy":[float(values.mean()) for values in clean],
            "train_within_class_rms":within,"train_between_class_centroid_median":between}


@torch.inference_mode()
def alignment_run(root, manifest, run, splits, tokens):
    path=root/"runs"/run["run_id"]/run["attempt"]
    model=build_model(run).double()
    probe=manifest["data"]["probe_tokens"]
    train,val=(splits[run["task"]][part] for part in ("train","validation"))
    alignments,classes=[],[]
    for step in sorted(checkpoints(run,manifest["config"])|{run["best"]["step"]}):
        saved=packet(checkpoint_path(path,step))
        model.load_state_dict(saved["model"])
        for name,table in zip(("left","right"),model.tables,strict=True):
            info=token_alignment(table.numpy(),tokens,probe["fit"],probe["held_out"])
            alignments.append({"run_id":run["run_id"],"task":run["task"],"group":run["group"],
                               "seed":run["seed"],"step":step,"role":name,**info})
        a=model.group.product(model.left(train[0][:,0]),model.right(train[0][:,1])).numpy()
        b=model.group.product(model.left(val[0][:,0]),model.right(val[0][:,1])).numpy()
        info=prototypes(a,train[1].numpy(),b,val[1].numpy(),run["classes"])
        post=dict.fromkeys(info)
        if step in (run["steps"],run["best"]["step"]):
            post_a=phase_traces(model,train[0])[0][-1].numpy()
            post_b=phase_traces(model,val[0])[0][-1].numpy()
            post=prototypes(post_a,train[1].numpy(),post_b,val[1].numpy(),run["classes"])
        info.update({f"post_processor_{key}":val for key,val in post.items()})
        classes.append({"run_id":run["run_id"],"task":run["task"],"group":run["group"],
                        "seed":run["seed"],"step":step,**info})
    return alignments,classes


@torch.inference_mode()
def remove_brackets(root,run,test,validation):
    model=build_model(run)
    results=[]
    for endpoint in ("terminal","best"):
        step=run[endpoint]["step"]
        saved=packet(checkpoint_path(root/"runs"/run["run_id"]/run["attempt"],step))
        model.load_state_dict(saved["model"])
        for split,data in (("validation",validation),("test",test)):
            intact=evaluate(model,data,detailed=True)
            disabled=evaluate(model,data,use_bracket=False,detailed=True)
            pairs=data[0]
            agreement=(torch.stack([a.argmax(dim=-1)==b.argmax(dim=-1)
                                    for a,b in zip(model(pairs),model(pairs,False),strict=True)]).all(dim=0))
            results.append({**{k:run[k] for k in ("run_id","task","group","seed","d")},
                            "split":split,"endpoint":endpoint,"step":step,
                            "intact_loss":intact["loss"],"disabled_loss":disabled["loss"],
                            "intact_accuracy":intact["accuracy"],"disabled_accuracy":disabled["accuracy"],
                            "exact_prediction_agreement":agreement.float().mean().item()})
    return results


def measure(root,manifest,runs):
    device=torch.device("cpu")
    splits={task:{name:load_partition(root,name,task,device) for name in ("train","validation","test")}
            for task in manifest["config"]["tasks"]}
    tokens=np.load(root/"data/vocabulary.npy")
    alignment,concentration,intervention=[],[],[]
    for row in runs:
        a,b=alignment_run(root,manifest,row,splits,tokens)
        alignment.extend(a)
        concentration.extend(b)
        key=row["task"]
        intervention.extend(remove_brackets(root,row,splits[key]["test"],splits[key]["validation"]))
    return alignment,concentration,intervention
