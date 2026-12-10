"""Harmonic, phase, classifier, winding and degree analyses from saved states."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy import fft
import torch

from toroidal.attempt2.analyze import write_csv
from toroidal.data import examples
from toroidal.model import periodic_features
from .analyze import read_curve
from .model import degree_block
from .protocol import create_model, read_json, write_json
from .runner import packet, step_path


def wrap(values):
    return (values + .5) % 1. - .5


def token_spectra(values, config, seed_key):
    tokens = np.arange(97)
    h = np.arange(1,config["harmonics"]+1)[:,None]
    angles = np.exp(2j*np.pi * h * values[:,None,:])
    spectrum = np.abs(fft.fft(angles,axis=-1)/97)
    seed = int.from_bytes(hashlib.sha256(f"{seed_key}:{config['null_seed']}".encode()).digest()[:8],"little")
    rng = np.random.default_rng(seed)
    n = config["null_permutations"]
    null = np.empty((n,3))
    for i in range(0,n,16):
        orders = np.stack([[rng.permutation(97) for _ in range(min(16,n-i))] for _ in range(2)])
        shuffled = np.take_along_axis(angles[:,None],orders[:,:,None,:],axis=-1)
        c = np.abs(fft.fft(shuffled,axis=-1)[...,1:]/97)
        null[i:i+c.shape[1],:2] = c.max(axis=(2,3)).T
        null[i:i+c.shape[1],2] = np.minimum(*c).max(axis=(1,2))
    shared = np.minimum(*spectrum)
    locations = [np.unravel_index(np.argmax(s[:,1:]),s[:,1:].shape) for s in (*spectrum,shared)]
    peaks = [float(s[hi,ri+1]) for s,(hi,ri) in zip((*spectrum,shared),locations,strict=True)]
    rows, offsets, residuals, branches = [], [], [], []
    for i in range(2):
        fits = []
        for hi,ri in (locations[i],locations[2]):
            harmonic, frequency = hi+1,ri+1
            deviations = harmonic*values[i]-frequency*tokens/97
            offset = np.angle(np.exp(2j*np.pi*deviations).mean())/(2*np.pi)
            ideal = (frequency*tokens/97+offset)%1
            errors = wrap(harmonic*values[i]-ideal)
            branch = np.rint(harmonic*values[i]-ideal-errors).astype(int)%harmonic
            fits.append((offset,errors,branch))
        offsets.append([result[0] for result in fits])
        residuals.append([result[1] for result in fits])
        branches.append([result[2] for result in fits])
        rows.append({"table":("A","B")[i],"maximum":peaks[i],"h":int(locations[i][0])+1,
                     "r":int(locations[i][1])+1,"zero_frequency_at_h":float(spectrum[i,locations[i][0],0]),
                     "p_table_max":float((1+(null[:,i]>=peaks[i]).sum())/(1+n)),
                     "shared":peaks[2],"shared_h":int(locations[2][0])+1,"shared_r":int(locations[2][1])+1,
                     "p_shared_max":float((1+(null[:,2]>=peaks[2]).sum())/(1+n)),
                     "phase_offset":fits[0][0],"harmonic_residual_median":float(np.median(abs(fits[0][1]))),
                     "shared_residual_median":float(np.median(abs(fits[1][1]))),
                     "branch_count":int(len(np.unique(fits[0][2]))),
                     "ordered_sample_winding":float(wrap(np.roll(values[i],-1)-values[i]).sum())})
    return {"coherence":spectrum,"max_permutation_null":null,"phase_offsets":offsets,
            "phase_residuals":residuals,"branch_assignments":branches,"embeddings":values},rows


def spectral_run(job):
    root,out,run,config=job
    torch.set_num_threads(1)
    folder=root/"runs"/run["run_id"]/run["attempt"]
    rows=[]
    for step in sorted(set(config["milestones"])|{run["best"]["step"],run["terminal"]["step"]}):
        state=packet(step_path(folder,step))
        values=np.stack([state["model"][f"encoder_{table}.weight"][:,0].numpy()
                         for table in ("a","b")]).astype(np.float64)
        if run["k"]:
            arrays,summary=token_spectra(values,config["interpretability"],f"{run['run_id']}:{step}")
        else:
            centered=values-values.mean(axis=-1,keepdims=True)
            power=abs(fft.rfft(centered,axis=-1)[:,1:])**2
            denom=power.sum(axis=1,keepdims=True)
            power=np.divide(power,denom,out=np.zeros_like(power),where=denom!=0)
            arrays={"embeddings":values,"normalized_real_power":power,"zero_real_variance":denom[:,0]==0}
            summary=[{"table":table,"dominant_real_frequency":int(x.argmax())+1 if x.any() else None,
                      "zero_real_variance":bool(not x.any())} for table,x in zip(("A","B"),power,strict=True)]
        name=f"{run['run_id']}-step{step:05d}.npz"
        np.savez_compressed(out/name,**arrays)
        for row in summary:
            fields=("maximum","h","r","zero_frequency_at_h","p_table_max","shared","shared_h","shared_r",
                    "p_shared_max","phase_offset","harmonic_residual_median","shared_residual_median",
                    "branch_count","ordered_sample_winding","dominant_real_frequency","zero_real_variance")
            rows.append({"run_id":run["run_id"],"arm":run["arm"],"seed":run["seed"],"k":run["k"],
                         "step":step,"map_degrees":state["map_degrees"],"table":row["table"],"artifact":name,
                         **{field:row.get(field) for field in fields}})
    return rows


def phase_probe(train,validation,yt,yv,classes,circular,task):
    counts=np.bincount(yt,minlength=classes)
    if circular:
        z=np.exp(2j*np.pi*train)
        by_label=(np.bincount(yt,weights=z.real,minlength=classes)
                  +1j*np.bincount(yt,weights=z.imag,minlength=classes))
        center=by_label/counts
        direction=np.angle(center)/(2*np.pi)
        distance=np.abs(wrap(validation[:,None]-direction))
        errors=distance[np.arange(len(yv)),yv]
        separation=np.abs(wrap(direction[:,None]-direction))
        concentration=np.abs(center)
        validation_z=np.exp(2j*np.pi*validation)
        validation_counts=np.bincount(yv,minlength=classes)
        validation_resultant=(np.bincount(yv,weights=validation_z.real,minlength=classes)
                              +1j*np.bincount(yv,weights=validation_z.imag,minlength=classes))
        validation_concentration=np.divide(abs(validation_resultant),validation_counts,
                                           out=np.full(classes,np.nan),where=validation_counts!=0)
    else:
        direction=np.bincount(yt,weights=train,minlength=classes)/counts
        distance=np.abs(validation[:,None]-direction)
        errors=distance[np.arange(len(yv)),yv]
        separation=abs(direction[:,None]-direction)
        concentration=validation_concentration=np.full(classes,np.nan)
    info={"nearest_train_prototype_validation_accuracy":float((distance.argmin(axis=1)==yv).mean()),
          "validation_error_median":float(np.median(errors)),
          "validation_error_p95":float(np.quantile(errors,.95)),
          "centroid_separation_median":float(np.median(separation[np.triu_indices(classes,1)])),
          "train_class_phase_concentration":float(concentration.mean()) if circular else None,
          "validation_phase_concentration":float(abs(np.exp(2j*np.pi*validation).mean())) if circular else None,
          "ideal_train_frequency":None,"ideal_phase_validation_error_median":None,
          "ideal_phase_validation_fraction_within_half_gap":None}
    if circular and task=="modular":
        scores=fft.fft(by_label)
        frequency=int(abs(scores[1:]).argmax())+1
        offset=np.angle(scores[frequency])/(2*np.pi)
        ideal_error=abs(wrap(validation-frequency*yv/97-offset))
        info.update(ideal_train_frequency=frequency,ideal_phase_validation_error_median=float(np.median(ideal_error)),
                    ideal_phase_validation_fraction_within_half_gap=float((ideal_error<=1/(2*97)).mean()))
    return info,direction,concentration,validation_concentration,errors


def inspect_checkpoint(root,out,run,config,split,step):
    model=create_model(run).double()
    folder=root/"runs"/run["run_id"]/run["attempt"]
    saved=packet(step_path(folder,step))
    model.load_state_dict(saved["model"])
    degrees=saved["map_degrees"]
    train,validation=[examples(split[name],run["task"],torch.device("cpu")) for name in ("train","validation")]
    with torch.no_grad():
        x,y=[model.states(model.embed(group[0]),degrees) for group in (train,validation)]
        logits=model.decoder(periodic_features(y[-1],model.k))
        max_class=logits.argmax(-1)
        dense=torch.linspace(0 if run["k"] else -1.,1.,config["interpretability"]["phase_grid"],
                             dtype=torch.float64).unsqueeze(-1)
        dense_read=model.decoder(periodic_features(dense,model.k)).argmax(-1)
    rows, centers, concentrations, validation_concentrations, errors_by_example=[],[],[],[],[]
    for layer,(a,b) in enumerate(zip(x,y,strict=True)):
        stats,center,concentration,validation_concentration,residuals=phase_probe(
            a.numpy()[:,0],b.numpy()[:,0],train[1].numpy(),validation[1].numpy(),run["classes"],bool(run["k"]),run["task"])
        rows.append({"run_id":run["run_id"],"task":run["task"],"arm":run["arm"],"seed":run["seed"],
                     "step":step,"state_layer":layer,"map_degrees":degrees,"validation_classes_used":max_class.unique().numel(),
                     "dense_decoder_classes_used":dense_read.unique().numel(),"classifier_weight_norm":model.decoder.weight.norm().item(),
                     **stats})
        centers.append(center)
        concentrations.append(concentration)
        validation_concentrations.append(validation_concentration)
        errors_by_example.append(residuals)
    inputs=dense.detach().requires_grad_()
    states=model.states(inputs,degrees)
    mapped,derivatives,errors=[],[],[]
    for i,block in enumerate(model.blocks):
        if run["k"]:
            value=degree_block(block,inputs,degrees[i])
            shift_error=(degree_block(block,inputs+1,degrees[i])-value-degrees[i]).abs().max().item()
        else:
            value=block(inputs)
            shift_error=None
        mapped.append(value.detach().numpy()[:,0])
        derivatives.append(torch.autograd.grad(value.sum(),inputs)[0].detach().numpy()[:,0])
        errors.append(shift_error)
    composed=states[-1]
    derivative=torch.autograd.grad(composed.sum(),inputs)[0].numpy()[:,0]
    composed_shift=(model.states(inputs+1,degrees)[-1]-composed-np.prod(degrees)).abs().max().item() if run["k"] else None
    max_shift_error=max(*errors,composed_shift) if run["k"] else None
    arrays={"grid":dense.numpy()[:,0],"layer_lifts":mapped,"layer_derivatives":derivatives,
            "composed_lift":composed.detach().numpy()[:,0],"composed_derivative":derivative,
            "centroids":np.stack(centers),"validation_states":np.stack([item.numpy()[:,0] for item in y]),
            "train_class_concentrations":np.stack(concentrations),
            "validation_class_concentrations":np.stack(validation_concentrations),
            "validation_prototype_errors":np.stack(errors_by_example),
            "validation_labels":validation[1].numpy(),"dense_decoder_classes":dense_read.numpy()}
    name=f"{run['run_id']}-step{step:05d}.npz"
    np.savez_compressed(out/name,**arrays)
    for row in rows:
        row.update(dense_archive=name,composed_lift_error=composed_shift,
                   maximum_lift_error=max_shift_error,
                   lift_error_within_tolerance=max_shift_error < 1e-7 if run["k"] else None,
                   composed_expansion_max=float(abs(derivative).max()),composed_negative_fraction=float((derivative < 0).mean()),
                   composed_near_flat_fraction=float((abs(derivative)<.01).mean()))
    return rows,arrays


def processor_page(pdf,run,step,arrays):
    fig,axes=plt.subplots(2,3,figsize=(11,6))
    g=arrays["grid"]
    for i,axis in enumerate(axes[0]):
        axis.plot(g,arrays["layer_lifts"][i],lw=1)
        twin=axis.twinx()
        twin.plot(g,arrays["layer_derivatives"][i],color="#a96431",lw=.65,alpha=.7)
        axis.set(title=f"Layer {i+1}",xlabel="Lift coordinate",ylabel="Lift")
        if i==2: twin.set_ylabel("Derivative")
    axes[1,0].plot(g,wrap(arrays["composed_lift"]) if run["k"] else arrays["composed_lift"],lw=.7)
    axes[1,0].set(title="Composed map",xlabel="Input",ylabel="Wrapped output" if run["k"] else "Output")
    axes[1,1].plot(g,arrays["composed_derivative"],color="#a96431",lw=.65)
    axes[1,1].set(title="Composed derivative",xlabel="Input")
    c=arrays["centroids"]
    axes[1,2].scatter(np.arange(c.shape[1]),c[0],s=6,label="Before")
    axes[1,2].scatter(np.arange(c.shape[1]),c[-1],s=6,label="After")
    axes[1,2].legend(frameon=False,fontsize=7)
    axes[1,2].set(title="Train class centroids",xlabel="Class index",ylabel="Phase (turns)" if run["k"] else "Coordinate")
    fig.suptitle(f"{run['run_id']} at step {step:,}")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def search_pages(root,out,runs,spectra):
    covariance=defaultdict(list)
    for row in spectra:
        if row["arm"]=="S00" and row["table"]=="A":
            covariance[row["run_id"]].append(row)
    rows,timing=[],[]
    with PdfPages(out/"degree_selection.pdf") as pdf:
        for run in runs:
            if not run["learned"]:
                continue
            folder=root/"runs"/run["run_id"]
            curve=read_curve(folder/run["curve_path"])
            steps=[p["step"] for p in curve]
            spec=sorted(covariance[run["run_id"]],key=lambda r:r["step"])
            first_harmonic=next((r for r in spec if r["p_shared_max"]<=.05),None)
            fig,axes=plt.subplots(4,3,figsize=(11,9))
            for layer in range(3):
                p=np.asarray([a["selection"]["probabilities"][layer] for a in curve])
                entropy=[a["selection"]["entropy"][layer] for a in curve]
                axes[layer,0].imshow(p.T,aspect="auto",origin="lower",extent=(steps[0],steps[-1],-4.5,4.5),
                                     cmap="viridis",vmin=0,vmax=1)
                axes[layer,0].xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
                axes[layer,0].set(ylabel=f"Layer {layer+1} degree",title="Probability" if not layer else "")
                axes[layer,2].plot(steps,entropy,lw=.9)
                axes[layer,2].set(ylabel="Entropy (nats)",title="Entropy" if not layer else "")
                timing.append({"run_id":run["run_id"],"task":run["task"],"seed":run["seed"],"layer":layer+1,
                               "first_entropy_below_half_nat":next((s for s,h in zip(steps,entropy) if h < .5),None),
                               "terminal_entropy":entropy[-1],
                               "terminal_map_degree":int(p[-1].argmax())-4,
                               "first_shared_harmonic_step":first_harmonic["step"] if first_harmonic else None,
                               "first_shared_h":first_harmonic["shared_h"] if first_harmonic else None,
                               "first_shared_r":first_harmonic["shared_r"] if first_harmonic else None})
            for path in sorted((folder/run["attempt"]/"trajectory").glob("*.npz")):
                with np.load(path) as chunk:
                    m,chosen,L,point=chunk["degrees"],chunk["layer"],chunk["conditional_losses"],int(chunk["step"][-1])
                    for layer in range(3):
                        mask=chosen==layer
                        freq=np.bincount(m[:,layer]+4,minlength=9)/len(m)
                        means=L[mask].mean(axis=0) if mask.any() else [None]*9
                        rows.extend({"run_id":run["run_id"],"step":point,"layer":layer+1,"degree":j-4,
                                     "draw_frequency":float(value),"conditional_loss":None if means[j] is None else float(means[j])}
                                    for j,value in enumerate(freq))
            for layer in range(3):
                subset=[q for q in rows if q["run_id"]==run["run_id"] and q["layer"]==layer+1]
                for degree in range(-4,5):
                    data=[q for q in subset if q["degree"]==degree and q["conditional_loss"] is not None]
                    axes[layer,1].plot([q["step"] for q in data],[q["conditional_loss"] for q in data],
                                      lw=.6,label=str(degree))
                axes[layer,1].set(ylabel="Loss (nats)",title="Conditional loss by degree" if not layer else "")
            axes[3,0].step(steps,[a["map_product"] for a in curve],lw=.9)
            axes[3,0].set(ylabel="MAP product")
            for layer in range(3):
                zeros=[r for r in rows if r["run_id"]==run["run_id"] and r["layer"]==layer+1 and r["degree"]==0]
                axes[3,1].plot([r["step"] for r in zeros],[r["draw_frequency"] for r in zeros],lw=.7)
            axes[3,1].set(ylabel="Empirical degree-zero fraction")
            if spec:
                axes[3,2].plot([r["step"] for r in spec],[r["shared"] for r in spec],marker=".",lw=.8)
                axes[3,2].set(ylabel="Shared harmonic coherence",ylim=(0,1))
            for ax in axes[-1]:
                ax.set_xlabel("Backbone updates")
            fig.suptitle(run["run_id"]+" · MAP and sampled degree diagnostics")
            handles,labels=axes[0,1].get_legend_handles_labels()
            fig.legend(handles,labels,title="Degree in conditional loss plots",
                       loc="lower center",ncol=9,frameon=False,fontsize=8)
            fig.tight_layout(rect=(0,.055,1,1))
            pdf.savefig(fig)
            plt.close(fig)
    write_csv(out/"degree_interval_profiles.csv",rows)
    write_csv(out/"degree_timing.csv",timing)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    torch.set_num_threads(1)
    root=args.root
    config=read_json(root/"manifest.json")["config"]
    split=read_json(root/"split.json")
    runs=read_json(root/"evaluation.json")["runs"]
    out=root/"analysis"
    spectrum_dir=out/"spectra"
    dense_dir=out/"dense"
    for directory in (spectrum_dir,dense_dir):
        directory.mkdir(parents=True,exist_ok=True)
    jobs=[(root,spectrum_dir,r,config) for r in runs if r["task"]=="modular"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        spectra=[row for batch in pool.map(spectral_run,jobs,chunksize=2) for row in batch]
    write_csv(out/"harmonic_spectrum_index.csv",spectra)
    groups=defaultdict(list)
    for run in runs:
        groups[run["task"],run["arm"]].append(run)
    diagnostic=[]
    with PdfPages(out/"processor_and_class_separation.pdf") as pdf:
        for group in groups.values():
            ranked=sorted(group,key=lambda r:(r["best"]["validation"]["loss"],r["seed"]))
            if not ranked:
                continue
            median_run=ranked[len(ranked)//2]
            chosen={r["seed"]:r for r in [ranked[0],median_run,ranked[-1],*[
                r for r in ranked if r["seed"] in config["interpretability"]["forced_seeds"]]]}
            for run in chosen.values():
                checkpoints={run["terminal"]["step"],run["best"]["step"],0}
                if 5000 in config["milestones"]:
                    checkpoints.add(5000)
                for step in sorted(checkpoints):
                    rows,arrays=inspect_checkpoint(root,dense_dir,run,config,split,step)
                    diagnostic.extend(rows)
                    if run["seed"]==median_run["seed"] and step==run["terminal"]["step"]:
                        processor_page(pdf,run,step,arrays)
    write_csv(out/"phase_and_classifier_diagnostics.csv",diagnostic)
    with PdfPages(out/"harmonic_and_phase_evolution.pdf") as pdf:
        for split_type in ("coherence","phase"):
            fig,axes=plt.subplots(4,4,figsize=(12,9))
            for arm,axis in zip(config["arms"],axes.flat,strict=True):
                if split_type=="coherence":
                    group=[r for r in spectra if r["arm"]==arm and r["table"]=="A" and r["shared"] is not None]
                    field="shared"
                else:
                    group=[r for r in diagnostic if r["arm"]==arm and r["task"]=="modular" and r["state_layer"]==3
                           and r["ideal_phase_validation_error_median"] is not None]
                    field="ideal_phase_validation_error_median"
                    if group:
                        axis.axhline(1/(2*97),lw=.65,color="#ad5929",ls="--")
                for seed in sorted({r["seed"] for r in group}):
                    rows=sorted((v for v in group if v["seed"]==seed),key=lambda v:v["step"])
                    axis.plot([r["step"] for r in rows],[r[field] for r in rows],lw=.6,marker=".",ms=3)
                axis.set_title(arm,fontsize=8)
            fig.suptitle("Shared nonzero harmonic coherence" if split_type=="coherence" else
                         "Validation median angular error about the training-fitted character (turns)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    search_pages(root,out,runs,spectra)
    write_json(out/"representation_status.json",{"spectral_table_rows":len(spectra),"latent_stage_rows":len(diagnostic),
                                                   "dense_grid":config["interpretability"]["phase_grid"]})


if __name__=="__main__":
    main()
