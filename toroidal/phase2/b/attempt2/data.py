"""Independent panel seeds, exact categorical labels and grouped partitions."""

from functools import lru_cache

import numpy as np
import torch

from toroidal.phase2.b.data import hashes, split_pairs as historical_partition, vocabulary


TASKS = {"B-add": (9, 9, 9), "B-nc": (9, 9, 25), "B-sym": (9, 9, 25)}
OFFSETS = {task: tuple(n//2 for n in classes) for task, classes in TASKS.items()}
HISTORICAL = {
    "vocabulary": {241210}, "partition": {240611},
    "training": {1103, 1129, 1151, 1187, 1223, 1277, 1301, 1327, 1361, 1409, 1453, 1483},
}
FITTING = ("train", "validation")


def bilinear(tokens, pairs, task):
    a,b = tokens[pairs[:,0]].T, tokens[pairs[:,1]].T
    if task == "B-nc":
        return a[0]*b[1]-a[1]*b[0]
    if task == "B-sym":
        return a[0]*b[0]+a[1]*b[1]
    return np.zeros(len(pairs),dtype=np.int64)


def labels(tokens, pairs, task):
    result = tokens[pairs[:,0]]+tokens[pairs[:,1]]
    result[:,2] += bilinear(tokens,pairs,task)
    return result+OFFSETS[task]


def partition(tokens, seed):
    first,second = np.triu_indices(len(tokens))
    groups = np.column_stack((first,second))
    order = np.random.default_rng(seed).permutation(len(groups))
    directions = np.concatenate((groups, groups[:,::-1]))
    values = {task:labels(tokens,directions,task).reshape(2,len(groups),3) for task in TASKS}
    missing = {(task,j,k) for task,classes in TASKS.items() for j,n in enumerate(classes) for k in range(n)}
    unrepresented = set(range(len(tokens)))
    coverage = []
    seen = set()
    for i in order:
        if not missing:
            break
        classes = {(T,j,int(k)) for T,target in values.items() for row in target[:,i] for j,k in enumerate(row)}
        if missing & classes:
            missing -= classes
            coverage.append(int(i))
            seen.add(int(i))
            unrepresented.difference_update(groups[i])
    if missing:
        raise ValueError("Cannot cover the expected output classes")
    # Check coverage of both operand roles in the proposed training split.
    sizes = np.where(first==second,1,2)
    limit = round(.65*len(tokens)**2)
    while True:
        remaining = order[~np.isin(order,coverage)]
        train_end = int(np.searchsorted(np.cumsum(sizes[remaining]),limit-sizes[coverage].sum(),side="right"))
        missing_tokens = unrepresented-set(groups[remaining[:train_end]].ravel())
        if not missing_tokens:
            break
        for i in remaining:
            if missing_tokens & set(groups[i]) and int(i) not in seen:
                coverage.append(int(i))
                seen.add(int(i))
                missing_tokens.difference_update(groups[i])
            if not missing_tokens:
                break
    left = remaining[train_end:]
    n_val = int(np.searchsorted(np.cumsum(sizes[left]),round(.175*len(tokens)**2),side="right"))
    picked = {"train":np.concatenate((coverage,remaining[:train_end])),
              "validation":left[:n_val],"test":left[n_val:]}
    result = {}
    for name, indices in picked.items():
        pairs = groups[indices]
        result[name] = np.concatenate((pairs,pairs[pairs[:,0]!=pairs[:,1],::-1]))
    return result,groups[coverage]


def partition_hash(splits):
    return hashes({name:np.sort(pairs[:,0]*125+pairs[:,1]) for name,pairs in splits.items()})


@lru_cache(maxsize=4)
def panel_table(entropy, count):
    used = {key:set(values) for key,values in HISTORICAL.items()}
    prior_tokens = vocabulary(241210)
    prior_splits,_ = historical_partition(prior_tokens,240611)
    vocab_hashes = {hashes({"vocabulary":prior_tokens})["vocabulary"]}
    split_hashes = {tuple(partition_hash(prior_splits).items())}
    rows = []
    for i,child in enumerate(np.random.SeedSequence(entropy).spawn(count),1):
        row = {"panel":i,"seed_advances":{}}
        for name,stream in zip(used,child.spawn(3),strict=True):
            advance = 0
            while True:
                seed = int(stream.generate_state(advance+1,dtype=np.uint32)[-1])
                if seed not in used[name]:
                    if name=="vocabulary":
                        tokens = vocabulary(seed)
                        identity = hashes({"vocabulary":tokens})["vocabulary"]
                        if identity not in vocab_hashes:
                            vocab_hashes.add(identity)
                            row["vocabulary_hash"] = identity
                            break
                    elif name=="partition":
                        splits,_ = partition(tokens,seed)
                        identity = partition_hash(splits)
                        key = tuple(identity.items())
                        if key not in split_hashes:
                            split_hashes.add(key)
                            row["partition_hash"] = identity
                            break
                    else:
                        break
                advance += 1
            used[name].add(seed)
            row[name] = seed
            row["seed_advances"][name] = advance
        rows.append(row)
    return rows


def pilot_panels(config, count, study_panels):
    # This independently generated pool is compared against the resolved study fingerprints.
    rng = np.random.SeedSequence(config["pilot_entropy"])
    entropy = config["pilot_entropy"]
    while True:
        rows = panel_table(entropy,count)
        conflict = any(
            any(a[field]==b[field] for field in ("vocabulary","partition","training","vocabulary_hash","partition_hash"))
            for a in rows for b in study_panels
        )
        if not conflict:
            return entropy,rows
        entropy = int(rng.spawn(1)[0].generate_state(1)[0])


def save_panel(root, panel, probe_count):
    directory = root/"data"/f"panel-{panel['panel']:03d}"
    directory.mkdir(parents=True,exist_ok=True)
    tokens = vocabulary(panel["vocabulary"])
    parts,coverage = partition(tokens,panel["partition"])
    np.save(directory/"vocabulary.npy",tokens)
    np.save(directory/"coverage.npy",coverage)
    rng = np.random.default_rng(np.random.SeedSequence([panel["training"], 24121105]))
    info = {"coverage_groups":len(coverage),"coverage_hash":hashes({"pairs":coverage})["pairs"],"splits":{},"probes":{}}
    for name,pairs in parts.items():
        y = {task:labels(tokens,pairs,task) for task in TASKS}
        arrays = {"pairs":pairs,**y}
        item = {"size":len(pairs),"hashes":hashes(arrays),"class_counts":{
            task:[np.bincount(outputs[:,j],minlength=n).tolist() for j,n in enumerate(TASKS[task])]
            for task,outputs in y.items()}}
        info["splits"][name] = item
        if name in FITTING:
            np.savez_compressed(directory/f"{name}.npz",**arrays)
            info["probes"][name] = rng.choice(len(pairs),probe_count,replace=False).tolist()
    ids = rng.permutation(len(tokens))
    info["token_probe"] = {"fit":ids[:90].tolist(),"held_out":ids[90:].tolist()}
    return {**panel,**info}


def fit_partition(root, panel, split, task, device):
    if split not in FITTING:
        raise ValueError("The fitting loader accepts train and validation only")
    with np.load(root/"data"/f"panel-{panel:03d}"/f"{split}.npz") as archive:
        return tuple(torch.as_tensor(archive[key],device=device) for key in ("pairs",task))


def held_out(panel, task, device):
    tokens = vocabulary(panel["vocabulary"])
    splits,_ = partition(tokens,panel["partition"])
    pairs = splits["test"]
    values = labels(tokens,pairs,task)
    if hashes({"pairs":pairs,task:values}) != {k:panel["splits"]["test"]["hashes"][k] for k in ("pairs",task)}:
        raise ValueError("Holdout regeneration differs from the frozen fingerprint")
    return torch.as_tensor(pairs,device=device),torch.as_tensor(values,device=device)
