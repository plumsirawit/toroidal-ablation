"""Panel-level primary replication, orthogonal factorial effects and censoring."""

from collections import defaultdict

import numpy as np
from scipy import stats


def effects(L):
    base,algebra,optimizer,both = (L[arm] for arm in ("B00","B10","B01","B11"))
    f0,f1 = base-algebra,optimizer-both
    o0,o1 = base-optimizer,algebra-both
    aa,oo = (f0+f1)/2,(o0+o1)/2
    if not np.isclose(aa+oo,base-both,rtol=0,atol=1e-12):
        raise ValueError("Factorial decomposition identity failed")
    return {"algebra":aa,"optimizer":oo,"interaction":o1-o0,
            "F_at_O0":f0,"F_at_O1":f1,"O_at_F0":o0,"O_at_F1":o1}


def summarize(values, family, epsilon, interaction=False):
    n = len(values)
    x = np.asarray(values,dtype=float)
    result = {"n":n,"gain":float(x.mean()) if n else None,"sd":None,"se":None,
              "point_low":None,"point_high":None,"low":None,"high":None,
              "direction":"insufficient","practical":"not defined" if interaction else "insufficient"}
    if n<2:
        return result
    sd = float(x.std(ddof=1))
    se = sd/np.sqrt(n)
    mean = result["gain"]
    point = stats.t.ppf(.975,n-1)*se
    simultaneous = stats.t.ppf(1-.025/family,n-1)*se
    lo,hi = float(mean-simultaneous),float(mean+simultaneous)
    result.update(sd=sd,se=float(se),point_low=float(mean-point),point_high=float(mean+point),low=lo,high=hi)
    result["direction"] = "positive" if lo>0 else "harm" if hi<0 and not interaction else "negative" if hi<0 else "inconclusive"
    if not interaction:
        result["practical"] = "supported" if lo>epsilon else "excluded" if hi<epsilon else "inconclusive"
    return result


def paired_bootstrap(gains, seed, resamples):
    if len(gains)<2:
        return [None,None]
    sizes = len(gains)
    indices = np.random.default_rng(seed).integers(0,sizes,size=(resamples,sizes))
    averages = np.asarray(gains)[indices].mean(axis=1)
    return np.quantile(averages,[.025,.975]).tolist()


def comparisons(runs, panels, config):
    lookup = {(r["panel"],r["task"],r["arm"]):r["test"]["terminal"] for r in runs}
    endpoints = [(p["panel"],T) for p in panels for T in config["tasks"]]
    complete = defaultdict(list)
    panel_values = []
    for panel,task in endpoints:
        row = {"panel":panel,"task":task}
        L = {}
        for arm in config["arms"]:
            outcome = lookup.get((panel,task,arm))
            L[arm] = outcome["loss"] if outcome else None
            row[f"loss_{arm}"] = L[arm]
            row[f"joint_{arm}"] = outcome["accuracy"] if outcome else None
            for j in range(3):
                row[f"accuracy_{arm}_{j}"] = outcome["component_accuracy"][j] if outcome else None
        both = all(L[a] is not None for a in ("B00","B11"))
        row["full"] = L["B00"]-L["B11"] if both else None
        for label in ("joint","component_0","component_1","component_2"):
            vals = lookup.get((panel,task,"B00")),lookup.get((panel,task,"B11"))
            field = "accuracy" if label=="joint" else "component_accuracy"
            a,b = [value[field] if value else None for value in vals]
            if both and label!="joint":
                j = int(label[-1])
                a,b = a[j],b[j]
            row[f"full_accuracy_gain_{label}"] = b-a if both else None
        row["complete_factorial"] = all(value is not None for value in L.values())
        fitted = effects(L) if row["complete_factorial"] else {}
        for name in ("algebra","optimizer","interaction","F_at_O0","F_at_O1","O_at_F0","O_at_F1"):
            row[name] = fitted.get(name)
        panel_values.append(row)
        for name in (*fitted,"full"):
            if row[name] is not None:
                complete[task,name].append(row[name])
    summaries = []
    for task in config["tasks"]:
        for name in ("full","algebra","optimizer","interaction","F_at_O0","F_at_O1","O_at_F0","O_at_F1"):
            family = "primary" if (task,name)==("B-nc","full") else "secondary" if name in (
                "full","algebra","optimizer","interaction") else "exploratory"
            values = complete[task,name]
            family_size = config["secondary_family"] if family=="secondary" else 1
            result = summarize(values,family_size,config["practical_gain"],name=="interaction")
            bootstrap = (paired_bootstrap(values,config["bootstrap_seed"],config["bootstrap_resamples"])
                         if family=="primary" else [None,None])
            summaries.append({"task":task,"effect":name,"family":family,"planned":len(panels),
                              **result,"bootstrap_low":bootstrap[0],"bootstrap_high":bootstrap[1]})
    return summaries,panel_values


def attainment(curve, config):
    records = []
    for threshold in config["accuracy_thresholds"]:
        qualified = [r["validation"]["accuracy"]>=threshold for r in curve]
        for length in (1,config["sustained_checks"]):
            # Sustained attainment is observed when the third consecutive evaluation completes.
            record = next((curve[i] for i in range(length-1,len(curve))
                           if all(qualified[i+1-length:i+1])),None)
            event = record is not None
            point = record if event else curve[-1]
            records.append({"threshold":threshold,"consecutive":length,"event":event,
                            "observed_step":point["step"],"observed_training_seconds":point["training_seconds"]})
    return records
