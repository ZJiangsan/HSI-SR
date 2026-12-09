#!/usr/bin/env python3
"""Paired plot-cluster bootstrap for existing five-fold out-of-fold predictions.

Compares rgb_plus_802_plsr to genuine_plsr and raw_rgb802_plsr.
Does not train or alter any models. The entire plot is the bootstrap unit.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

COMPARISONS = [("rgb_plus_802_plsr", "genuine_plsr"),
               ("rgb_plus_802_plsr", "raw_rgb802_plsr")]


def column(df, choices, desc, required=True):
    lut = {c.lower().strip(): c for c in df.columns}
    for alias in choices:
        if alias.lower() in lut:
            return lut[alias.lower()]
    if required:
        raise ValueError(f"Cannot identify {desc}. Available columns: {list(df.columns)}")
    return None


def standardize(df):
    source = column(df, ["source", "representation", "input_source", "modality", "model_source"], "source")
    # The Trinity validation writes one row per section/source with wide
    # columns DM_true, DM_pred, NC_true, ...; normalize to long format.
    wide_traits = [t for t in ("DM", "NC", "NU")
                   if f"{t}_true" in df.columns and f"{t}_pred" in df.columns]
    if len(wide_traits) == 3:
        pieces = []
        for t in wide_traits:
            part = df.drop(columns=[f"{x}_{suffix}" for x in wide_traits
                                    for suffix in ("true", "pred")]).copy()
            part["trait"] = t
            part["y_true"] = df[f"{t}_true"].to_numpy()
            part["y_pred"] = df[f"{t}_pred"].to_numpy()
            pieces.append(part)
        df = pd.concat(pieces, ignore_index=True)
    trait = column(df, ["trait", "target", "target_name", "variable"], "trait")
    plot = column(df, ["plot_id", "parent_plot", "parent_plot_id", "plot", "group_id", "parent_id", "plot_group"], "plot ID")
    section = column(df, ["section_id", "section", "section_name", "sample_id", "sample", "section_idx", "sample_idx", "sample_index", "index", "idx"], "section/sample ID", False)
    fold = column(df, ["fold", "outer_fold", "fold_id"], "fold", False)
    true = column(df, ["y_true", "true", "actual", "ground_truth", "target_true", "target_value", "observed", "gt", "y", "truth"], "observed trait")
    pred = column(df, ["y_pred", "pred", "prediction", "predicted", "target_pred", "yhat", "y_hat"], "prediction")
    d = df.rename(columns={source:"source", trait:"trait", plot:"plot_id", true:"y_true", pred:"y_pred"}).copy()
    if section is not None:
        d = d.rename(columns={section:"section_id"})
    if fold is not None:
        d = d.rename(columns={fold:"fold"})
    d["source"] = d["source"].astype(str).str.strip()
    d["trait"] = d["trait"].astype(str).str.strip()
    d["plot_id"] = d["plot_id"].astype(str)
    d["y_true"] = pd.to_numeric(d["y_true"], errors="raise")
    d["y_pred"] = pd.to_numeric(d["y_pred"], errors="raise")
    if d[["y_true", "y_pred"]].isna().any().any():
        raise ValueError("Found missing observed or predicted values")
    if "section_id" in d:
        d["section_id"] = d["section_id"].astype(str)
    return d


def align_pair(df, a, b, trait):
    arows = df[(df.source == a) & (df.trait == trait)].copy()
    brows = df[(df.source == b) & (df.trait == trait)].copy()
    if arows.empty or brows.empty:
        raise ValueError(f"Missing source for {trait}: {a} ({len(arows)} rows), {b} ({len(brows)} rows)")
    if "section_id" not in df:
        raise ValueError("Out-of-fold CSV has no section/sample identifier for safe paired alignment. "
                         "Please provide 'head -3 ~/DronesRevision2026/all_oof_predictions.csv' "
                         "so the script can be adapted. Do not pair by arbitrary row order.")
    keys = ["plot_id", "section_id"]
    for d, s in [(arows,a), (brows,b)]:
        if d.duplicated(keys).any():
            raise ValueError(f"Duplicate section IDs within plot for {s}/{trait}; cannot pair safely")
    aa = arows[keys+["y_true","y_pred"]].rename(columns={"y_true":"true_a", "y_pred":"pred_a"})
    bb = brows[keys+["y_true","y_pred"]].rename(columns={"y_true":"true_b", "y_pred":"pred_b"})
    merged = aa.merge(bb, on=keys, how="outer", indicator=True, validate="one_to_one")
    if not (merged._merge == "both").all():
        counts = merged._merge.value_counts().to_dict()
        raise ValueError(f"Unpaired observations for {a} vs {b}, {trait}: {counts}")
    merged = merged.drop(columns="_merge")
    if not np.allclose(merged.true_a,merged.true_b,rtol=1e-6,atol=1e-6):
        raise ValueError(f"Observed targets disagree for {a} vs {b}, {trait}; check input sources")
    return merged


def r2(y,p):
    denominator = np.sum((y-y.mean())**2)
    return float(1-np.sum((y-p)**2)/denominator) if denominator>1e-15 else np.nan


def bootstrap_pair(m, nboot, seed):
    plots = m["plot_id"].unique()
    # Cluster bootstrap: sample entire parent plots with replacement.
    plot_positions = [np.flatnonzero(m.plot_id.to_numpy() == plot) for plot in plots]
    yy, pa, pb = (m[c].to_numpy(dtype=float) for c in ["true_a","pred_a","pred_b"])
    observed_a, observed_b = r2(yy,pa), r2(yy,pb)
    observed = observed_a-observed_b
    rng = np.random.default_rng(seed)
    ds = np.empty(nboot, dtype=float)
    for i in range(nboot):
        sampled = rng.integers(len(plots), size=len(plots))
        idx = np.concatenate([plot_positions[k] for k in sampled])
        ds[i] = r2(yy[idx],pa[idx])-r2(yy[idx],pb[idx])
    ds=ds[np.isfinite(ds)]
    if len(ds)<nboot*.95:
        raise ValueError("Too many bootstrap resamples had undefined R2")
    ci = np.quantile(ds,[.025,.975])
    # Approximate two-sided percentile/bootstrap sign p-value, as in original summary.
    p = min(1.0, 2*min(np.mean(ds<=0),np.mean(ds>=0)))
    return dict(n_sections=len(m),n_plots=len(plots),R2_reconstructed=observed_a,
                R2_baseline=observed_b,delta_R2=observed,
                bootstrap_95low=ci[0],bootstrap_95high=ci[1],
                bootstrap_two_sided_p=p,bootstrap_valid=len(ds))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default=str(Path.home()/"DronesRevision2026/all_oof_predictions.csv"))
    ap.add_argument("--output",default=str(Path.home()/"DronesRevision2026/paired_plsr_bootstrap.csv"))
    ap.add_argument("--nboot",type=int,default=10000)
    ap.add_argument("--seed",type=int,default=20261209)
    args=ap.parse_args()
    if args.nboot<100: ap.error("--nboot must be at least 100")
    raw=pd.read_csv(args.input)
    print("Input columns:",list(raw.columns),flush=True)
    df=standardize(raw)
    out=[]
    for trait in ["DM","NC","NU"]:
        for a,b in COMPARISONS:
            m=align_pair(df,a,b,trait)
            result=bootstrap_pair(m,args.nboot,args.seed)
            out.append(dict(source=a,baseline=b,trait=trait,**result))
    res=pd.DataFrame(out)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    res.to_csv(args.output,index=False)
    print(res.to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print(f"\nSaved: {args.output}")
    print("NOTE: nonsignificant differences are not proof of equivalence. Interpret confidence intervals.")

if __name__=="__main__":
    main()
