import argparse, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
from pipeline_builder import build_pipeline, MODELS
from cv_folds import load_folds, step11_checks, STRATEGIES
from temporal_features import build_temporal_features, selftest

warnings.filterwarnings("ignore")
TARGET = "environmental_condition"
EXPERIMENTS = {
    "E1_C1_reference":       dict(imputer="median"),
    "E2_impute_median":      dict(imputer="median", missing=0.10),
    "E2_impute_mean":        dict(imputer="mean",   missing=0.10),
    "E2_impute_knn":         dict(imputer="knn",    missing=0.10),
    "E3_scale_standard":     dict(scaler="standard"),
    "E3_scale_robust":       dict(scaler="robust"),
    "E4_winsor_1_99":        dict(clip=(0.01, 0.99)),
    "E5_temporal_features":  dict(temporal=True),
}


def inject_missing(X, frac, seed=42):
    """Random (MCAR) mask, independent of the data and of the folds -> no leakage; same mask for every model."""
    rng, X = np.random.default_rng(seed), X.copy()
    for c in X.select_dtypes("number").columns:
        X.loc[rng.random(len(X)) < frac, c] = np.nan
    return X


def eval_fold(model, cfg, X, y, classes, strat, fold, row_ids):
    tr, va = fold["train"], fold["val"]
    pipe = build_pipeline(model, cfg, X)
    t0 = time.perf_counter(); pipe.fit(X.iloc[tr], y.iloc[tr]); t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = pipe.predict(X.iloc[va]); t_inf = time.perf_counter() - t0
    yt = y.iloc[va]
    p, r, f, _ = precision_recall_fscore_support(yt, pred, labels=classes, zero_division=0)
    m = dict(validation_strategy=strat, repeat_id=0, fold_id=fold["fold_id"], n_train=len(tr), n_val=len(va),
             accuracy=accuracy_score(yt, pred), macro_f1=f1_score(yt, pred, average="macro", zero_division=0),
             weighted_f1=f1_score(yt, pred, average="weighted", zero_division=0),
             balanced_accuracy=balanced_accuracy_score(yt, pred), train_time_s=t_fit, inference_time_s=t_inf)
    for k, c in enumerate(classes):
        m[f"precision_{c}"], m[f"recall_{c}"], m[f"f1_{c}"] = p[k], r[k], f[k]
    pr = pd.DataFrame({"row_id": row_ids[va], "y_true": yt.values, "y_pred": pred,
                       "validation_strategy": strat, "fold_id": fold["fold_id"]})
    if hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X.iloc[va])
            for k, c in enumerate(pipe.classes_): pr[f"proba_{c}"] = proba[:, k].round(4)
        except Exception:
            pass
    return m, pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("P4_ROOT", str(Path.cwd().parent)))
    ap.add_argument("--models", default="RandomForest")
    ap.add_argument("--experiments", default="E1,E2,E3,E4,E5", help="comma-separated prefixes")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    ROOT = Path(args.root); OUT = ROOT / "results" / "step11"; OUT.mkdir(parents=True, exist_ok=True)

    clean = pd.read_csv(ROOT / "data/processed/data_clean.csv", parse_dates=["timestamp"])
    SPL = Path(os.environ.get("SPLIT_DIR", ROOT / "splits"))                 # binome's folder: dev_index, splits_temporal, ...
    dev_ids, test_ids = pd.read_csv(SPL / "dev_index.csv").row_id, pd.read_csv(SPL / "test_index.csv").row_id
    dev = clean[clean.row_id.isin(dev_ids)].sort_values(["timestamp", "row_id"]).reset_index(drop=True)

    feats = build_temporal_features(clean)            # uses earlier rows only; computed on ALL rows so history crosses the split
    ok_selftest = selftest(clean)
    feats = feats.set_index("row_id").loc[dev.row_id].reset_index(drop=True)

    y = dev[TARGET]; classes = sorted(y.unique()); row_ids = dev.row_id.values
    base = dev.drop(columns=["row_id", "timestamp", TARGET])
    folds = load_folds(SPL, dev)                                              # temporal/spatial LOADED, stratified 5-fold created
    chk = step11_checks(dev, test_ids, folds, list(base.columns) + list(feats.columns), ok_selftest)
    chk.to_csv(OUT / "leakage_checks_step11.csv", index=False)
    assert chk.passed.all(), chk[~chk.passed]
    print(f"dev rows {len(dev)} | classes {classes} | step-11 checks passed: {len(chk)}")

    wanted = tuple(p.strip() for p in args.experiments.split(","))
    exps = {k: v for k, v in EXPERIMENTS.items() if k.startswith(wanted)}
    jobs = []
    for model in args.models.split(","):
        for ename, cfg in exps.items():
            X = base.copy()
            if cfg.get("temporal"): X = pd.concat([X, feats], axis=1)
            if cfg.get("missing"):  X = inject_missing(X, cfg["missing"])
            for strat in STRATEGIES:
                for fold in folds[strat]:
                    jobs.append((model, ename, cfg, X, strat, fold))
    print(f"{len(jobs)} fold evaluations ...")
    res = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(eval_fold)(m, c, X, y, classes, s, f, row_ids) for m, e, c, X, s, f in jobs)

    fm, fp = [], []
    for (model, ename, cfg, X, strat, fold), (m, pr) in zip(jobs, res):
        m.update(model_name=model, preprocessing_config=ename); fm.append(m)
        pr["model_name"], pr["preprocessing_config"] = model, ename; fp.append(pr)
    fm, fp = pd.DataFrame(fm), pd.concat(fp, ignore_index=True)
    lead = ["validation_strategy", "repeat_id", "fold_id", "model_name", "preprocessing_config"]
    fm = fm[lead + [c for c in fm.columns if c not in lead]]
    fm.to_csv(OUT / "fold_metrics.csv", index=False); fp.to_csv(OUT / "fold_predictions.csv", index=False)

    mets = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]
    agg = fm.groupby(["validation_strategy", "model_name", "preprocessing_config"])[mets].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_folds"] = fm.groupby(["validation_strategy", "model_name", "preprocessing_config"]).size()
    agg = agg.reset_index(); agg.to_csv(OUT / "compare_cv_results.csv", index=False)

    best = agg.loc[agg.groupby("validation_strategy").macro_f1_mean.idxmax()]
    print(best[["validation_strategy", "model_name", "preprocessing_config", "macro_f1_mean", "macro_f1_std"]].to_string(index=False))

    fig, ax = plt.subplots(1, len(STRATEGIES), figsize=(5 * len(STRATEGIES), 4.5), sharey=True)
    for a_, s in zip(ax, STRATEGIES):
        d = agg[agg.validation_strategy == s].pivot(index="preprocessing_config", columns="model_name", values="macro_f1_mean")
        e = agg[agg.validation_strategy == s].pivot(index="preprocessing_config", columns="model_name", values="macro_f1_std")
        d.plot.bar(yerr=e, ax=a_, title=s, capsize=2); a_.set_xlabel(""); a_.tick_params(axis="x", rotation=75)
    ax[0].set_ylabel("macro-F1 (mean +- std over folds)"); plt.tight_layout(); plt.savefig(OUT / "cv_results_comparison.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, len(STRATEGIES), figsize=(5 * len(STRATEGIES), 4.8))
    for a_, (_, r) in zip(ax, best.iterrows()):
        sub = fp[(fp.validation_strategy == r.validation_strategy) & (fp.model_name == r.model_name) & (fp.preprocessing_config == r.preprocessing_config)]
        cm = confusion_matrix(sub.y_true, sub.y_pred, labels=classes, normalize="true")
        a_.imshow(cm, vmin=0, vmax=1, cmap="Blues"); a_.set_xticks(range(len(classes)), classes, rotation=60, ha="right"); a_.set_yticks(range(len(classes)), classes)
        for i in range(len(classes)):
            for j in range(len(classes)): a_.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7)
        a_.set_title(f"{r.validation_strategy}\n{r.model_name} / {r.preprocessing_config}", fontsize=8)
        a_.set_xlabel("predicted"); a_.set_ylabel("true")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
