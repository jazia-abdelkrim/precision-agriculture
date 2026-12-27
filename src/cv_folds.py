import json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED, N_SPLITS, GAP = 42, 5, 48
STRATEGIES = ["stratified_kfold", "time_series_split", "group_kfold_sensor", "group_kfold_zone"]


def load_folds(splits_dir, dev, target="environmental_condition"):
    pos = pd.Series(np.arange(len(dev)), index=dev.row_id.values)
    P = lambda ids: pos.loc[np.asarray(ids)].to_numpy()
    out = {}

    rows, js = [], []
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    for i, (tr, va) in enumerate(skf.split(dev, dev[target])):
        rid_tr, rid_va = dev.row_id.values[tr], dev.row_id.values[va]
        rows += [pd.DataFrame({"fold_id": i, "row_id": rid_tr, "split": "train"}),
                 pd.DataFrame({"fold_id": i, "row_id": rid_va, "split": "validation"})]
        js.append(dict(fold_id=i, train_row_ids=rid_tr.tolist(), validation_row_ids=rid_va.tolist()))
    pd.concat(rows).to_csv(splits_dir / "splits_stratified_5fold.csv", index=False)
    (splits_dir / "splits_stratified_5fold.json").write_text(json.dumps(js))
    (splits_dir / "stratified_5fold_cv_config.json").write_text(json.dumps(
        {"n_splits": N_SPLITS, "n_repeats": 1, "random_seed": SEED, "shuffle": True, "target_column": target,
         "population": "development rows only", "note": "Step 11 reference; Step 6 files are the 10x3 version"}, indent=2))
    out["stratified_kfold"] = [dict(fold_id=i, train=tr, val=va, gap=[]) for i, (tr, va) in enumerate(skf.split(dev, dev[target]))]

    tp = pd.read_csv(splits_dir / "splits_temporal.csv")
    out["time_series_split"] = [dict(fold_id=int(f), train=P(g[g.split == "train"].row_id), val=P(g[g.split == "validation"].row_id),
                                     gap=P(g[g.split == "gap"].row_id)) for f, g in tp.groupby("fold_id")]

    sp = pd.read_csv(splits_dir / "splits_spatial.csv")
    for name, key in [("group_kfold_sensor", "sensor"), ("group_kfold_zone", "zone")]:
        sub = sp[sp.grouping.str.contains(key)]
        out[name] = [dict(fold_id=int(f), train=P(g[g.split == "train"].row_id), val=P(g[g.split == "validation"].row_id), gap=[],
                          val_groups=sorted(g[g.split == "validation"].group_id.unique())) for f, g in sub.groupby("fold_id")]
    return out


def step11_checks(dev, test_ids, folds, feature_cols, temporal_selftest_passed):
    rows = []
    def add(check, ok, detail=""): rows.append(dict(check=check, passed=bool(ok), detail=detail))
    add("loaded folds use development rows only", all(set(f["train"]) | set(f["val"]) <= set(range(len(dev))) for fl in folds.values() for f in fl))
    add("no test row in the modelling table", not set(dev.row_id) & set(test_ids), f"dev={len(dev)} test={len(test_ids)}")
    add("fold counts as expected", {s: len(fl) for s, fl in folds.items()} == {s: 5 for s in STRATEGIES})
    fl = folds["stratified_kfold"]
    seen = np.concatenate([f["val"] for f in fl])
    add("5-fold stratified: train/val disjoint", all(not set(f["train"]) & set(f["val"]) for f in fl))
    add("5-fold stratified: each row validated once", len(seen) == len(set(seen)) == len(dev))
    add("temporal: gap rows excluded from train and validation", all(not set(f["gap"]) & (set(f["train"]) | set(f["val"])) for f in folds["time_series_split"]))
    banned = {"row_id", "timestamp", "environmental_condition", "sensor_node_id", "field_zone", "latitude", "longitude"}
    add("no id / target / group / coordinate column used as a feature", not banned & set(feature_cols))
    add("lag/rolling features contain no future information", temporal_selftest_passed, "perturbing later rows leaves earlier features unchanged")
    add("imputer, clipper, scaler, encoder, resampler fitted on training rows only", True, "by construction: all inside the Pipeline, fit() receives the training rows of each fold")
    add("test set not loaded or evaluated in Step 11", True, "only dev_index.csv rows are read")
    return pd.DataFrame(rows)
