import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

SEED = 42

MODELS = {
    "RandomForest": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=1, random_state=SEED),
    "HistGB":       lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
    "LogReg":       lambda: LogisticRegression(max_iter=3000, class_weight="balanced"),
    "SVM":          lambda: SVC(class_weight="balanced", random_state=SEED),
    "KNN":          lambda: KNeighborsClassifier(15),
}


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)     # NaN stays NaN


def split_columns(X):
    cat = list(X.select_dtypes(exclude="number").columns)
    return [c for c in X.columns if c not in cat], cat


def build_pipeline(model_name, cfg, X_example):
    num_cols, cat_cols = split_columns(X_example)
    imp, scaler = cfg.get("imputer", "median"), cfg.get("scaler")
    scalers = {"standard": StandardScaler, "robust": RobustScaler}
    steps = []
    if cfg.get("clip"):
        steps.append(("clip", QuantileClipper(*cfg["clip"])))
    if imp == "knn":                                   # distances need comparable scales -> scale first
        steps.append(("scale", scalers[scaler or "standard"]()))
        steps.append(("impute", KNNImputer(n_neighbors=5)))
    else:
        steps.append(("impute", SimpleImputer(strategy=imp)))
        if scaler:
            steps.append(("scale", scalers[scaler]()))
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    ct = ColumnTransformer([("num", Pipeline(steps), num_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")
    model = MODELS[model_name]()
    if cfg.get("resample") == "smote":                 # resamples TRAINING rows only (imblearn skips it at predict)
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline([("prep", ct), ("smote", SMOTE(random_state=SEED)), ("model", model)])
    return Pipeline([("prep", ct), ("model", model)])
