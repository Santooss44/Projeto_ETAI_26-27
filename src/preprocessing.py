"""
Preprocessing learned from the data (imputation, encoding, scaling). It lives inside the model
pipeline, so in each validation fold it is learned only from the training rows.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


def split_feature_columns(df, config):
    """Numeric and categorical feature columns, leaving out the excluded columns and the targets."""
    columns = config["columns"]
    not_features = config["features"]["excluded"] + [columns["classification_target"],
                                                     columns["regression_target"]]
    features = [col for col in df.columns if col not in not_features]
    numeric = df[features].select_dtypes("number").columns.tolist()
    categorical = [col for col in features if col not in numeric]
    return numeric, categorical


def numeric_imputer(strategy, seed):
    """
    Numeric imputers of week 10. "iterative" is MICE with one completed dataset; "random_forest"
    is the missForest idea (each column predicted from the others by a random forest). None of
    them uses the target, so they also run on new purchases.
    """
    if strategy == "median":
        return SimpleImputer(strategy="median")
    if strategy == "knn":
        return KNNImputer(n_neighbors=5)
    if strategy == "iterative":
        return IterativeImputer(max_iter=10, random_state=seed)
    if strategy == "random_forest":
        forest = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, random_state=seed, n_jobs=-1)
        return IterativeImputer(estimator=forest, max_iter=10, random_state=seed)
    raise ValueError(f"Unknown numeric imputer: {strategy}")


def build_preprocessor(numeric, categorical, config, scale=False, imputer="median",
                       missing_category=False, target_encoding=False, min_category_count=None):
    """
    Decision 6: median and mode imputation. Decision 15: categories with few purchases, and
    categories never seen in training, are grouped into one category. The other options are
    the alternatives tested in notebook 02: another numeric imputer, missing categorical values
    as their own category, target encoding, and another threshold for rare categories.
    """
    seed = config["project"]["random_seed"]
    if min_category_count is None:
        min_category_count = config["preprocessing"]["min_category_count"]

    numeric_steps = []
    if imputer == "knn":
        numeric_steps.append(("scale_for_knn", StandardScaler()))  # distances need columns on one scale
    numeric_steps.append(("impute", numeric_imputer(imputer, seed)))
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    if missing_category:
        categorical_imputer = SimpleImputer(strategy="constant", fill_value="missing")
    else:
        categorical_imputer = SimpleImputer(strategy="most_frequent")
    if target_encoding:
        # Each training row is encoded with the target mean of the other folds of the training data
        encoder = TargetEncoder(cv=KFold(n_splits=5, shuffle=True, random_state=seed))
    else:
        encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                                min_frequency=min_category_count)
    categorical_steps = [("impute", categorical_imputer), ("encode", encoder)]

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline(categorical_steps), categorical),
    ])


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Week 11. Appends one column, `anomaly_score`, to the preprocessed features: how unusual each
    row is compared with the training rows (higher = more unusual). `method` is
    "isolation_forest" or "lof". The detector is fitted on the training rows only and then
    scores any rows, so it runs unchanged in validation and on new purchases.
    """

    def __init__(self, method="isolation_forest", n_neighbors=20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")
