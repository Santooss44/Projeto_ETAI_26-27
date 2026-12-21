"""
Model construction: the algorithms compared in notebook 03, the feature-selection step
(`VoteSelector`, week 8) and the whole pipeline (new features, preprocessing, selection and
model as one estimator, so every learned step is fitted on the training rows of each fold).
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from src.features import add_features
from src.preprocessing import build_preprocessor

ALGORITHMS = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "adaboost": lambda **params: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), **params),
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "xgboost": XGBClassifier,
}

# Regression of the spend (notebook 04), for the customers who return
REGRESSORS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def build_model(name, config, task="classification"):
    """One algorithm with its fixed settings from config.yaml and the project seed."""
    if task == "classification":
        params, algorithms = dict(config["tuning"]["models"][name]), ALGORITHMS
    else:
        params, algorithms = dict(config["regression"]["models"][name]), REGRESSORS
    params["random_state"] = config["project"]["random_seed"]
    return algorithms[name](**params)


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training
    rows only: a random forest and gradient boosting vote for features more important than the
    reference, an L1-penalised linear model (logistic regression, or Lasso on the standardised
    target for `task="regression"`) for features it doesn't shrink to zero.
    The reference is the column `noise_index` (random_noise, unrelated to the target by
    construction): it is the ruler and is never kept. Without it, the reference is the mean
    importance (week 8).
    """

    def __init__(self, min_votes=2, noise_index=None, task="classification", random_state=None):
        self.min_votes = min_votes
        self.noise_index = noise_index
        self.task = task
        self.random_state = random_state

    def fit(self, X, y):
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state,
                                            n_jobs=-1).fit(X, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear").fit(X, y)
        else:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state,
                                           n_jobs=-1).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            lasso = Lasso(alpha=0.05).fit(X, (y - np.mean(y)) / np.std(y))
        votes = (np.abs(np.ravel(lasso.coef_)) > 1e-8).astype(int)
        for importance in [forest.feature_importances_, booster.feature_importances_]:
            reference = importance.mean() if self.noise_index is None else importance[self.noise_index]
            votes += importance > reference
        self.votes_ = votes
        eligible = votes.copy()
        if self.noise_index is not None:
            eligible[self.noise_index] = -1  # the ruler is never kept
        # If no feature reaches min_votes (small training sets), the most voted ones are kept
        self.support_ = eligible >= min(self.min_votes, eligible.max())
        return self

    def _get_support_mask(self):
        return self.support_


def build_pipeline(name, numeric, categorical, customers, config, select=True, memory=None, task="classification"):
    """
    New features, preprocessing, feature selection (optional) and the algorithm `name`
    (`task`: "classification" for the return, "regression" for the spend).
    Numeric features are always scaled: the logistic regression and the L1 vote of the
    selector need it, and it does not change the splits of the tree models. `memory` caches
    the fitted steps, so tuning the model does not refit them in every trial.
    """
    seed = config["project"]["random_seed"]
    steps = [
        ("features", FunctionTransformer(add_features, kw_args={"customers": customers, "config": config})),
        ("preprocess", build_preprocessor(numeric, categorical, config, scale=True)),
    ]
    if select:
        # Numeric columns come first out of the preprocessor, so random_noise keeps its position
        noise_index = numeric.index(config["columns"]["noise"])
        steps.append(("select", VoteSelector(min_votes=config["feature_selection"]["min_votes"],
                                             noise_index=noise_index, task=task, random_state=seed)))
    steps.append(("model", build_model(name, config, task)))
    return Pipeline(steps, memory=memory)


class LineWithCorrection(RegressorMixin, BaseEstimator):
    """
    Spend model chosen in notebook 04. `baseline` (a linear regression on the customer's recent
    spend) gives the level of the spend; `correction` (a full pipeline) is fitted to what the line
    gets wrong on the training rows, and its prediction is added to the line's (the gradient
    boosting idea of chapter 07, starting from the line instead of the mean).
    """

    def __init__(self, baseline, correction):
        self.baseline = baseline
        self.correction = correction

    def fit(self, X, y):
        self.baseline_ = clone(self.baseline).fit(X, y)
        self.correction_ = clone(self.correction).fit(X, y - self.baseline_.predict(X))
        return self

    def predict(self, X):
        return self.baseline_.predict(X) + self.correction_.predict(X)


def line_with_correction(name, numeric, categorical, customers, config, memory=None):
    """Linear regression on `regression.baseline_columns` plus the pipeline of algorithm `name` on its errors."""
    baseline = Pipeline([("preprocess", build_preprocessor(config["regression"]["baseline_columns"], [], config)),
                         ("model", LinearRegression())])
    correction = build_pipeline(name, numeric, categorical, customers, config, memory=memory, task="regression")
    return LineWithCorrection(baseline, correction)


def final_pipeline(task, numeric, categorical, customers, config):
    """
    The chosen model of `task` ("classification" or "regression"): algorithm and tuned
    hyperparameters (parameter names of the pipeline) from the `final` section of config.yaml.
    The regression model is the line with a correction (notebook 04, section 7).
    """
    final = config["final"][task]
    if task == "classification":
        model = build_pipeline(final["algorithm"], numeric, categorical, customers, config)
    else:
        model = line_with_correction(final["algorithm"], numeric, categorical, customers, config)
    return model.set_params(**final["params"])
