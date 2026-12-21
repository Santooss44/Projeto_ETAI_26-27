"""
Hyperparameter tuning with Optuna (week 5). Every candidate is scored by cross-validation of the
whole pipeline on the temporal folds. The best trial's score is the maximum of many noisy scores,
so it is optimistic.
"""
import optuna
from sklearn.base import clone
from sklearn.model_selection import cross_val_score


def tune_pipeline(pipeline, X, y, cv, scoring, search_space, n_trials, random_state):
    """
    Runs an Optuna study (seeded TPE sampler). Each trial draws one value per entry of
    `search_space` (`type`: int / float / categorical; keys are pipeline parameter names, e.g.
    `model__max_depth`), sets them on a fresh copy of `pipeline`, and returns its mean score.

    Returns (best_pipeline, study): an unfitted copy of `pipeline` with the best trial's
    hyperparameters, and the study with every trial (mean score, and the fold scores).
    """
    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Unknown search-space type for {name}: {spec['type']}")
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scoring)
        trial.set_user_attr("fold_scores", scores.tolist())
        return scores.mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study
