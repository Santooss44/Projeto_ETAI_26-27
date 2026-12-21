"""
Explanations of the fitted models (week 13): permutation importance and SHAP for the model as
a whole, SHAP and LIME for one purchase. `task` is "classification" (probability of a return)
or "regression" (spend in euros). The spend model is a line plus a correction pipeline
(`LineWithCorrection`): its SHAP values are those of the correction plus one contribution for
the line, so they still add up to the prediction.
"""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.inspection import permutation_importance


def permutation_importances(pipeline, X, y, cv, scoring, columns, n_repeats=5, random_state=None):
    """
    How much `scoring` drops when one input column is shuffled, measured on the validation rows of
    each fold by a copy of the pipeline fitted on that fold's training rows. Mean and std over folds.
    """
    drops = []
    for train_idx, val_idx in cv.split(X):
        fitted = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(fitted, X.iloc[val_idx], y.iloc[val_idx], scoring=scoring,
                                        n_repeats=n_repeats, random_state=random_state, n_jobs=-1)
        drops.append(pd.Series(result.importances_mean, index=X.columns)[columns])
    drops = pd.DataFrame(drops)
    return (pd.DataFrame({"importance": drops.mean(), "std": drops.std(ddof=1)})
            .sort_values("importance", ascending=False))


def model_input(pipeline, X):
    """The rows as the model receives them (new features, preprocessing and selection), with readable names."""
    Z = pipeline["preprocess"].transform(pipeline["features"].transform(X))
    names = np.array([name.split("__", 1)[1] for name in pipeline["preprocess"].get_feature_names_out()])
    if "select" in pipeline.named_steps:
        Z, names = Z[:, pipeline["select"].support_], names[pipeline["select"].support_]
    return pd.DataFrame(Z, columns=names, index=X.index)


def readable_values(pipeline, X):
    """The model's features with the numeric values before imputation and scaling, for the plots."""
    Z = model_input(pipeline, X)
    features = pipeline["features"].transform(X)
    for col in Z.columns:
        if col in features.columns:
            Z[col] = features[col].to_numpy()
    return Z


def shap_explanation(model, X, X_background, task, n_background=100, random_state=None):
    """
    SHAP values of the rows of `X`: for each row, the base value (average prediction over the
    background rows) plus the contributions equals the prediction (probability or euros).
    TreeExplainer for tree models; SHAP's model-agnostic explainer otherwise.
    """
    background_rows = X_background.sample(min(n_background, len(X_background)), random_state=random_state)
    pipeline = model.correction_ if hasattr(model, "correction_") else model
    Z, background = model_input(pipeline, X), model_input(pipeline, background_rows)
    estimator = pipeline[-1]
    try:
        output = "probability" if task == "classification" else "raw"
        explanation = shap.TreeExplainer(estimator, data=background, model_output=output)(Z)
    except Exception:  # a model TreeExplainer doesn't support
        predict = (lambda z: estimator.predict_proba(z)[:, 1]) if task == "classification" else estimator.predict
        explainer = shap.Explainer(predict, background.to_numpy(), feature_names=list(Z.columns), seed=random_state)
        explanation = explainer(Z.to_numpy())
    values, base_values = explanation.values, explanation.base_values
    data, names = readable_values(pipeline, X), list(Z.columns)

    if hasattr(model, "correction_"):
        # The line is one more contribution: its prediction minus its average over the background rows
        line = model.baseline_.predict(X) - model.baseline_.predict(background_rows).mean()
        values = np.column_stack([line, values])
        base_values = base_values + model.baseline_.predict(background_rows).mean()
        line_column = model.baseline_["preprocess"].transformers_[0][2][0]
        data.insert(0, f"reta: {line_column}", X[line_column].to_numpy())
        names = list(data.columns)
    return shap.Explanation(values=values, base_values=base_values, data=data.to_numpy(), feature_names=names)


def lime_explanation(model, X_background, row, numeric, categorical, task, num_features=8, random_state=None):
    """
    LIME for one purchase (`row`, a one-row DataFrame), in the model's columns after the new
    features and before preprocessing: LIME samples purchases around it, asks the rest of the
    pipeline for their predictions and fits a small weighted linear model. LIME needs numbers,
    so categories become codes; gaps and categories never seen in `X_background` take the
    median or the most frequent category.
    """
    columns = numeric + categorical
    pipeline = model.correction_ if hasattr(model, "correction_") else model
    background = pipeline["features"].transform(X_background)[columns]
    target_row = pipeline["features"].transform(row)[columns]
    categories = {col: sorted(background[col].dropna().unique()) for col in categorical}

    def encode(df):
        out = df.copy()
        for col in categorical:
            known = out[col].where(out[col].isin(categories[col]), background[col].mode()[0])
            out[col] = known.map({value: code for code, value in enumerate(categories[col])})
        return out.fillna(background[numeric].median()).to_numpy(dtype=float)

    def predict(rows):
        df = pd.DataFrame(rows, columns=columns)
        for col in categorical:
            df[col] = [categories[col][int(round(code))] for code in df[col]]
        rest = pipeline[1:]  # preprocessing, selection and model, already fitted
        if task == "classification":
            return rest.predict_proba(df)
        if hasattr(model, "correction_"):
            return model.baseline_.predict(df) + rest.predict(df)
        return rest.predict(df)

    explainer = LimeTabularExplainer(
        encode(background), feature_names=columns, mode=task, class_names=["não regressa", "regressa"],
        categorical_features=[columns.index(col) for col in categorical],
        categorical_names={columns.index(col): categories[col] for col in categorical},
        random_state=random_state)
    return explainer.explain_instance(encode(target_row)[0], predict, num_features=num_features)
