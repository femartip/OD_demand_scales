import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def fit_ridge(features, scores, seed):
    # Fit all detectors together at each penalty, then select a penalty per detector.
    alphas = np.array([0.1, 1, 10, 100, 1000, 10000, 100000, 1000000])
    errors = np.zeros((len(alphas), scores.shape[1]))
    inner = KFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in inner.split(features):
        scaler = StandardScaler().fit(features[train])
        x_train, x_test = scaler.transform(features[train]), scaler.transform(features[test])
        for i, alpha in enumerate(alphas):
            ridge = Ridge(alpha=alpha).fit(x_train, scores[train])
            predicted = np.clip(ridge.predict(x_test), 0, 1).reshape(len(test), -1)
            errors[i] += ((predicted - scores[test]) ** 2).mean(axis=0)

    selected = alphas[errors.argmin(axis=0)]
    scaler = StandardScaler().fit(features)
    ridge = Ridge(alpha=selected).fit(scaler.transform(features), scores)
    coefficients = np.atleast_2d(ridge.coef_).T / scaler.scale_[:, None]
    return coefficients, ridge.intercept_ - scaler.mean_ @ coefficients, selected


def risk_auc(risk, failures):
    positive = failures.sum(axis=-1)
    pairs = positive * (failures.shape[-1] - positive)
    wins = (rankdata(risk, axis=-1) * failures).sum(axis=-1) - positive * (positive + 1) / 2
    return np.divide(wins, pairs, out=np.full(np.shape(pairs), np.nan), where=pairs > 0)


def skill(mse, baseline_mse):
    return 1 - np.divide(mse, baseline_mse, out=np.full(np.shape(mse), np.nan), where=baseline_mse > 0)


def interval(values):
    values = values[np.isfinite(values)]
    return np.quantile(values, [0.025, 0.975]) if len(values) else (np.nan, np.nan)
