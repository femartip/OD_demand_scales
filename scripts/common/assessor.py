import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler

alphas = np.array([0.1, 1, 10, 100, 1000, 10000, 100000, 1000000])


def fit_ridge(features, scores, seed):
    # Fit all detectors together at each penalty, then select a penalty per detector.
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


def fit_shared_ridge(features, scores, seed):
    # One set of weights for every detector, each keeping its own intercept. With every detector scored on every
    # image this is the pooled fit: regress the image's mean score across detectors, then restore each detector's mean.
    # One penalty is selected on the inner error across all detectors. Returns the same shapes as fit_ridge.
    errors = np.zeros(len(alphas))
    inner = KFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in inner.split(features):
        scaler = StandardScaler().fit(features[train])
        x_train, x_test = scaler.transform(features[train]), scaler.transform(features[test])
        offsets = scores[train].mean(axis=0) - scores[train].mean()
        for i, alpha in enumerate(alphas):
            ridge = Ridge(alpha=alpha).fit(x_train, scores[train].mean(axis=1))
            predicted = np.clip(ridge.predict(x_test)[:, None] + offsets, 0, 1)
            errors[i] += ((predicted - scores[test]) ** 2).mean()

    selected = alphas[errors.argmin()]
    scaler = StandardScaler().fit(features)
    ridge = Ridge(alpha=selected).fit(scaler.transform(features), scores.mean(axis=1))
    weights = ridge.coef_ / scaler.scale_
    n_models = scores.shape[1]
    return np.repeat(weights[:, None], n_models, axis=1), scores.mean(axis=0) - scaler.mean_ @ weights, np.full(n_models, selected)


def fit_mapping(levels, scores):
    return np.column_stack([
        IsotonicRegression(increasing=False, out_of_bounds="clip")
        .fit(levels, scores[:, m]).predict(np.arange(1, 6))
        for m in range(scores.shape[1])
    ])


GB_PARAMS = dict(max_iter=100, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=30, early_stopping=False)


def ridge_score(estimator, features, scores):
    return -np.mean((np.clip(estimator.predict(features), 0, 1) - scores) ** 2)


def fit_forest(features, scores, seed):
    # One forest per detector, tuning only the minimum samples needed to split a node.
    forests = []
    inner = KFold(n_splits=5, shuffle=True, random_state=seed)
    for m in range(scores.shape[1]):
        search = GridSearchCV(RandomForestRegressor(random_state=seed, n_jobs=-1),
                              {"min_samples_split": [2, 50, 200]}, scoring=ridge_score, cv=inner)
        search.fit(features, scores[:, m])
        forests.append(search.best_estimator_)
    return forests


def forest_predict(forests, features):
    return np.clip(np.column_stack([forest.predict(features) for forest in forests]), 0, 1)


def fit_gb(features, scores, seed):
    # One model per detector. The bin thresholds are only needed for fitting; dropping them keeps a saved model
    # near 90 kB whatever the number of input features, with identical predictions.
    def fit(target):
        model = HistGradientBoostingRegressor(**GB_PARAMS, random_state=seed).fit(features, target)
        model._bin_mapper.bin_thresholds_ = []
        return model

    # Parallelise over detectors, with a single OpenMP thread per fit.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=8)(delayed(fit)(target) for target in scores.T)


def gb_predict(models, features):
    return np.clip(np.column_stack([model.predict(features) for model in models]), 0, 1)


def fit_shared_gb(features, scores, seed):
    # One model for every detector, each keeping its own mean, as in fit_shared_ridge: fit the image's mean score
    # across detectors, then restore each detector's offset from the overall mean. Same parameters as fit_gb.
    model = HistGradientBoostingRegressor(**GB_PARAMS, random_state=seed).fit(features, scores.mean(axis=1))
    model._bin_mapper.bin_thresholds_ = []
    return dict(model=model, offsets=scores.mean(axis=0) - scores.mean())


def shared_gb_predict(fit, features):
    return np.clip(fit["model"].predict(features)[:, None] + fit["offsets"], 0, 1)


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
