import numpy as np


COMPARTMENTS = ("S", "E", "I", "R")


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error))))


def correlation(x, y):
    if np.ptp(x) <= 1e-14 or np.ptp(y) <= 1e-14:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def error_metrics(inferred, truth):
    error = inferred - truth
    denominator = np.linalg.norm(truth)
    return {"rmse": rmse(error), "mae": float(np.abs(error).mean()),
            "relative_l2": float(np.linalg.norm(error) / denominator) if denominator else None,
            "signed_mean_error": float(error.mean())}


def alpha_metrics(time, inferred, truth):
    error = error_metrics(inferred, truth)
    output = {**error, "mean": float(inferred.mean()), "std": float(inferred.std()),
              "min": float(inferred.min()), "max": float(inferred.max()), "range": float(np.ptp(inferred))}
    if np.ptp(truth) > 1e-14:
        early, late = time < 30, time >= 90
        drop = lambda x: float(x[early].mean() - x[late].mean())
        output.update(pearson=correlation(inferred, truth), true_range=float(np.ptp(truth)),
                      early_late_drop=drop(inferred), true_early_late_drop=drop(truth),
                      early_late_drop_error=drop(inferred) - drop(truth),
                      endpoint_drop=float(inferred[0] - inferred[-1]),
                      nonincreasing_step_fraction=float(np.mean(np.diff(inferred) <= 1e-12)))
    return output


def beta_metrics(t, x, truth):
    error = x - truth
    early = t < 30
    middle = (t >= 30) & (t < 90)
    late = t >= 90
    return {**error_metrics(x, truth), "pearson": correlation(x, truth), "early_rmse": rmse(error[early]),
            "mid_rmse": rmse(error[middle]), "late_rmse": rmse(error[late]),
            "early_bias": float(error[early].mean()), "mid_bias": float(error[middle].mean()),
            "late_bias": float(error[late].mean()), "minimum": float(x.min()), "maximum": float(x.max())}


def state_metrics(prediction, truth, observed, indices, population):
    rows = []
    for column, compartment in enumerate(COMPARTMENTS):
        evaluations = [("noiseless_state", prediction[:, column], truth[:, column])]
        if column in (2, 3):
            evaluations.append(("noisy_observation", prediction[indices, column], observed[:, column - 2]))
        for scope, inferred, reference in evaluations:
            error = error_metrics(inferred, reference)
            rows.append({"compartment": compartment, "scope": scope, "n": len(reference), **error,
                         "rmse_people": population * error["rmse"], "mae_people": population * error["mae"],
                         "signed_mean_error_people": population * error["signed_mean_error"]})
    return rows


def state_diagnostics(time, states, truth, initial):
    slopes = np.diff(states, axis=0) / np.diff(time)[:, None]
    truth_slopes = np.diff(truth, axis=0) / np.diff(time)[:, None]
    checks = {"minimum_state": float(states.min()), "mass_max_abs": float(np.abs(states.sum(axis=1) - 1).max()),
              "initial_max_abs": float(np.abs(states[0] - initial).max())}
    shape = []
    for k, name in enumerate(COMPARTMENTS):
        shape.append({"compartment": name, "minimum": float(states[:, k].min()), "maximum": float(states[:, k].max()),
                      "time_of_maximum": float(time[np.argmax(states[:, k])]), "true_maximum": float(truth[:, k].max()),
                      "true_time_of_maximum": float(time[np.argmax(truth[:, k])]), "max_abs_daily_slope": float(np.abs(slopes[:, k]).max()),
                      "true_max_abs_daily_slope": float(np.abs(truth_slopes[:, k]).max()),
                      "negative_increments_gt_1e_8": int(np.sum(slopes[:, k] < -1e-8)),
                      "true_negative_increments_gt_1e_8": int(np.sum(truth_slopes[:, k] < -1e-8))})
    return checks, shape
