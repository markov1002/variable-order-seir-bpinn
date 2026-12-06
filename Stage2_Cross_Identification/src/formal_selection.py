import math

import numpy as np

from .formal_training import OUT, PILOT, REPEATS, folder, observation_path
from .io import DATASETS, MODELS, read_json, write_csv, write_json


SELECTION = OUT / "C_model_selection"
CRITERIA = ("aic", "bic")


def score(days, observed, prediction_time, prediction_state, config, expected_mse, full_k, alpha_k):
    index = np.searchsorted(prediction_time, days)
    if not np.array_equal(prediction_time[index], days):
        raise ValueError("Prediction grid does not include the full observation grid")
    predicted = prediction_state[index, 2:]
    if days[0] != 0 or not np.array_equal(predicted[0], observed[0]):
        raise ValueError("Hard initial condition does not match the frozen observation")
    scale = config["noise"] * np.maximum(abs(observed), config["observation_floor"])
    square = ((observed - predicted) / scale)**2
    if not math.isclose(float(square.mean()), expected_mse, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Observation likelihood scores do not match the training observation term")
    effective = days > 0
    n = square[effective].size
    if n != 240 or square.size != 242:
        raise ValueError("Unexpected likelihood or training sample count")
    chi2 = float(square[effective].sum())
    log_norm = float(np.log(2 * np.pi * scale[effective]**2).sum())
    deviance = chi2 + log_norm
    return {"n": n, "training_obs_entries": square.size, "excluded_hard_initial_entries": square.size - n,
            "k_full": full_k, "k_alpha": alpha_k, "training_obs_mse_verified": float(square.mean()),
            "chi_square": chi2, "log_normalization": log_norm, "minus2_log_L_obs": deviance,
            "aic": deviance + 2 * full_k, "bic": deviance + math.log(n) * full_k,
            "aic_alpha_only": deviance + 2 * alpha_k, "bic_alpha_only": deviance + math.log(n) * alpha_k}


def run(config, formal_config, counts):
    score_rows, decisions = [], []
    for group in REPEATS:
        is_pilot = group == "pilot_seed0"
        for data in DATASETS:
            obs_group = "control" if is_pilot else group
            with np.load(observation_path(obs_group, data), allow_pickle=False) as file:
                if set(file.files) != {"time", "observed_ir"}:
                    raise ValueError("Model selection uses the observation-only archive")
                days, observed = file["time"], file["observed_ir"]
            rows = []
            for model in MODELS:
                key = f"{data}_{model}"
                location = PILOT / key if is_pilot else folder(group, key)
                diagnostics = read_json(location / "diagnostics.json")
                mse = diagnostics["selected" if is_pilot else "final"]["obs"]
                with np.load(location / "predictions.npz", allow_pickle=False) as prediction:
                    result = score(days, observed, prediction["time"], prediction["state"], config, mse,
                                   counts[model], counts[model] - counts["M0"])
                if result["n"] != formal_config["ic_score_samples"]:
                    raise ValueError("Formal likelihood sample count differs from the frozen plan")
                rows.append({"repeat": group, "data": data, "model": model, **result})
            for criterion in CRITERIA:
                ranking = sorted(rows, key=lambda row: (row[criterion], MODELS.index(row["model"])))
                only = sorted(rows, key=lambda row: (row[f"{criterion}_alpha_only"], MODELS.index(row["model"])))
                if [row["model"] for row in ranking] != [row["model"] for row in only]:
                    raise ValueError("Subtracting common complexity changed the ranking")
                winner, runner_up = ranking[:2]
                decision = {"repeat": group, "data": data, "criterion": criterion.upper(), "chosen_model": winner["model"],
                            "runner_up": runner_up["model"], "winner_score": winner[criterion],
                            "margin_to_second": runner_up[criterion] - winner[criterion]}
                decisions.append(decision)
                for rank, row in enumerate(ranking, 1):
                    row.update({f"delta_{criterion}": row[criterion] - winner[criterion], f"rank_{criterion}": rank})
            score_rows.extend(rows)

    # Mechanism labels are applied after each observation-only ranking is complete.
    target = dict(zip(DATASETS, MODELS))
    for row in decisions:
        row["true_model"] = target[row["data"]]
        row["correct"] = row["chosen_model"] == row["true_model"]
    accuracy, confusion = [], []
    for scope in ("formal",):
        scope_rows = [row for row in decisions if (row["repeat"] == "pilot_seed0") == (scope == "pilot_seed0")]
        for criterion in ("AIC", "BIC"):
            for data in (*DATASETS, "all"):
                matching = [r for r in scope_rows if r["criterion"] == criterion and (data == "all" or r["data"] == data)]
                correct = sum(r["correct"] for r in matching)
                accuracy.append({"scope": scope, "criterion": criterion, "data": data, "correct": correct,
                                 "total": len(matching), "accuracy": correct / len(matching)})
                if data != "all":
                    for model in MODELS:
                        confusion.append({"scope": scope, "criterion": criterion, "data": data, "true_model": target[data],
                                          "chosen_model": model, "count": sum(r["chosen_model"] == model for r in matching)})
    for name, entries in (("model_selection_scores", score_rows), ("model_selection_accuracy", accuracy)):
        write_csv(OUT / f"{name}.csv", entries)
    write_csv(SELECTION / "selection_decisions.csv", decisions)
    write_csv(SELECTION / "model_selection_confusion.csv", confusion)
    write_json(SELECTION / "likelihood_definition.json", {"training_mse_n": 242, "scored_n": 240, "excluded_days": [0],
               "criterion": "Independent Gaussian working likelihood with observation-derived fixed scales",
               "includes_physics_or_penalties": False, "nominal_trainable_counts": counts,
               "pilot_source": str(PILOT), "pilot_excluded_from_formal": True,
               "tie_rule": "exact score ties resolved in order M0, M1, M2"})
    return score_rows, decisions, accuracy, confusion
