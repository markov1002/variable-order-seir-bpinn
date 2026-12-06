"""Read-only NUTS completion checks and formal forecast ranking policy."""
from collections import defaultdict
import json
import math
import re
from zipfile import BadZipFile

import numpy as np

from .fix1.workflow import chain_file
from .windows import ROOT, MODEL, read, sha


DIAGNOSTIC_FIELDS = (
    "country", "model", "origin", "cutoff", "chains_completed", "expected_draws_per_chain",
    "draws_per_chain", "divergences", "max_rhat", "min_bulk_ess", "min_tail_ess",
    "tree_depth_hits", "tree_depth_hit_rate", "tree_depth_draws_checked",
    "tree_depth_hits_per_chain", "tree_depth_hit_rates_per_chain",
    "max_tree_depth", "observed_max_tree_depth", "tree_depth_warning", "diagnostic_status", "failure_reason",
    "failed_diagnostic_variables",
)
RANK_FIELDS = (
    "country", "horizon", "target", "rule", "metric", "model", "score", "score_origins",
    "rank", "models_eligible", "models_with_complete_scores", "comparison_status",
)
READ_ERRORS = (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile)
CHAIN_PATH = re.compile(r"chains/chain_0[0-3]/completed\.npz\Z")


def is_gate_input(name):
    return name == "mcmc_diagnostics.json" or CHAIN_PATH.fullmatch(name) is not None


def diagnostic_inputs(all_tasks, base):
    """Track deletions, restorations and changes between aggregation runs."""
    inputs = {}
    for task in all_tasks:
        out = task.path(base)
        paths = [out / "mcmc_diagnostics.json", *(chain_file(out, i) for i in range(MODEL["chains"]))]
        for path in paths:
            try:
                digest = sha(path)
            except OSError:
                digest = None
            inputs[path.relative_to(base).as_posix()] = digest
    return inputs


def valid_number(value, lower=0, upper=None, *, positive=False):
    if type(value) not in (int, float):
        return False
    try:
        return (math.isfinite(value) and (value > lower if positive else value >= lower)
                and (upper is None or value <= upper))
    except OverflowError:
        return False


def checked(path, name, hashes):
    if hashes is not None and hashes.get(name) != sha(path):
        raise ValueError(f"{name} does not match the cutoff receipt")


def chain_data(path, index, expected):
    n, w, cap = (expected[k] for k in ("samples", "warmup", "max_tree_depth"))
    with np.load(path, allow_pickle=False) as z:
        if (z["complete"].item() is not True or z["smoke"].item() is not False or
                z["chain"].item() != index or z["samples"].item() != n or z["warmup"].item() != w):
            raise ValueError("chain completion, stage or declared budget is invalid")
        theta, coordinates = z["theta"], z["z"]
        if (theta.ndim != 2 or theta.shape[0] != n or theta.shape[1] == 0 or coordinates.shape != theta.shape
                or not np.isfinite(theta).all() or not np.isfinite(coordinates).all()):
            raise ValueError("invalid or incomplete formal draws")
        stages = z["stage"]
        if not np.array_equal(stages, np.r_[np.zeros(w), np.ones(n)]):
            raise ValueError("unexpected sampling stages or formal draw count")
        depths, divergences, acceptance = (z[k] for k in
            ("attempted_tree_depth", "divergence", "acceptance_probability"))
        if any(x.shape != stages.shape for x in (depths, divergences, acceptance)):
            raise ValueError("transition diagnostic lengths do not match the chain")
        d, v, a = (x[w:] for x in (depths, divergences, acceptance))
        if (not np.isfinite(d).all() or not np.all((d >= 1) & (d <= cap) & (d == np.floor(d)))
                or not np.isin(v, [0, 1]).all() or not np.isfinite(a).all() or not np.all((a >= 0) & (a <= 1))):
            raise ValueError("nonfinite or invalid formal transition diagnostics")
        contract = z["config_sha256"].item()
        if not isinstance(contract, str) or re.fullmatch(r"[0-9a-f]{64}", contract) is None:
            raise ValueError("missing or invalid sampling contract")
        return dict(draws=n, dimension=theta.shape[1], contract=contract, divergences=int(np.sum(v)),
                    tree_depth_hits=int(np.count_nonzero(d == cap)), observed_max_tree_depth=int(np.max(d)),
                    acceptance=float(a.mean()))


def tier_plan(tier_idx, expected):
    base = {k: expected[k] for k in ("chains", "warmup", "samples", "target_accept", "max_tree_depth")}
    if tier_idx == 0:
        return base
    escalations = read(ROOT / "config/vendor/sampling_plan.json").get("escalations", [])
    if type(tier_idx) is not int or not (1 <= tier_idx <= len(escalations)):
        raise ValueError(f"unsupported sampling_tier {tier_idx!r}")
    merged = dict(base, **escalations[tier_idx - 1])
    if merged["samples"] < expected["samples"] or merged["warmup"] < expected["warmup"]:
        raise ValueError("escalation tier cannot reduce declared formal budget")
    return merged


def cutoff_gate(task, out, expected=MODEL):
    """Reconcile saved diagnostics with the native completed chain archives."""
    problems, failures, chain_rows, verified = [], [], [], []
    hashes = None
    receipt = out / "completed.json"
    if receipt.exists():
        try:
            marker = read(receipt)
            if (marker["smoke"] is not False or marker["group"] != task.name or marker["origin"] != task.label
                    or not isinstance(marker["hashes"], dict)):
                raise ValueError("invalid formal cutoff receipt")
            hashes = marker["hashes"]
        except READ_ERRORS as exc:
            problems.append(f"cutoff receipt: {exc}")
    cs = {}
    try:
        name = "mcmc_diagnostics.json"
        checked(out / name, name, hashes)
        cs = read(out / name)
        if not isinstance(cs, dict):
            cs = {}
            raise ValueError("expected a diagnostic object")
    except READ_ERRORS as exc:
        problems.append(f"mcmc_diagnostics.json: {exc}")
    active_expected = expected
    try:
        active_expected = tier_plan(cs.get("sampling_tier", 0), expected)
    except READ_ERRORS as exc:
        problems.append(f"sampling_tier: {exc}")
    count, draws, cap = (active_expected[k] for k in ("chains", "samples", "max_tree_depth"))
    summaries = cs.get("chains")
    if not isinstance(summaries, list) or len(summaries) != count:
        problems.append(f"expected {count} per-chain summary entries")
        summaries = []
    expected_shape = cs.get("shape")
    if (not isinstance(expected_shape, list) or len(expected_shape) != 3 or
            any(type(v) is not int or v <= 0 for v in expected_shape) or expected_shape[:2] != [count, draws]):
        problems.append("missing or invalid diagnostic draw shape")
        expected_shape = None

    for i in range(count):
        path = chain_file(out, i)
        name = path.relative_to(out).as_posix()
        raw = {}
        try:
            checked(path, name, hashes)
            raw = chain_data(path, i, active_expected)
            verified.append(raw)
            if expected_shape and raw["dimension"] != expected_shape[2]:
                problems.append(f"chain {i}: parameter dimension mismatch")
        except READ_ERRORS as exc:
            problems.append(f"chain {i}: {exc}")
        summary = summaries[i] if summaries and isinstance(summaries[i], dict) else {}
        if (any(type(summary.get(k)) is not int or not 0 <= summary[k] <= draws
                for k in ("divergences", "max_depth_count"))
                or not valid_number(summary.get("acceptance"), upper=1)):
            problems.append(f"chain {i}: missing or invalid per-chain summary values")
        elif raw and (summary["divergences"] != raw["divergences"] or
                      summary["max_depth_count"] != raw["tree_depth_hits"] or
                      not math.isclose(summary["acceptance"], raw["acceptance"], abs_tol=1e-12)):
            problems.append(f"chain {i}: summary and native transitions disagree")
        # Retain diagnostic information independently of the ranking gate.
        rows = {**summary, "chain": i, "chain_completed": bool(raw), "draws": raw.get("draws"),
                "tree_depth_hits": raw.get("tree_depth_hits"), "max_tree_depth": cap,
                "observed_max_tree_depth": raw.get("observed_max_tree_depth"),
                "tree_depth_hit_rate": raw["tree_depth_hits"] / raw["draws"] if raw else None}
        chain_rows.append(rows)

    if len({x["contract"] for x in verified}) > 1 or len({x["dimension"] for x in verified}) > 1:
        problems.append("completed chains do not share a sampling contract and dimension")
    extrema = {}
    for out_key, src_key, threshold, is_high in (
        ("max_rhat", "max_rank_rhat", 1.01, True),
        ("min_bulk_ess", "min_bulk_ess", 400, False),
        ("min_tail_ess", "min_tail_ess", 400, False),
    ):
        value = cs.get(src_key)
        extrema[out_key] = value if valid_number(value, positive=True) else None
        if extrema[out_key] is None:
            problems.append(f"{src_key} is missing, nonfinite or invalid")
        elif (value > threshold if is_high else value < threshold):
            failures.append(f"{src_key} {'>' if is_high else '<'} {threshold}")
    failed_variables = cs.get("failed_diagnostic_variables")
    if type(failed_variables) is not int or failed_variables < 0:
        problems.append("failed_diagnostic_variables is missing or invalid")
    elif failed_variables and not failures:
        # The upstream extrema ignore nonfinite elements. Passing extrema alone
        # cannot certify all required diagnostics in this case.
        problems.append(f"{failed_variables} invalid or unaccounted variable diagnostics")
    divergences = sum(x["divergences"] for x in verified) if verified else None
    if divergences:
        failures.append(f"{divergences} formal divergences")
    upstream_passed = cs.get("passed")
    if type(upstream_passed) is not bool:
        problems.append("upstream diagnostic flag is missing or invalid")
    elif not problems and upstream_passed != (not failures):
        problems.append("upstream diagnostic flag disagrees with required values")
    hits = sum(x["tree_depth_hits"] for x in verified) if verified else None
    hit_rate = hits / (len(verified) * draws) if verified else None
    status = "INCOMPLETE" if problems else "FAIL" if failures else "PASS"
    return dict(country=task.country, model=task.model, origin=task.label, cutoff=task.cutoff,
                chains_completed=len(verified), expected_draws_per_chain=draws,
                draws_per_chain=json.dumps([r["draws"] for r in chain_rows]), divergences=divergences,
                **extrema, tree_depth_hits=hits, tree_depth_hit_rate=hit_rate, tree_depth_draws_checked=len(verified)*draws,
                tree_depth_hits_per_chain=json.dumps([r["tree_depth_hits"] for r in chain_rows]),
                tree_depth_hit_rates_per_chain=json.dumps([r["tree_depth_hit_rate"] for r in chain_rows]),
                max_tree_depth=cap, observed_max_tree_depth=max((x["observed_max_tree_depth"] for x in verified), default=None),
                tree_depth_warning="TREE_DEPTH_LIMIT_REACHED" if hits else "",
                diagnostic_status=status, failure_reason=" | ".join(problems + failures),
                failed_diagnostic_variables=failed_variables if type(failed_variables) is int and failed_variables>=0 else None), chain_rows


def model_eligibility(gates):
    groups = defaultdict(list)
    for row in gates:
        groups[row["country"], row["model"]].append(row)
    models = []
    for (country, model), rows in sorted(groups.items()):
        statuses = [r["diagnostic_status"] for r in rows]
        complete_five = len(rows) == 5 and {r["origin"] for r in rows} == {f"O{i}" for i in range(1, 6)}
        eligible = complete_five and all(s == "PASS" for s in statuses)
        reason = [f"{r['origin']} {r['diagnostic_status']}: {r['failure_reason']}"
                  for r in rows if r["diagnostic_status"] != "PASS"]
        if not complete_five:
            reason.append("expected five distinct cutoff records O1–O5")
        model_status = "INCOMPLETE" if not complete_five or "INCOMPLETE" in statuses else "PASS" if eligible else "FAIL"
        models.append(dict(country=country, model=model, total_cutoffs=len(rows), passed_cutoffs=statuses.count("PASS"),
                           failed_cutoffs=statuses.count("FAIL"),
                           incomplete_cutoffs=statuses.count("INCOMPLETE") + max(0, 5 - len({r["origin"] for r in rows})),
                           all_cutoffs_pass=eligible, ranking_eligible=eligible, diagnostic_status=model_status,
                           eligibility_status="ELIGIBLE" if eligible else "NOT_ELIGIBLE", exclusion_reason=" | ".join(reason)))
    totals = {r["country"]: sum(q["ranking_eligible"] for q in models if q["country"] == r["country"]) for r in models}
    for r in models:
        n = totals[r["country"]]
        r["country_ranking_status"] = ("NO_FORMAL_RANKING_AVAILABLE" if n == 0 else
                                       "SINGLE_ELIGIBLE_MODEL" if n == 1 else "ELIGIBLE_MODELS_AVAILABLE")
    return models


def formal_ranking(macros, eligibility):
    model_keys = {(r["country"], r["model"]) for r in eligibility if r["ranking_eligible"]}
    strata = defaultdict(list)
    for row in macros:
        if (row["country"], row["model"]) in model_keys:
            strata[row["country"], row["horizon"], row["target"], row["rule"]].append(row)
    result = []
    for (country, horizon, target, rule), rows in sorted(strata.items()):
        n_eligible = sum(c == country for c, _ in model_keys)
        for metric in ("WIS", "CRPS"):
            def has_score(row):
                return row.get(f"{metric}_origins") == 5 and valid_number(row.get(metric))
            ordered = sorted((r for r in rows if has_score(r)), key=lambda r: (r[metric], r["model"]))
            n_ranked = len(ordered)
            rankable = n_ranked >= 2
            status = ("RANKED" if rankable else "SINGLE_ELIGIBLE_MODEL" if n_eligible == 1 else
                      "INSUFFICIENT_COMPARABLE_MODELS")
            for r in ordered + sorted((r for r in rows if not has_score(r)), key=lambda r: r["model"]):
                scored = has_score(r)
                result.append(dict(country=country, horizon=horizon, target=target, rule=rule, metric=metric,
                                   model=r["model"], score=r[metric] if scored else None,
                                   score_origins=r.get(f"{metric}_origins", 0),
                                   rank=1 + sum(q[metric] < r[metric] for q in ordered) if scored and rankable else None,
                                   models_eligible=n_eligible, models_with_complete_scores=n_ranked,
                                   comparison_status=status if scored or not rankable else "INCOMPLETE_SCORE"))
    return result
