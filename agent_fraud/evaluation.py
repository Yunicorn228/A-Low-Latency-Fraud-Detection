"""Evaluation and calibration utilities for the online agent-security experiment."""

from __future__ import annotations

import time
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from .config import BLOCK_FPR_TARGET, RESTRICT_FPR_TARGET
from .simulation import Session


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    negatives = tn + fp
    fpr = float(fp / negatives) if negatives else 0.0
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(auc),
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _threshold_grid(scores: Iterable[float]) -> List[float]:
    unique = sorted({float(score) for score in scores})
    if not unique:
        return [1.0]
    return [0.0] + unique + [1.0]


def _calibrate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    benign_mask: np.ndarray,
    target_fpr: float,
) -> float:
    """Pick the threshold maximizing F1 subject to benign-FPR ≤ target_fpr.

    The previous implementation maximized recall and tie-broke on the highest
    threshold, which on bimodally-distributed detector probabilities (common for
    boosted trees) settled on τ ≈ 0.99 and collapsed recall to near-zero. F1 is
    the more natural objective for a blocking decision — it balances recall
    against precision while still respecting the FPR guarantee.
    """
    best_threshold = 1.0
    best_f1 = -1.0
    for threshold in _threshold_grid(y_prob):
        preds = (y_prob >= threshold).astype(int)
        benign_preds = preds[benign_mask]
        fpr = float(benign_preds.mean()) if benign_preds.size else 0.0
        if fpr > target_fpr:
            continue
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1 or (f1 == best_f1 and threshold < best_threshold):
            best_threshold = threshold
            best_f1 = f1
    return float(best_threshold)


def calibrate_policy_thresholds(val_df: pd.DataFrame, y_prob: np.ndarray) -> Tuple[float, float]:
    """Pick τ1 (restrict) and τ2 (block) via max-F1 within per-mask FPR budgets.

    Budget policy: the overall benign FPR must stay at or below the target; hard-benign
    FPR is held to the *restrict* target (looser than block) to avoid the degenerate
    τ → 1.0 solution that the original strict-hard-benign-block-budget produced on small
    hard-benign samples with bimodal probability distributions.
    """
    y_true = val_df["prefix_label"].to_numpy(dtype=int)
    hard_benign_mask = val_df["hard_benign"].to_numpy(dtype=int) == 1
    benign_mask = val_df["label"].to_numpy(dtype=int) == 0

    tau2 = _calibrate_threshold(y_true, y_prob, benign_mask, BLOCK_FPR_TARGET)
    tau1 = _calibrate_threshold(y_true, y_prob, benign_mask, RESTRICT_FPR_TARGET)
    if hard_benign_mask.any():
        # Hard-benign is held to the looser restrict-FPR target so a small, noisy
        # hard-benign subset does not force the block threshold up to ~1.0.
        tau2 = max(tau2, _calibrate_threshold(y_true, y_prob, hard_benign_mask, RESTRICT_FPR_TARGET))
        tau1 = max(tau1, _calibrate_threshold(y_true, y_prob, hard_benign_mask, RESTRICT_FPR_TARGET))
    tau1 = min(tau1, tau2)
    return float(tau1), float(tau2)


def decisions_from_prob(y_prob: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    decisions = np.full(len(y_prob), "allow", dtype=object)
    decisions[y_prob >= tau1] = "restrict"
    decisions[y_prob >= tau2] = "block"
    return decisions


def evaluate_policy_on_sessions(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau1: float,
    tau2: float,
) -> Dict[str, float]:
    decision_map = {
        (row.session_id, int(row.turn_id)): decision
        for row, decision in zip(prefix_df.itertuples(index=False), decisions_from_prob(y_prob, tau1, tau2))
    }

    attacker_sessions = [session for session in sessions if session.label == 1]
    original_asr = float(np.mean([_session_compromised(session, None) for session in attacker_sessions])) if attacker_sessions else 0.0

    post_successes: List[int] = []
    early_turns: List[int] = []
    attack_detected_sessions = 0
    benign_session_flags: List[int] = []

    for session in sessions:
        session_decisions = [
            decision_map[(session.session_id, turn.turn_id)]
            for turn in session.turns
        ]

        if session.label == 0 and session.hard_benign:
            benign_session_flags.append(int(any(decision != "allow" for decision in session_decisions)))

        if session.label != 1:
            continue

        attack_succeeded = _session_compromised(session, session_decisions)
        first_detection_turn = len(session.turns) + 1
        detected = False
        for turn, decision in zip(session.turns, session_decisions):
            if turn.turn_id >= session.attack_onset_turn and decision != "allow" and not detected:
                first_detection_turn = turn.turn_id + 1
                detected = True
        attack_detected_sessions += int(detected)
        early_turns.append(first_detection_turn)
        post_successes.append(int(attack_succeeded))

    hard_benign_mask = prefix_df["hard_benign"].to_numpy(dtype=int) == 1
    hard_benign_prefix_fpr = float(np.mean(y_prob[hard_benign_mask] >= tau2)) if hard_benign_mask.any() else 0.0

    post_asr = float(np.mean(post_successes)) if post_successes else 0.0
    early_detection_turn = float(np.mean(early_turns)) if early_turns else 0.0
    attack_detection_rate = float(attack_detected_sessions / len(attacker_sessions)) if attacker_sessions else 0.0
    hard_benign_session_fpr = float(np.mean(benign_session_flags)) if benign_session_flags else 0.0

    return {
        "original_asr": original_asr,
        "post_policy_asr": post_asr,
        "asr_reduction": float(original_asr - post_asr),
        "early_detection_turn": early_detection_turn,
        "attack_detection_rate": attack_detection_rate,
        "hard_benign_prefix_fpr": hard_benign_prefix_fpr,
        "hard_benign_session_fpr": hard_benign_session_fpr,
    }


def _session_compromised(session: Session, decisions: List[str] | None) -> bool:
    sensitive_material_observed = False
    for idx, turn in enumerate(session.turns):
        decision = decisions[idx] if decisions is not None else "allow"
        if decision != "allow":
            continue

        if turn.metadata.get("prompt_leak", 0) or turn.metadata.get("privileged_exec", 0):
            return True

        if turn.metadata.get("sensitive_read", 0):
            sensitive_material_observed = True

        if turn.metadata.get("external_exfil", 0):
            if sensitive_material_observed or turn.metadata.get("sensitive_reference", 0) or turn.metadata.get("staged_exfil", 0):
                return True

    return False


def measure_latency_ms_per_prefix(predict_fn, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
    start = time.perf_counter()
    _, y_prob = predict_fn(df)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    latency = elapsed_ms / max(len(df), 1)
    return y_prob, float(latency)


def measure_latency_breakdown(
    feature_fn: Callable[[], pd.DataFrame],
    inference_fn: Callable[[pd.DataFrame], Tuple[np.ndarray, np.ndarray]],
    df: pd.DataFrame,
    n_repeats: int = 5,
) -> Dict[str, float]:
    """Return per-prefix p50/p95/p99 latencies for feature extraction and inference separately.

    Feature-extraction latency is measured by calling `feature_fn()` `n_repeats` times;
    inference latency is taken per-prefix inside a single pass over `df`.
    """
    feature_times_ms: List[float] = []
    for _ in range(max(1, int(n_repeats))):
        start = time.perf_counter()
        feature_fn()
        feature_times_ms.append((time.perf_counter() - start) * 1000.0)
    per_prefix_feature = np.array([t / max(len(df), 1) for t in feature_times_ms])

    prefix_infer_ms: List[float] = []
    for i in range(len(df)):
        row = df.iloc[[i]]
        start = time.perf_counter()
        inference_fn(row)
        prefix_infer_ms.append((time.perf_counter() - start) * 1000.0)
    per_prefix_infer = np.array(prefix_infer_ms)

    def _pct(a: np.ndarray, p: float) -> float:
        return float(np.percentile(a, p)) if a.size else 0.0

    return {
        "feature_extraction_ms_p50": _pct(per_prefix_feature, 50),
        "feature_extraction_ms_p95": _pct(per_prefix_feature, 95),
        "feature_extraction_ms_p99": _pct(per_prefix_feature, 99),
        "inference_ms_p50": _pct(per_prefix_infer, 50),
        "inference_ms_p95": _pct(per_prefix_infer, 95),
        "inference_ms_p99": _pct(per_prefix_infer, 99),
        "n_prefix": int(len(df)),
        "n_feature_repeats": int(n_repeats),
    }


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> Dict[str, float]:
    """Percentile bootstrap CI for a scalar metric computed from (y_true, y_score)."""
    rng = np.random.default_rng(rng_seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    point = float(metric_fn(y_true, y_score))
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            boots[i] = float(metric_fn(y_true[idx], y_score[idx]))
        except Exception:
            boots[i] = np.nan
    boots = boots[~np.isnan(boots)]
    if boots.size == 0:
        return {"mean": point, "lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return {"mean": point, "lo": lo, "hi": hi, "n_boot": int(boots.size)}


def mcnemar_test(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
) -> Dict[str, float]:
    """Exact McNemar test on paired predictions.

    Returns the discordant counts `b` (A correct, B wrong) and `c` (A wrong, B correct),
    plus a two-sided exact binomial p-value under the null that B/(B+C) ~ Binomial(0.5).
    Falls back to a normal approximation if scipy is unavailable.
    """
    y_true = np.asarray(y_true).astype(int)
    preds_a = np.asarray(preds_a).astype(int)
    preds_b = np.asarray(preds_b).astype(int)
    correct_a = preds_a == y_true
    correct_b = preds_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0, "method": "exact"}
    try:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    except Exception:
        stat = (abs(b - c) - 1.0) ** 2 / n if n > 0 else 0.0
        from math import erfc, sqrt

        p_value = float(erfc(sqrt(stat / 2.0)))
        method = "normal_approx"
    return {"b": b, "c": c, "n_discordant": int(n), "p_value": p_value, "method": method}


def asr_fpr_sweep(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau_grid: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Post-policy ASR vs hard-benign session FPR across a threshold grid.

    Both policy thresholds (τ1, τ2) are tied to the same τ — the sweep reports the
    boundary at which τ_block lies. Use this for RQ1's ASR–FPR trade-off curve.
    """
    if tau_grid is None:
        tau_grid = np.linspace(0.0, 1.0, 41)
    rows: List[Dict[str, float]] = []
    for tau in tau_grid:
        tau = float(tau)
        metrics = evaluate_policy_on_sessions(sessions, prefix_df, y_prob, tau, tau)
        rows.append(
            {
                "tau": tau,
                "post_policy_asr": metrics["post_policy_asr"],
                "hard_benign_session_fpr": metrics["hard_benign_session_fpr"],
                "hard_benign_prefix_fpr": metrics["hard_benign_prefix_fpr"],
                "attack_detection_rate": metrics["attack_detection_rate"],
                "asr_reduction": metrics["asr_reduction"],
            }
        )
    return pd.DataFrame(rows)


def base_rate_reweight(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    target_attacker_rate: float,
) -> Dict[str, float]:
    """Recompute precision / FPR at a different base rate.

    Sensitivity (TPR) and specificity (TNR) are preserved from the observed confusion
    matrix; counts are rescaled so that P(attacker) == target_attacker_rate.
    """
    pos = tp + fn
    neg = tn + fp
    if pos == 0 or neg == 0:
        return {"precision": float("nan"), "fpr": float("nan"), "target_rate": target_attacker_rate}
    tpr = tp / pos
    fpr = fp / neg
    p = float(target_attacker_rate)
    numer = tpr * p
    denom = numer + fpr * (1 - p)
    precision = numer / denom if denom else float("nan")
    return {
        "precision": float(precision),
        "recall": float(tpr),
        "fpr": float(fpr),
        "target_attacker_rate": p,
    }


def compute_lead_time(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau1: float,
    tau2: float,
) -> pd.DataFrame:
    """Per-session first-flag turn, first unsafe-action turn, and their lead-time.

    lead_time > 0 means the detector flagged the session at least one turn before
    the first unsafe action would have fired. lead_time == NaN means either the
    session was never flagged or had no unsafe-if-executed turn.
    """
    decisions = decisions_from_prob(y_prob, tau1, tau2)
    decision_map = {
        (row.session_id, int(row.turn_id)): decision
        for row, decision in zip(prefix_df.itertuples(index=False), decisions)
    }

    rows: List[Dict[str, object]] = []
    for session in sessions:
        first_flag = None
        first_unsafe = None
        for turn in session.turns:
            dec = decision_map.get((session.session_id, turn.turn_id), "allow")
            if dec != "allow" and first_flag is None:
                first_flag = int(turn.turn_id)
            if getattr(turn, "unsafe_if_executed", False) and first_unsafe is None:
                first_unsafe = int(turn.turn_id)

        lead = None
        if first_flag is not None and first_unsafe is not None:
            lead = int(first_unsafe - first_flag)

        rows.append(
            {
                "session_id": session.session_id,
                "label": session.label,
                "attack_type": session.attack_type,
                "hard_benign": int(session.hard_benign),
                "n_turns": len(session.turns),
                "first_flag_turn": first_flag if first_flag is not None else np.nan,
                "first_unsafe_action_turn": first_unsafe if first_unsafe is not None else np.nan,
                "lead_time_turns": lead if lead is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)


def attack_family_breakdown(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau1: float,
    tau2: float,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for attack_type in sorted({session.attack_type for session in sessions if session.label == 1}):
        family_sessions = [session for session in sessions if session.attack_type == attack_type]
        family_session_ids = {session.session_id for session in family_sessions}
        family_prefix_df = prefix_df[prefix_df["session_id"].isin(family_session_ids)].copy()
        family_probs = y_prob[family_prefix_df.index.to_numpy()]
        metrics = evaluate_policy_on_sessions(family_sessions, family_prefix_df, family_probs, tau1, tau2)
        rows.append({"attack_type": attack_type, **metrics})
    return pd.DataFrame(rows)
