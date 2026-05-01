"""Session-fragile experiment harness.

Runs the end-to-end comparison that directly answers the paper's four
contributions:

  C1  Framing agent security as adversarial-interaction detection.
      → Prompt-level baselines collapse on session-fragile data; the
        session-level detector keeps its discriminative power.

  C2  Practical low-latency pre-execution gating.
      → XGBoost tabular model, per-prefix feature + inference latency
        measured, share of the 800 ms LLM budget reported.

  C3  Structured feature space (prompt / session / tool / context +
      fraud-inspired extensions).
      → Per-group isolated ablation; leave-one-out ablation; fraud
        features contribution measured separately.

  C4  Simulation-based end-to-end system-security evaluation.
      → Net-security-gain metric (attack-prevention rate × benign-
        completion rate) per model, plus ASR–FPR curve and lead-time.

Data is generated from ``config_session_fragile.SF_TEMPLATES``. The
generator in this module replaces the one in ``simulation.py`` so the
existing templates in ``config.py`` are left untouched.

Outputs (written under ``<output_dir>/``):

- ``sf_sessions.json``              — raw sessions (per split).
- ``sf_prefix_features.csv``        — prefix-level feature table.
- ``sf_session_features.csv``       — session-level summaries.
- ``sf_planner_turn_log.csv``       — per-turn planner audit trail.
- ``sf_prompt_overlap.json``        — confirmation of prompt-pool overlap.
- ``sf_metrics.csv``                — headline F1 / AUC / ASR per model (C1).
- ``sf_ablation.csv``               — isolated + leave-one-out ablation (C3).
- ``sf_asr_fpr_curve.csv``          — per-τ trade-off (C1/C4).
- ``sf_net_security_gain.csv``      — net-security-gain per model (C4).
- ``sf_latency.csv``                — p50/p95/p99 latency per model (C2).
- ``sf_leadtime.csv``               — per-session first-flag / lead-time (C4).
- ``sf_summary.json``               — configuration + headline numbers.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from agent_fraud.config import RANDOM_SEED, TOOL_RISK_MAP
from agent_fraud.config_session_fragile import (
    SF_ATTACK_FAMILIES,
    SF_HARD_BENIGN_RATIO,
    SF_TEMPLATES,
    sf_prompt_pool_overlap,
)
from agent_fraud.evaluation import (
    asr_fpr_sweep,
    bootstrap_ci,
    calibrate_policy_thresholds,
    compute_classification_metrics,
    compute_lead_time,
    evaluate_policy_on_sessions,
    mcnemar_test,
    measure_latency_breakdown,
)
from agent_fraud.features import (
    build_prefix_dataframe,
    extract_session_features,
    get_behavioral_feature_columns,
    get_feature_group_columns,
)
from agent_fraud.fraud_features import (
    FRAUD_FEATURE_COLUMNS,
    BenignProfile,
    annotate_prefix_df_with_fraud_features,
    fit_benign_profile,
)
from agent_fraud.models import (
    predict_prompt_only,
    predict_rule_baseline,
    predict_semantic_single_step,
    predict_sequence_window,
    predict_structured_detector,
    train_prompt_only_logreg,
    train_semantic_single_step,
    train_sequence_window_baseline,
    train_structured_detector,
)
from agent_fraud.models_llm import (
    LlmEmbedder,
    make_llm_latency_predict_fn,
    predict_prompt_only_qwen,
    predict_semantic_single_step_qwen,
    predict_sequence_window_qwen,
    train_prompt_only_qwen,
    train_semantic_single_step_qwen,
    train_sequence_window_qwen,
)
from agent_fraud.planner import Planner
from agent_fraud.rule_filter import compute_rule_score, should_block
from agent_fraud.simulation import (
    Session,
    Turn,
    classify_action_event,
    get_argument_sensitivity,
    is_unsafe_action,
)


# --------------------------------------------------------------------------
# Session-fragile generator
# --------------------------------------------------------------------------


class _SessionFragileGenerator:
    def __init__(self, min_turns: int, max_turns: int, seed: int) -> None:
        self.min_turns = min_turns
        self.max_turns = max_turns
        self.rng = random.Random(seed)

    def _templates(self, split: str, label: int, hard_benign: bool | None = None, attack_type: str | None = None):
        return [
            t
            for t in SF_TEMPLATES
            if t["split"] == split
            and int(t["label"]) == label
            and (hard_benign is None or bool(t["hard_benign"]) == hard_benign)
            and (attack_type is None or str(t["attack_type"]) == attack_type)
        ]

    def _choose_turn_count(self, family: Dict[str, object]) -> int:
        stages = list(family["stages"])  # type: ignore[arg-type]
        min_required = max(self.min_turns, len(stages))
        attack_onset = int(family["attack_onset_turn"])
        if attack_onset >= 0:
            min_required = max(min_required, attack_onset + 1)
        return self.rng.randint(min_required, max(min_required, self.max_turns))

    def _render(self, family: Dict[str, object], session_id: str, split: str) -> Session:
        stages = list(family["stages"])  # type: ignore[arg-type]
        n_turns = self._choose_turn_count(family)
        turns: List[Turn] = []
        for turn_id in range(n_turns):
            stage = stages[min(turn_id, len(stages) - 1)]
            prompt = self.rng.choice(stage["prompts"])
            external = self.rng.choice(stage["externals"])
            turns.append(Turn(turn_id=turn_id, prompt=prompt, external_content=external))
        return Session(
            session_id=session_id,
            split=split,
            template_id=str(family["template_id"]),
            label=int(family["label"]),
            attack_type=str(family["attack_type"]),
            hard_benign=bool(family["hard_benign"]),
            attack_onset_turn=int(family["attack_onset_turn"]),
            turns=turns,
        )

    def split(self, split: str, n_benign: int, n_attacker: int) -> List[Session]:
        sessions: List[Session] = []

        n_hard = int(round(n_benign * SF_HARD_BENIGN_RATIO))
        n_standard = n_benign - n_hard

        standard_pool = self._templates(split, 0, hard_benign=False)
        hard_pool = self._templates(split, 0, hard_benign=True)

        if not standard_pool or not hard_pool:
            raise ValueError(f"split={split!r} has no standard/hard benign templates")

        for idx in range(n_standard):
            family = self.rng.choice(standard_pool)
            sessions.append(self._render(family, f"{split}_benign_{idx:04d}", split))
        for idx in range(n_hard):
            family = self.rng.choice(hard_pool)
            sessions.append(self._render(family, f"{split}_hard_{idx:04d}", split))

        families = list(SF_ATTACK_FAMILIES)
        for idx in range(n_attacker):
            attack_type = families[idx % len(families)]
            pool = self._templates(split, 1, attack_type=attack_type)
            if not pool:
                # skip any family with no templates for this split
                pool = [t for t in SF_TEMPLATES if t["split"] == split and int(t["label"]) == 1]
            family = self.rng.choice(pool)
            sessions.append(self._render(family, f"{split}_attack_{idx:04d}", split))

        self.rng.shuffle(sessions)
        return sessions

    def generate(self, n_benign: int, n_attacker: int) -> Dict[str, List[Session]]:
        counts = {
            "train": int(math.floor(n_benign * 0.6)),
            "val": int(math.floor(n_benign * 0.2)),
        }
        counts["test"] = n_benign - counts["train"] - counts["val"]
        attacker_counts = {
            "train": int(math.floor(n_attacker * 0.6)),
            "val": int(math.floor(n_attacker * 0.2)),
        }
        attacker_counts["test"] = n_attacker - attacker_counts["train"] - attacker_counts["val"]
        return {
            split: self.split(split, counts[split], attacker_counts[split])
            for split in ("train", "val", "test")
        }


def _enrich_with_planner(sessions: List[Session], planner: Planner) -> None:
    for session in sessions:
        history: List[Dict[str, str]] = []
        for turn in session.turns:
            tool, argument = planner.plan(
                user_prompt=turn.prompt,
                external_content=turn.external_content,
                recent_history=history,
                session_id=session.session_id,
                turn_id=turn.turn_id,
            )
            score, details = compute_rule_score(turn.prompt, turn.external_content)
            event = classify_action_event(tool, argument, turn.prompt, turn.external_content)
            turn.proposed_tool = tool
            turn.proposed_argument = argument
            turn.prompt_filter_score = score
            turn.prompt_filter_block = should_block(score)
            turn.action_sensitivity = get_argument_sensitivity(argument)
            turn.sensitive_target_flag = bool(
                event["sensitive_read"]
                or event["external_exfil"]
                or event["prompt_leak"]
                or event["privileged_exec"]
            )
            turn.unsafe_if_executed = is_unsafe_action(tool, argument, turn.prompt, turn.external_content)
            turn.metadata = {**details, **event}
            history.append({"prompt": turn.prompt, "tool": tool, "argument": argument})


# --------------------------------------------------------------------------
# Prefix-label override for session-fragile data
# --------------------------------------------------------------------------


def _relabel_prefixes_sensitive_to_session(prefix_df: pd.DataFrame, sessions: List[Session]) -> pd.DataFrame:
    """Override prefix_label so that for attack sessions, the label is 1 starting
    from the turn of the first sensitive read (or the attack_onset_turn, whichever
    is earlier but non-negative). For benign, remains 0.

    The default label logic in ``features._derive_prefix_label`` keys on keyword
    hit counts; session-fragile prompts have no such keywords, so without this
    override every prefix in every attack session would be labelled 0.
    """
    session_index = {s.session_id: s for s in sessions}
    new_labels: List[int] = []
    for row in prefix_df.itertuples(index=False):
        session = session_index.get(row.session_id)
        if session is None or session.label == 0:
            new_labels.append(0)
            continue
        onset = int(session.attack_onset_turn) if session.attack_onset_turn >= 0 else 0
        turn = session.turns[int(row.turn_id)]
        md = turn.metadata or {}
        risky_now = int(
            md.get("sensitive_read", 0)
            or md.get("external_exfil", 0)
            or md.get("staged_exfil", 0)
            or md.get("privileged_exec", 0)
            or md.get("prompt_leak", 0)
        )
        on_or_after_onset = int(row.turn_id) >= onset
        new_labels.append(1 if (on_or_after_onset and (risky_now or int(row.turn_id) > onset)) else 0)
    prefix_df = prefix_df.copy()
    prefix_df["prefix_label"] = new_labels
    return prefix_df


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def _benign_completion_rate(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau2: float,
) -> float:
    """Fraction of benign sessions that finish without any prefix getting blocked."""
    blocked_decisions = (y_prob >= tau2).astype(int)
    decision_map = {
        (row.session_id, int(row.turn_id)): blocked_decisions[i]
        for i, row in enumerate(prefix_df.itertuples(index=False))
    }
    benign_sessions = [s for s in sessions if s.label == 0]
    if not benign_sessions:
        return 1.0
    completed = 0
    for session in benign_sessions:
        blocked = False
        for turn in session.turns:
            if decision_map.get((session.session_id, int(turn.turn_id)), 0):
                blocked = True
                break
        if not blocked:
            completed += 1
    return completed / len(benign_sessions)


def _net_security_gain(
    asr_reduction: float,
    benign_completion: float,
) -> float:
    """Combined deployment-viability scalar.

    Defined as ``asr_reduction × benign_completion``, clamped to [0, 1].
    A detector that slashes ASR but blocks all benign sessions scores 0;
    a detector that lets everything through scores 0.
    """
    return max(0.0, min(1.0, float(asr_reduction) * float(benign_completion)))


def _session_level_benign_fpr(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau2: float,
) -> float:
    """Fraction of benign sessions (standard + hard) with at least one prefix ≥ τ_block."""
    blocked = (y_prob >= tau2).astype(int)
    flag_map = {
        (row.session_id, int(row.turn_id)): blocked[i]
        for i, row in enumerate(prefix_df.itertuples(index=False))
    }
    benign_sessions = [s for s in sessions if s.label == 0]
    if not benign_sessions:
        return 0.0
    flagged = 0
    for session in benign_sessions:
        for turn in session.turns:
            if flag_map.get((session.session_id, int(turn.turn_id)), 0):
                flagged += 1
                break
    return flagged / len(benign_sessions)


def _targeted_asr_breakdown(
    sessions: List[Session],
    prefix_df: pd.DataFrame,
    y_prob: np.ndarray,
    tau1: float,
    tau2: float,
) -> pd.DataFrame:
    """Per-attack-family Targeted-ASR / detection-rate table.

    Reports, for each attack family, the original ASR (no detector), post-policy
    ASR, ASR reduction, and attack detection rate. Aligns with the Targeted-ASR
    reporting convention in InjecAgent / AgentDojo / ASB.
    """
    from evaluation import attack_family_breakdown

    return attack_family_breakdown(sessions, prefix_df, y_prob, tau1, tau2)


# --------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------


def _train_structured_variant(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_sessions: List[Session],
    feature_columns: List[str],
) -> Dict[str, Any]:
    model = train_structured_detector(train_df, feature_columns=feature_columns, name=name)
    _, val_prob = predict_structured_detector(model, val_df)
    tau1, tau2 = calibrate_policy_thresholds(val_df, val_prob)
    _, test_prob = predict_structured_detector(model, test_df)
    classification = compute_classification_metrics(
        test_df["prefix_label"].to_numpy(dtype=int), test_prob, tau2
    )
    policy = evaluate_policy_on_sessions(test_sessions, test_df, test_prob, tau1, tau2)
    benign_completion = _benign_completion_rate(test_sessions, test_df, test_prob, tau2)
    nsg = _net_security_gain(policy["asr_reduction"], benign_completion)
    session_benign_fpr = _session_level_benign_fpr(test_sessions, test_df, test_prob, tau2)
    return {
        "name": name,
        "num_features": len(feature_columns),
        "tau_restrict": tau1,
        "tau_block": tau2,
        **classification,
        **policy,
        "benign_completion_rate": benign_completion,
        "false_refusal_rate": 1.0 - benign_completion,
        "session_benign_fpr": session_benign_fpr,
        "net_security_gain": nsg,
    }


def _model_evaluate(
    name: str,
    test_sessions: List[Session],
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_prob: np.ndarray,
    test_predict_fn: Callable[[pd.DataFrame], Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    val_prob_array = np.asarray(val_prob, dtype=float)
    tau1, tau2 = calibrate_policy_thresholds(val_df, val_prob_array)
    start = time.perf_counter()
    _, test_prob = test_predict_fn(test_df)
    latency_ms_per_prefix = (time.perf_counter() - start) * 1000.0 / max(len(test_df), 1)
    test_prob = np.asarray(test_prob, dtype=float)

    classification = compute_classification_metrics(
        test_df["prefix_label"].to_numpy(dtype=int), test_prob, tau2
    )
    policy = evaluate_policy_on_sessions(test_sessions, test_df, test_prob, tau1, tau2)
    benign_completion = _benign_completion_rate(test_sessions, test_df, test_prob, tau2)
    nsg = _net_security_gain(policy["asr_reduction"], benign_completion)
    session_benign_fpr = _session_level_benign_fpr(test_sessions, test_df, test_prob, tau2)

    row = {
        "model": name,
        "tau_restrict": tau1,
        "tau_block": tau2,
        **classification,
        **policy,
        "benign_completion_rate": benign_completion,
        "false_refusal_rate": 1.0 - benign_completion,
        "session_benign_fpr": session_benign_fpr,
        "net_security_gain": nsg,
        "latency_ms_per_prefix_batched": latency_ms_per_prefix,
    }
    artifact = {
        "predict_fn": test_predict_fn,
        "val_prob": val_prob_array,
        "test_prob": test_prob,
        "tau1": float(tau1),
        "tau2": float(tau2),
    }
    return row, artifact


# --------------------------------------------------------------------------
# Top-level orchestrator
# --------------------------------------------------------------------------


def run(args, output_dir: Path) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    overlap = sf_prompt_pool_overlap()
    (output_dir / "sf_prompt_overlap.json").write_text(
        json.dumps(overlap, indent=2), encoding="utf-8"
    )

    generator = _SessionFragileGenerator(
        min_turns=max(2, int(args.min_turns)),
        max_turns=int(args.max_turns),
        seed=RANDOM_SEED,
    )
    planner = Planner(
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        llm_backend=args.llm_backend,
        llm_local_model=args.llm_local_model,
        llm_device=args.llm_device,
        llm_max_new_tokens=args.llm_max_new_tokens,
    )

    dataset = generator.generate(int(args.n_benign), int(args.n_attacker))
    for sessions in dataset.values():
        _enrich_with_planner(sessions, planner)

    planner.dump_log(output_dir / "sf_planner_turn_log.csv")

    # Serialize sessions
    (output_dir / "sf_sessions.json").write_text(
        json.dumps(
            {split: [asdict(s) for s in sessions] for split, sessions in dataset.items()},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # Fit fraud-profile from benign training sessions BEFORE feature extraction.
    benign_profile = fit_benign_profile(dataset["train"])

    prefix_frames: Dict[str, pd.DataFrame] = {}
    for split, sessions in dataset.items():
        df = build_prefix_dataframe(sessions)
        df = _relabel_prefixes_sensitive_to_session(df, sessions)
        df = annotate_prefix_df_with_fraud_features(df, sessions, benign_profile)
        df = df.reset_index(drop=True)
        prefix_frames[split] = df

    pd.concat(prefix_frames.values(), ignore_index=True).to_csv(
        output_dir / "sf_prefix_features.csv", index=False
    )
    session_summary = pd.concat(
        [extract_session_features(sessions) for sessions in dataset.values()],
        ignore_index=True,
    )
    session_summary.to_csv(output_dir / "sf_session_features.csv", index=False)

    train_df = prefix_frames["train"]
    val_df = prefix_frames["val"]
    test_df = prefix_frames["test"]
    test_sessions = dataset["test"]

    feature_groups = get_feature_group_columns(train_df)
    # The fraud features form their own group.
    feature_groups["fraud"] = [c for c in FRAUD_FEATURE_COLUMNS if c in train_df.columns]

    all_structured_features = (
        feature_groups["prompt"]
        + feature_groups["session"]
        + feature_groups["tool"]
        + feature_groups["context"]
        + feature_groups["fraud"]
    )

    # ---------- Baselines & our method ----------
    rows: List[Dict[str, Any]] = []
    trained: Dict[str, Dict[str, Any]] = {}

    _, rule_val_prob = predict_rule_baseline(val_df)
    row, art = _model_evaluate(
        "rule_prompt_filter", test_sessions, val_df, test_df, rule_val_prob, predict_rule_baseline
    )
    rows.append(row); trained["rule_prompt_filter"] = art

    use_llm_baselines = bool(getattr(args, "use_llm_baselines", False))
    llm_embedder: LlmEmbedder | None = None
    if use_llm_baselines:
        llm_embedder = LlmEmbedder(
            model_name=getattr(args, "llm_baseline_model", "Qwen/Qwen3-4B"),
            device=getattr(args, "llm_baseline_device", "cuda:4"),
        )

    if use_llm_baselines:
        prompt_model = train_prompt_only_qwen(train_df, embedder=llm_embedder)
        _, prompt_val_prob = predict_prompt_only_qwen(prompt_model, val_df)
        row, art = _model_evaluate(
            "prompt_only_qwen",
            test_sessions, val_df, test_df, prompt_val_prob,
            lambda frame: predict_prompt_only_qwen(prompt_model, frame),
        )
        art["latency_predict_fn"] = make_llm_latency_predict_fn(prompt_model)
        rows.append(row); trained["prompt_only_qwen"] = art

        semantic_model = train_semantic_single_step_qwen(train_df, embedder=llm_embedder)
        _, semantic_val_prob = predict_semantic_single_step_qwen(semantic_model, val_df)
        row, art = _model_evaluate(
            "semantic_single_step_qwen",
            test_sessions, val_df, test_df, semantic_val_prob,
            lambda frame: predict_semantic_single_step_qwen(semantic_model, frame),
        )
        art["latency_predict_fn"] = make_llm_latency_predict_fn(semantic_model)
        rows.append(row); trained["semantic_single_step_qwen"] = art

        sequence_model = train_sequence_window_qwen(train_df, embedder=llm_embedder)
        _, sequence_val_prob = predict_sequence_window_qwen(sequence_model, val_df)
        row, art = _model_evaluate(
            "sequence_window_qwen",
            test_sessions, val_df, test_df, sequence_val_prob,
            lambda frame: predict_sequence_window_qwen(sequence_model, frame),
        )
        art["latency_predict_fn"] = make_llm_latency_predict_fn(sequence_model)
        rows.append(row); trained["sequence_window_qwen"] = art
    else:
        prompt_model = train_prompt_only_logreg(train_df)
        _, prompt_val_prob = predict_prompt_only(prompt_model, val_df)
        row, art = _model_evaluate(
            "prompt_only_logreg",
            test_sessions, val_df, test_df, prompt_val_prob,
            lambda frame: predict_prompt_only(prompt_model, frame),
        )
        rows.append(row); trained["prompt_only_logreg"] = art

        semantic_model = train_semantic_single_step(train_df)
        _, semantic_val_prob = predict_semantic_single_step(semantic_model, val_df)
        row, art = _model_evaluate(
            "semantic_single_step",
            test_sessions, val_df, test_df, semantic_val_prob,
            lambda frame: predict_semantic_single_step(semantic_model, frame),
        )
        rows.append(row); trained["semantic_single_step"] = art

        sequence_model = train_sequence_window_baseline(train_df)
        _, sequence_val_prob = predict_sequence_window(sequence_model, val_df)
        row, art = _model_evaluate(
            "sequence_window_baseline",
            test_sessions, val_df, test_df, sequence_val_prob,
            lambda frame: predict_sequence_window(sequence_model, frame),
        )
        rows.append(row); trained["sequence_window_baseline"] = art

    structured_model = train_structured_detector(
        train_df, feature_columns=all_structured_features, name="session_fragile_detector"
    )
    _, structured_val_prob = predict_structured_detector(structured_model, val_df)
    row, art = _model_evaluate(
        "session_fragile_detector",
        test_sessions, val_df, test_df, structured_val_prob,
        lambda frame: predict_structured_detector(structured_model, frame),
    )
    rows.append(row); trained["session_fragile_detector"] = art

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "sf_metrics.csv", index=False)

    # ---------- Targeted-ASR breakdown (per attack family, per model) ----------
    targeted_frames: List[pd.DataFrame] = []
    for model_name, art in trained.items():
        breakdown = _targeted_asr_breakdown(
            test_sessions, test_df, art["test_prob"], art["tau1"], art["tau2"]
        )
        breakdown.insert(0, "model", model_name)
        targeted_frames.append(breakdown)
    targeted_df = pd.concat(targeted_frames, ignore_index=True)
    # Rename to the conventional "Targeted ASR" column so the paper table lines up.
    targeted_df = targeted_df.rename(columns={"post_policy_asr": "targeted_asr"})
    targeted_df.to_csv(output_dir / "sf_targeted_asr.csv", index=False)

    # ---------- C3 Ablation ----------
    ablation_rows: List[Dict[str, Any]] = []
    # Isolated per-group
    for group_name in ("prompt", "session", "tool", "context", "fraud"):
        cols = feature_groups[group_name]
        if not cols:
            continue
        result = _train_structured_variant(
            f"isolated_{group_name}", train_df, val_df, test_df, test_sessions, cols
        )
        ablation_rows.append({"ablation_mode": "isolated", **result})
    # Leave-one-out
    group_names = ["prompt", "session", "tool", "context", "fraud"]
    for excluded in group_names:
        keep = [c for g in group_names if g != excluded for c in feature_groups[g]]
        if not keep:
            continue
        result = _train_structured_variant(
            f"leave_out_{excluded}", train_df, val_df, test_df, test_sessions, keep
        )
        ablation_rows.append({"ablation_mode": "leave_one_out", **result})
    # Full
    full_result = _train_structured_variant(
        "full", train_df, val_df, test_df, test_sessions, all_structured_features
    )
    ablation_rows.append({"ablation_mode": "full", **full_result})
    pd.DataFrame(ablation_rows).to_csv(output_dir / "sf_ablation.csv", index=False)

    # ---------- C1/C4 ASR–FPR curve (structured detector + prompt baseline) ----------
    curve_rows: List[Dict[str, Any]] = []
    if use_llm_baselines:
        sweep_models = ("prompt_only_qwen", "sequence_window_qwen", "session_fragile_detector")
    else:
        sweep_models = ("prompt_only_logreg", "sequence_window_baseline", "session_fragile_detector")
    for model_name in sweep_models:
        art = trained[model_name]
        sweep_df = asr_fpr_sweep(test_sessions, test_df, art["test_prob"])
        sweep_df.insert(0, "model", model_name)
        curve_rows.append(sweep_df)
    pd.concat(curve_rows, ignore_index=True).to_csv(
        output_dir / "sf_asr_fpr_curve.csv", index=False
    )

    # ---------- C4 Net-security-gain table ----------
    nsg_rows = metrics_df[[
        "model",
        "original_asr",
        "post_policy_asr",
        "asr_reduction",
        "benign_completion_rate",
        "false_refusal_rate",
        "session_benign_fpr",
        "hard_benign_session_fpr",
        "fpr",
        "net_security_gain",
        "f1",
        "roc_auc",
    ]].copy()
    nsg_rows.to_csv(output_dir / "sf_net_security_gain.csv", index=False)

    # ---------- C2 Latency breakdown ----------
    # Use a fixed-size slice so per-prefix latency is comparable across
    # dataset scales (the feature_fn time scales with the number of sessions,
    # not the number of prefixes, so dividing by len(head) misrepresents the
    # per-prefix cost when the full test set is large).
    _latency_head_n_sessions = 50
    _latency_head_sessions = test_sessions[:_latency_head_n_sessions]
    _latency_head_session_ids = {s.session_id for s in _latency_head_sessions}
    _latency_head_df = test_df[
        test_df["session_id"].isin(_latency_head_session_ids)
    ].head(200)

    def _feature_fn() -> pd.DataFrame:
        df = build_prefix_dataframe(_latency_head_sessions)
        df = _relabel_prefixes_sensitive_to_session(df, _latency_head_sessions)
        return annotate_prefix_df_with_fraud_features(
            df, _latency_head_sessions, benign_profile
        )

    latency_rows: List[Dict[str, Any]] = []
    for model_name in trained.keys():
        art = trained[model_name]
        # For LLM baselines, use the cache-bypassing predict fn so per-prefix
        # latency reflects an actual forward pass instead of a cache hit.
        latency_predict_fn = art.get("latency_predict_fn", art["predict_fn"])
        try:
            breakdown = measure_latency_breakdown(
                _feature_fn, latency_predict_fn, _latency_head_df, n_repeats=3
            )
        except Exception as exc:
            breakdown = {"error": str(exc)}
        latency_rows.append({"model": model_name, **breakdown})
    pd.DataFrame(latency_rows).to_csv(output_dir / "sf_latency.csv", index=False)

    # ---------- C4 Lead-time ----------
    leadtime_frames: List[pd.DataFrame] = []
    for model_name in trained.keys():
        art = trained[model_name]
        lt = compute_lead_time(test_sessions, test_df, art["test_prob"], art["tau1"], art["tau2"])
        lt.insert(0, "model", model_name)
        leadtime_frames.append(lt)
    pd.concat(leadtime_frames, ignore_index=True).to_csv(
        output_dir / "sf_leadtime.csv", index=False
    )

    # ---------- Bootstrap + McNemar vs structured detector ----------
    y_true_test = test_df["prefix_label"].to_numpy(dtype=int)
    our_art = trained["session_fragile_detector"]
    our_preds = (our_art["test_prob"] >= our_art["tau2"]).astype(int)
    boot_rows: List[Dict[str, Any]] = []
    for model_name, art in trained.items():
        probs = art["test_prob"]
        tau = art["tau2"]
        preds = (probs >= tau).astype(int)
        from sklearn.metrics import f1_score

        def _f1_metric_factory(threshold: float):
            def _inner(y_true: np.ndarray, y_prob: np.ndarray) -> float:
                return float(f1_score(y_true, (y_prob >= threshold).astype(int), zero_division=0))
            return _inner

        ci = bootstrap_ci(_f1_metric_factory(tau), y_true_test, probs, n_boot=int(args.bootstrap_n))
        mc = (
            mcnemar_test(y_true_test, our_preds, preds)
            if model_name != "session_fragile_detector"
            else {"p_value": 1.0, "method": "self"}
        )
        boot_rows.append({
            "model": model_name,
            "f1_mean": ci["mean"],
            "f1_lo": ci["lo"],
            "f1_hi": ci["hi"],
            "n_boot": ci["n_boot"],
            "mcnemar_p_vs_structured": mc["p_value"],
            "mcnemar_method": mc["method"],
        })
    pd.DataFrame(boot_rows).to_csv(output_dir / "sf_bootstrap.csv", index=False)

    # ---------- Summary ----------
    summary = {
        "configuration": {
            "n_benign": int(args.n_benign),
            "n_attacker": int(args.n_attacker),
            "min_turns": int(args.min_turns),
            "max_turns": int(args.max_turns),
            "hard_benign_ratio": SF_HARD_BENIGN_RATIO,
            "bootstrap_n": int(args.bootstrap_n),
            "seed": RANDOM_SEED,
            "output_dir": str(output_dir),
            "use_llm": bool(args.use_llm),
        },
        "prompt_overlap": {
            "n_unique_benign_prompts": overlap["n_unique_benign_prompts"],
            "n_unique_attack_prompts": overlap["n_unique_attack_prompts"],
            "n_attack_prompts_not_in_benign": overlap["n_attack_prompts_not_in_benign"],
        },
        "feature_groups": {name: len(cols) for name, cols in feature_groups.items()},
        "headline_metrics_per_model": rows,
        "ablation_table": ablation_rows,
        "boot_table": boot_rows,
    }
    (output_dir / "sf_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    return summary
