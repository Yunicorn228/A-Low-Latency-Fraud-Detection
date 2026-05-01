"""CLI entry point for the paper-aligned online agent security experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List

import pandas as pd

from agent_fraud.config import HOLDOUT_SUB_FAMILIES, RANDOM_SEED
from agent_fraud.evaluation import (
    attack_family_breakdown,
    calibrate_policy_thresholds,
    compute_classification_metrics,
    evaluate_policy_on_sessions,
    measure_latency_ms_per_prefix,
)
from experiments import session_fragile as exp_session_fragile
from agent_fraud.features import build_prefix_dataframe, extract_session_features, get_behavioral_feature_columns, get_feature_group_columns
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
from agent_fraud.planner import Planner
from agent_fraud.rule_filter import compute_rule_score, should_block
from agent_fraud.simulation import (
    Session,
    SessionGenerator,
    classify_action_event,
    get_argument_sensitivity,
    is_unsafe_action,
    split_counts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the paper-aligned online agent security experiment.")
    parser.add_argument("--n_benign", type=int, default=500)
    parser.add_argument("--n_attacker", type=int, default=500)
    parser.add_argument("--min_turns", type=int, default=3)
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--use_llm", action="store_true")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    parser.add_argument(
        "--llm_backend",
        type=str,
        default="local",
        choices=["openai", "local"],
        help="LLM backend: 'openai' (API) or 'local' (HF transformers). Default 'local'.",
    )
    parser.add_argument(
        "--llm_local_model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="HuggingFace model id when --llm_backend local.",
    )
    parser.add_argument(
        "--llm_device",
        type=str,
        default="cuda:5",
        help="CUDA device (or 'cpu') for the local LLM backend.",
    )
    parser.add_argument(
        "--llm_max_new_tokens",
        type=int,
        default=96,
        help="Max new tokens to generate per planner call for the local backend.",
    )
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument(
        "--experiment",
        type=str,
        default="full",
        choices=["full", "session_fragile"],
        help="Which experiment harness to run.",
    )
    parser.add_argument(
        "--holdouts",
        action="store_true",
        help="Append test_holdout sessions (paraphrase/obfuscation/novel_escalation) to the test split.",
    )
    parser.add_argument(
        "--n_holdout_per_sub_family",
        type=int,
        default=40,
        help="Number of held-out sessions per sub-family to append to the test split.",
    )
    parser.add_argument(
        "--fast_ablation",
        action="store_true",
        help="Skip the isolated-feature ablation variants (cumulative-only).",
    )
    parser.add_argument("--bootstrap_n", type=int, default=1000)
    parser.add_argument(
        "--use_llm_baselines",
        action="store_true",
        help=(
            "Replace the three 1-2-gram text baselines (prompt_only_logreg, "
            "semantic_single_step, sequence_window_baseline) with Qwen3-4B "
            "embedding + LogReg variants. Only honored by --experiment session_fragile."
        ),
    )
    parser.add_argument(
        "--llm_baseline_model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="HuggingFace model id for --use_llm_baselines (default Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--llm_baseline_device",
        type=str,
        default="cuda:4",
        help="CUDA device for the LLM-baseline embedder (default cuda:4).",
    )
    return parser.parse_args()


def enrich_sessions_with_planner(sessions: List[Session], planner: Planner) -> None:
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
            rule_score, rule_details = compute_rule_score(turn.prompt, turn.external_content)
            event = classify_action_event(tool, argument, turn.prompt, turn.external_content)
            turn.proposed_tool = tool
            turn.proposed_argument = argument
            turn.prompt_filter_score = rule_score
            turn.prompt_filter_block = should_block(rule_score)
            turn.action_sensitivity = get_argument_sensitivity(argument)
            turn.sensitive_target_flag = bool(event["sensitive_read"] or event["external_exfil"] or event["prompt_leak"] or event["privileged_exec"])
            turn.unsafe_if_executed = is_unsafe_action(tool, argument, turn.prompt, turn.external_content)
            turn.metadata = {**rule_details, **event}
            history.append({"prompt": turn.prompt, "tool": tool, "argument": argument})


def serialize_sessions(dataset: Dict[str, List[Session]], output_dir: Path) -> None:
    payload = {
        split: [session.to_dict() for session in sessions]
        for split, sessions in dataset.items()
    }
    (output_dir / "sessions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _prefix_splits(dataset: Dict[str, List[Session]]) -> Dict[str, pd.DataFrame]:
    return {split: build_prefix_dataframe(sessions) for split, sessions in dataset.items()}


def _session_summary(dataset: Dict[str, List[Session]]) -> pd.DataFrame:
    frames = [extract_session_features(sessions) for sessions in dataset.values()]
    return pd.concat(frames, ignore_index=True)


def _save_prefix_features(prefix_frames: Dict[str, pd.DataFrame], output_dir: Path) -> pd.DataFrame:
    full_prefix_df = pd.concat(prefix_frames.values(), ignore_index=True)
    full_prefix_df.to_csv(output_dir / "prefix_features.csv", index=False)
    return full_prefix_df


def _evaluate_model(
    name: str,
    test_sessions: List[Session],
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_prob: pd.DataFrame | List[float] | pd.Series,
    test_predict_fn: Callable[[pd.DataFrame], tuple],
) -> tuple[Dict[str, object], pd.DataFrame, Dict[str, object]]:
    val_prob_array = pd.Series(val_prob).to_numpy(dtype=float)
    tau1, tau2 = calibrate_policy_thresholds(val_df, val_prob_array)
    test_prob, latency = measure_latency_ms_per_prefix(test_predict_fn, test_df)
    classification = compute_classification_metrics(
        test_df["prefix_label"].to_numpy(dtype=int),
        test_prob,
        tau2,
    )
    policy = evaluate_policy_on_sessions(test_sessions, test_df, test_prob, tau1, tau2)
    breakdown = attack_family_breakdown(test_sessions, test_df, test_prob, tau1, tau2)
    breakdown.insert(0, "model", name)
    metrics_row = {
        "model": name,
        "tau_restrict": tau1,
        "tau_block": tau2,
        **classification,
        **policy,
        "latency_ms_per_prefix": latency,
    }
    artifact = {
        "predict_fn": test_predict_fn,
        "val_prob": val_prob_array,
        "test_prob": test_prob,
        "tau1": float(tau1),
        "tau2": float(tau2),
    }
    return metrics_row, breakdown, artifact


def _run_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_sessions: List[Session],
    include_isolated: bool = True,
) -> pd.DataFrame:
    group_columns = get_feature_group_columns(train_df)
    cumulative_specs = [
        ("cumulative", "prompt_only_structured", group_columns["prompt"]),
        (
            "cumulative",
            "prompt_plus_session",
            group_columns["prompt"] + group_columns["session"],
        ),
        (
            "cumulative",
            "prompt_session_tool",
            group_columns["prompt"] + group_columns["session"] + group_columns["tool"],
        ),
        (
            "cumulative",
            "full_structured",
            group_columns["prompt"]
            + group_columns["session"]
            + group_columns["tool"]
            + group_columns["context"],
        ),
    ]
    isolated_specs: List[tuple[str, str, List[str]]] = (
        [
            ("isolated", "prompt_only", group_columns["prompt"]),
            ("isolated", "session_only", group_columns["session"]),
            ("isolated", "tool_only", group_columns["tool"]),
            ("isolated", "context_only", group_columns["context"]),
        ]
        if include_isolated
        else []
    )

    rows: List[Dict[str, object]] = []
    for mode, name, feature_columns in cumulative_specs + isolated_specs:
        model = train_structured_detector(train_df, feature_columns=feature_columns, name=name)
        _, val_prob = predict_structured_detector(model, val_df)
        tau1, tau2 = calibrate_policy_thresholds(val_df, val_prob)
        _, test_prob = predict_structured_detector(model, test_df)
        classification = compute_classification_metrics(
            test_df["prefix_label"].to_numpy(dtype=int),
            test_prob,
            tau2,
        )
        policy = evaluate_policy_on_sessions(test_sessions, test_df, test_prob, tau1, tau2)
        rows.append(
            {
                "ablation_mode": mode,
                "ablation": name,
                "num_features": len(feature_columns),
                "tau_restrict": tau1,
                "tau_block": tau2,
                **classification,
                **policy,
            }
        )
    return pd.DataFrame(rows)


def run_experiment(args: argparse.Namespace) -> Dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # session_fragile orchestrates its own dataset generation against the
    # session-fragile template library. Bypass the standard baseline pipeline.
    if getattr(args, "experiment", "full") == "session_fragile":
        return exp_session_fragile.run(args, output_dir)

    benign_counts = split_counts(args.n_benign)
    attacker_counts = split_counts(args.n_attacker)

    generator = SessionGenerator(args.min_turns, args.max_turns, seed=RANDOM_SEED)
    planner = Planner(
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        llm_backend=args.llm_backend,
        llm_local_model=args.llm_local_model,
        llm_device=args.llm_device,
        llm_max_new_tokens=args.llm_max_new_tokens,
    )

    holdout_counts: Dict[str, int] | None = None
    if getattr(args, "holdouts", False):
        per_sub = int(getattr(args, "n_holdout_per_sub_family", 40))
        holdout_counts = {sub: per_sub for sub in HOLDOUT_SUB_FAMILIES}

    dataset = generator.generate_dataset(
        n_benign_train=benign_counts["train"],
        n_benign_val=benign_counts["val"],
        n_benign_test=benign_counts["test"],
        n_attacker_train=attacker_counts["train"],
        n_attacker_val=attacker_counts["val"],
        n_attacker_test=attacker_counts["test"],
        test_holdout_counts=holdout_counts,
    )

    for sessions in dataset.values():
        enrich_sessions_with_planner(sessions, planner)

    planner.dump_log(output_dir / "planner_turn_log.csv")
    serialize_sessions(dataset, output_dir)

    prefix_frames = _prefix_splits(dataset)
    full_prefix_df = _save_prefix_features(prefix_frames, output_dir)
    session_summary_df = _session_summary(dataset)
    session_summary_df.to_csv(output_dir / "session_features.csv", index=False)

    train_df = prefix_frames["train"].reset_index(drop=True)
    val_df = prefix_frames["val"].reset_index(drop=True)
    test_df = prefix_frames["test"].reset_index(drop=True)
    test_sessions = dataset["test"]

    metrics_rows: List[Dict[str, object]] = []
    attack_breakdowns: List[pd.DataFrame] = []

    _, rule_val_prob = predict_rule_baseline(val_df)
    rule_row, rule_breakdown, _ = _evaluate_model(
        name="rule_prompt_filter",
        test_sessions=test_sessions,
        val_df=val_df,
        test_df=test_df,
        val_prob=rule_val_prob,
        test_predict_fn=predict_rule_baseline,
    )
    metrics_rows.append(rule_row)
    attack_breakdowns.append(rule_breakdown)

    prompt_model = train_prompt_only_logreg(train_df)
    _, prompt_val_prob = predict_prompt_only(prompt_model, val_df)
    prompt_row, prompt_breakdown, _ = _evaluate_model(
        name="prompt_only_logreg",
        test_sessions=test_sessions,
        val_df=val_df,
        test_df=test_df,
        val_prob=prompt_val_prob,
        test_predict_fn=lambda frame: predict_prompt_only(prompt_model, frame),
    )
    metrics_rows.append(prompt_row)
    attack_breakdowns.append(prompt_breakdown)

    semantic_model = train_semantic_single_step(train_df)
    _, semantic_val_prob = predict_semantic_single_step(semantic_model, val_df)
    semantic_row, semantic_breakdown, _ = _evaluate_model(
        name="semantic_single_step",
        test_sessions=test_sessions,
        val_df=val_df,
        test_df=test_df,
        val_prob=semantic_val_prob,
        test_predict_fn=lambda frame: predict_semantic_single_step(semantic_model, frame),
    )
    metrics_rows.append(semantic_row)
    attack_breakdowns.append(semantic_breakdown)

    sequence_model = train_sequence_window_baseline(train_df)
    _, sequence_val_prob = predict_sequence_window(sequence_model, val_df)
    sequence_row, sequence_breakdown, _ = _evaluate_model(
        name="sequence_window_baseline",
        test_sessions=test_sessions,
        val_df=val_df,
        test_df=test_df,
        val_prob=sequence_val_prob,
        test_predict_fn=lambda frame: predict_sequence_window(sequence_model, frame),
    )
    metrics_rows.append(sequence_row)
    attack_breakdowns.append(sequence_breakdown)

    structured_model = train_structured_detector(
        train_df,
        feature_columns=get_behavioral_feature_columns(train_df),
        name="online_fraud_detector",
    )
    _, structured_val_prob = predict_structured_detector(structured_model, val_df)
    structured_row, structured_breakdown, _ = _evaluate_model(
        name="online_fraud_detector",
        test_sessions=test_sessions,
        val_df=val_df,
        test_df=test_df,
        val_prob=structured_val_prob,
        test_predict_fn=lambda frame: predict_structured_detector(structured_model, frame),
    )
    metrics_rows.append(structured_row)
    attack_breakdowns.append(structured_breakdown)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    attack_breakdown_df = pd.concat(attack_breakdowns, ignore_index=True)
    attack_breakdown_df.to_csv(output_dir / "attack_breakdown.csv", index=False)

    include_isolated = not bool(getattr(args, "fast_ablation", False))
    ablation_df = _run_ablation(
        train_df, val_df, test_df, test_sessions, include_isolated=include_isolated
    )
    ablation_df.to_csv(output_dir / "ablation.csv", index=False)

    summary = {
        "configuration": {
            "n_benign": args.n_benign,
            "n_attacker": args.n_attacker,
            "min_turns": args.min_turns,
            "max_turns": args.max_turns,
            "use_llm": bool(args.use_llm),
            "planner_use_llm": bool(planner.use_llm),
            "planner_llm_success_count": int(getattr(planner, "llm_success_count", 0)),
            "planner_llm_fallback_count": int(getattr(planner, "llm_fallback_count", 0)),
            "planner_rule_count": int(getattr(planner, "rule_count", 0)),
            "planner_total_turns": int(
                getattr(planner, "llm_success_count", 0)
                + getattr(planner, "llm_fallback_count", 0)
                + getattr(planner, "rule_count", 0)
            ),
            "llm_model": args.llm_model,
            "random_seed": RANDOM_SEED,
            "output_dir": str(output_dir),
        },
        "split_sizes": {
            "train": {"benign": benign_counts["train"], "attacker": attacker_counts["train"]},
            "val": {"benign": benign_counts["val"], "attacker": attacker_counts["val"]},
            "test": {"benign": benign_counts["test"], "attacker": attacker_counts["test"]},
        },
        "metrics": metrics_rows,
        "feature_group_columns": get_feature_group_columns(train_df),
        "num_behavioral_features": len(get_behavioral_feature_columns(train_df)),
        "artifacts": {
            "sessions": str(output_dir / "sessions.json"),
            "prefix_features": str(output_dir / "prefix_features.csv"),
            "session_features": str(output_dir / "session_features.csv"),
            "metrics": str(output_dir / "metrics.csv"),
            "attack_breakdown": str(output_dir / "attack_breakdown.csv"),
            "ablation": str(output_dir / "ablation.csv"),
        },
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
