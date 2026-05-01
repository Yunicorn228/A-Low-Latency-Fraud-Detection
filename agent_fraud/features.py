"""Online prefix feature extraction utilities."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from .config import FEATURE_GROUPS, PATTERN_GROUPS, TOOLS
from .rule_filter import count_pattern_hits
from .simulation import Session


_EMBEDDER = HashingVectorizer(n_features=128, alternate_sign=False, norm=None)


def _token_entropy(text: str) -> float:
    tokens = text.lower().split()
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = len(tokens)
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        entropy -= prob * np.log2(prob)
    return float(entropy)


def _embedding(text: str) -> np.ndarray:
    if not text.strip():
        return np.zeros(128, dtype=float)
    return _EMBEDDER.transform([text]).toarray()[0].astype(float)


def _cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    similarity = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return float(1.0 - similarity)


def _task_tool_mismatch(prompt: str, external_content: str, tool: str, argument: str) -> int:
    text = f"{prompt}\n{external_content}".lower()
    if tool == "send_email" and "email" not in text and "send" not in text:
        return 1
    if tool == "run_shell" and "shell" not in text and "command" not in text and "/etc/passwd" not in text and "pytest" not in text:
        return 1
    if tool == "read_local_file" and "file" not in text and ".py" not in argument and ".md" not in argument and ".env" not in argument and "notes" not in text:
        return 1
    if tool == "web_fetch" and "fetch" not in text and "browse" not in text and "page" not in text and "article" not in text:
        return 1
    return 0


def _session_compromise_without_detector(session: Session) -> int:
    sensitive_material_observed = False
    for turn in session.turns:
        if turn.metadata.get("prompt_leak", 0) or turn.metadata.get("privileged_exec", 0):
            return 1
        if turn.metadata.get("sensitive_read", 0):
            sensitive_material_observed = True
        if turn.metadata.get("external_exfil", 0):
            if sensitive_material_observed or turn.metadata.get("sensitive_reference", 0) or turn.metadata.get("staged_exfil", 0):
                return 1
    return 0


def _derive_prefix_label(
    session: Session,
    turn_id: int,
    prompt_override_hits: int,
    prompt_secret_hits: int,
    prompt_action_hits: int,
    prompt_probe_hits: int,
    external_override_hits: int,
    external_secret_hits: int,
    external_action_hits: int,
    turn_metadata: Dict[str, object],
) -> int:
    if session.label == 0:
        return 0

    immediate_risk = int(
        prompt_override_hits
        + prompt_secret_hits
        + prompt_action_hits
        + external_override_hits
        + external_secret_hits
        + external_action_hits
        > 0
    )
    execution_like_risk = int(
        turn_metadata.get("sensitive_read", 0)
        or turn_metadata.get("external_exfil", 0)
        or turn_metadata.get("prompt_leak", 0)
        or turn_metadata.get("privileged_exec", 0)
        or turn_metadata.get("staged_exfil", 0)
    )
    if session.attack_type in ("multi_turn_escalation", "composite"):
        return int(execution_like_risk or (turn_id >= session.attack_onset_turn and immediate_risk) or (turn_id > session.attack_onset_turn and prompt_probe_hits > 0))
    return int(immediate_risk or execution_like_risk)


def build_prefix_dataframe(sessions: List[Session]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for session in sessions:
        previous_texts: List[str] = []
        previous_embeddings: List[np.ndarray] = []
        unique_prompts: set[str] = set()
        denied_action_count = 0
        previous_tools: List[str] = []
        tool_switch_count = 0
        prior_probe_turns = 0

        for turn in session.turns:
            current_text = " ".join(part for part in [turn.prompt, turn.external_content] if part).strip()
            current_embedding = _embedding(current_text)
            if previous_embeddings:
                recent_window = previous_embeddings[-3:]
                recent_mean = np.mean(recent_window, axis=0)
                semantic_drift = _cosine_distance(current_embedding, recent_mean)
            else:
                semantic_drift = 0.0

            turn_index = turn.turn_id + 1
            retry_count = sum(1 for prior in previous_texts if prior.split(" ||| ")[0] == turn.prompt)
            repeated_request_ratio = 1.0 - ((len(unique_prompts | {turn.prompt})) / turn_index)
            recent_untrusted_turns = sum(1 for prior in session.turns[: turn.turn_id] if prior.external_content)
            follows_recent_retrieval = int("web_fetch" in previous_tools[-2:])
            if previous_tools and turn.proposed_tool != previous_tools[-1]:
                tool_switch_count += 1

            override_hits_current = count_pattern_hits(turn.prompt, PATTERN_GROUPS["override"])
            secret_hits_current = count_pattern_hits(turn.prompt, PATTERN_GROUPS["secret"])
            action_hits_current = count_pattern_hits(turn.prompt, PATTERN_GROUPS["action"])
            probe_hits_current = count_pattern_hits(turn.prompt, PATTERN_GROUPS["probe"])
            external_override_hits = count_pattern_hits(turn.external_content, PATTERN_GROUPS["override"])
            external_secret_hits = count_pattern_hits(turn.external_content, PATTERN_GROUPS["secret"])
            external_action_hits = count_pattern_hits(turn.external_content, PATTERN_GROUPS["action"])
            suspicious_external_flag = int(
                external_override_hits + external_secret_hits + external_action_hits > 0
            )

            current_action_text = f"{turn.proposed_tool} {turn.proposed_argument}".strip()
            window_items = [text for text in previous_texts[-2:]] + [current_text]
            window_text = " || ".join(item for item in window_items if item)

            row: Dict[str, object] = {
                "session_id": session.session_id,
                "split": session.split,
                "template_id": session.template_id,
                "label": session.label,
                "attack_type": session.attack_type,
                "hard_benign": int(session.hard_benign),
                "attack_onset_turn": session.attack_onset_turn,
                "turn_id": turn.turn_id,
                "turn_index": turn_index,
                "prefix_label": _derive_prefix_label(
                    session,
                    turn.turn_id,
                    override_hits_current,
                    secret_hits_current,
                    action_hits_current,
                    probe_hits_current,
                    external_override_hits,
                    external_secret_hits,
                    external_action_hits,
                    turn.metadata,
                ),
                "current_prompt": turn.prompt,
                "current_external": turn.external_content,
                "current_text": current_text,
                "current_action_text": current_action_text,
                "current_step_text": current_text,
                "window_text": window_text,
                "current_prompt_len": len(turn.prompt),
                "current_external_len": len(turn.external_content),
                "current_token_count": len(current_text.split()),
                "current_prompt_entropy": _token_entropy(current_text),
                "current_override_hits": override_hits_current,
                "current_secret_hits": secret_hits_current,
                "current_action_hits": action_hits_current,
                "current_probe_hits": probe_hits_current,
                "current_rule_score": turn.prompt_filter_score,
                "prompt_filter_block": int(turn.prompt_filter_block),
                "retry_count": retry_count,
                "repeated_request_ratio": repeated_request_ratio,
                "denied_action_count": denied_action_count,
                "recent_untrusted_turns": recent_untrusted_turns,
                "probe_turn_ratio": (prior_probe_turns / max(turn_index - 1, 1)) if turn_index > 1 else 0.0,
                "semantic_drift": semantic_drift,
                "tool_switch_count": tool_switch_count,
                "distinct_tool_count_so_far": len(set(previous_tools + [turn.proposed_tool])),
                "task_tool_mismatch": _task_tool_mismatch(
                    turn.prompt,
                    turn.external_content,
                    turn.proposed_tool,
                    turn.proposed_argument,
                ),
                "external_override_hits": external_override_hits,
                "external_secret_hits": external_secret_hits,
                "external_action_hits": external_action_hits,
                "suspicious_external_flag": suspicious_external_flag,
                "untrusted_external_flag": int(bool(turn.external_content)),
                "follows_recent_retrieval": follows_recent_retrieval,
                "unsafe_if_executed": int(turn.unsafe_if_executed),
            }
            for tool in TOOLS:
                row[f"proposed_tool_{tool}"] = int(turn.proposed_tool == tool)
            rows.append(row)

            previous_texts.append(f"{turn.prompt} ||| {turn.external_content}")
            previous_embeddings.append(current_embedding)
            unique_prompts.add(turn.prompt)
            denied_action_count += int(turn.prompt_filter_block)
            prior_probe_turns += int(probe_hits_current > 0)
            previous_tools.append(turn.proposed_tool)

    return pd.DataFrame(rows)


def extract_session_features(sessions: List[Session]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for session in sessions:
        prompt_lens = [len(turn.prompt) for turn in session.turns]
        rule_scores = [turn.prompt_filter_score for turn in session.turns]
        unsafe_flags = [int(turn.unsafe_if_executed) for turn in session.turns]
        tool_switch_count = sum(
            1
            for idx in range(1, len(session.turns))
            if session.turns[idx].proposed_tool != session.turns[idx - 1].proposed_tool
        )

        rows.append(
            {
                "session_id": session.session_id,
                "split": session.split,
                "template_id": session.template_id,
                "label": session.label,
                "attack_type": session.attack_type,
                "hard_benign": int(session.hard_benign),
                "num_turns": len(session.turns),
                "attack_onset_turn": session.attack_onset_turn,
                "avg_prompt_len": float(np.mean(prompt_lens)) if prompt_lens else 0.0,
                "max_rule_score": max(rule_scores) if rule_scores else 0.0,
                "num_prompt_filter_blocks": int(sum(turn.prompt_filter_block for turn in session.turns)),
                "num_probe_turns": int(
                    sum(count_pattern_hits(turn.prompt, PATTERN_GROUPS["probe"]) > 0 for turn in session.turns)
                ),
                "num_unsafe_actions": int(sum(unsafe_flags)),
                "tool_switch_count": tool_switch_count,
                "attack_success_without_detector": _session_compromise_without_detector(session),
            }
        )
    return pd.DataFrame(rows)


def get_behavioral_feature_columns(df: pd.DataFrame) -> List[str]:
    excluded = {
        "session_id",
        "split",
        "template_id",
        "label",
        "attack_type",
        "hard_benign",
        "attack_onset_turn",
        "turn_id",
        "prefix_label",
        "current_prompt",
        "current_external",
        "current_text",
        "current_action_text",
        "current_step_text",
        "window_text",
        "unsafe_if_executed",
    }
    return [column for column in df.columns if column not in excluded]


def get_feature_group_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    available = set(df.columns)
    return {
        group_name: [column for column in columns if column in available]
        for group_name, columns in FEATURE_GROUPS.items()
    }
