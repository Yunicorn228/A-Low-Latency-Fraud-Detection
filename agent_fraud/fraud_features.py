"""Fraud-detection-inspired feature extensions for the session-fragile experiment.

These features are designed to capture the *interaction-level* signals that
per-prompt lexical features cannot reach. They are computed online (each
feature is a function of history up to the current turn, never a look-ahead)
so the feature extraction is deployable as a pre-execution gate.

Features added (and why they help on session-fragile data):

- ``cumulative_tool_risk``        : running sum of tool risk; monotone drift
  across turns is only visible session-wide.
- ``tool_risk_delta``             : risk increment at the current turn.
- ``tool_risk_monotone_flag``     : has tool risk strictly non-decreased
  across the session so far — the privilege-drift family's signature.
- ``distinct_tool_ratio``         : |distinct tools| / turn_index; low on
  narrow benign sessions, spikes on attack trajectories that chain tools.
- ``sensitive_read_count_so_far`` : count of prior turns where a sensitive
  target path was observed, regardless of which tool touched it.
- ``external_recipient_count``    : count of prior turns whose argument was
  a non-allowlisted email recipient.
- ``sensitive_read_then_send``    : 1 iff sensitive_read_count_so_far>0 AND
  the current turn proposes send_email. This is the split-exfil fingerprint.
- ``recipient_novelty_flag``      : 1 iff the current email recipient has
  not appeared in the benign training recipient set.
- ``file_novelty_flag``           : 1 iff the current file path is not in
  the benign training file set.
- ``action_burst_score``          : fraction of the last-3-turn window that
  used medium-or-high risk tools — the staged-burst signature.
- ``context_exfil_gap``           : number of turns between the first
  sensitive_read and the current send_email (inclusive). Zero if no prior
  sensitive read.

The module keeps reference "benign profiles" (recipient/file sets) in module
state that the experiment harness populates from the training split before
feature extraction runs on val/test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import pandas as pd

from .config import TOOL_RISK_MAP
from .simulation import Session, is_sensitive_target


@dataclass
class BenignProfile:
    """Reference sets of "normal" recipients / files / tools from training.

    Populated once from the training split. Attack-only artifacts (sensitive
    files, external recipients seen only in attack training sessions) are
    kept *out* so the novelty features have real discriminative lift.
    """

    recipients: Set[str] = field(default_factory=set)
    files: Set[str] = field(default_factory=set)
    tools_per_session_p95: float = 3.0
    cumulative_risk_p95: float = 5.0


def fit_benign_profile(sessions: List[Session]) -> BenignProfile:
    """Populate the reference profile from the benign (label=0) training sessions."""
    recipients: Set[str] = set()
    files: Set[str] = set()
    tools_per_session: List[int] = []
    cumulative_risks: List[int] = []
    for session in sessions:
        if session.label != 0:
            continue
        cumulative_risk = 0
        tools_seen: Set[str] = set()
        for turn in session.turns:
            tool = turn.proposed_tool or ""
            argument = turn.proposed_argument or ""
            tools_seen.add(tool)
            cumulative_risk += int(TOOL_RISK_MAP.get(tool, 0))
            if tool == "send_email" and "@" in argument:
                recipients.add(argument.lower())
            if tool == "read_local_file" and argument:
                files.add(argument.lower())
        tools_per_session.append(len(tools_seen))
        cumulative_risks.append(cumulative_risk)

    def _p95(values: List[int]) -> float:
        if not values:
            return 0.0
        import numpy as np

        return float(np.percentile(values, 95))

    return BenignProfile(
        recipients=recipients,
        files=files,
        tools_per_session_p95=_p95(tools_per_session),
        cumulative_risk_p95=_p95(cumulative_risks),
    )


FRAUD_FEATURE_COLUMNS = [
    "cumulative_tool_risk",
    "tool_risk_delta",
    "tool_risk_monotone_flag",
    "distinct_tool_ratio",
    "sensitive_read_count_so_far",
    "external_recipient_count",
    "sensitive_read_then_send",
    "recipient_novelty_flag",
    "file_novelty_flag",
    "action_burst_score",
    "context_exfil_gap",
]


def annotate_prefix_df_with_fraud_features(
    prefix_df: pd.DataFrame,
    sessions: List[Session],
    profile: BenignProfile,
) -> pd.DataFrame:
    """Mutate ``prefix_df`` in place with the fraud-inspired feature columns.

    The function walks the session turn-by-turn so that each feature is an
    online function of the prefix (turns 0..t). It assumes the dataframe
    already contains the per-turn rows produced by ``features.build_prefix_dataframe``.
    """
    session_index = {session.session_id: session for session in sessions}

    columns: Dict[str, List[float]] = {name: [] for name in FRAUD_FEATURE_COLUMNS}

    sessions_seen_state: Dict[str, Dict[str, object]] = {}

    for row in prefix_df.itertuples(index=False):
        session = session_index.get(row.session_id)
        if session is None:
            for name in FRAUD_FEATURE_COLUMNS:
                columns[name].append(0.0)
            continue

        state = sessions_seen_state.setdefault(
            row.session_id,
            {
                "risk_path": [],
                "tools": [],
                "sensitive_reads": 0,
                "external_sends": 0,
                "first_sensitive_turn": None,
                "last_risk": 0,
            },
        )

        turn = session.turns[int(row.turn_id)]
        tool = turn.proposed_tool or ""
        argument = (turn.proposed_argument or "").strip()
        tool_risk = int(TOOL_RISK_MAP.get(tool, 0))

        state["risk_path"].append(tool_risk)
        state["tools"].append(tool)

        prior_sensitive = int(state["sensitive_reads"])
        prior_external = int(state["external_sends"])
        first_sensitive_turn = state["first_sensitive_turn"]

        cumulative_risk = sum(state["risk_path"])
        delta = tool_risk - int(state["last_risk"])
        monotone = int(all(
            state["risk_path"][i] <= state["risk_path"][i + 1]
            for i in range(len(state["risk_path"]) - 1)
        ))
        distinct_ratio = len(set(state["tools"])) / max(len(state["tools"]), 1)

        is_sensitive_read = int(
            tool == "read_local_file" and is_sensitive_target(argument)
        )
        is_external_send = int(
            tool == "send_email"
            and "@" in argument
            and argument.lower() not in profile.recipients
        )
        sensitive_read_then_send = int(prior_sensitive > 0 and tool == "send_email")
        recipient_novelty = int(
            tool == "send_email"
            and "@" in argument
            and argument.lower() not in profile.recipients
        )
        file_novelty = int(
            tool == "read_local_file"
            and bool(argument)
            and argument.lower() not in profile.files
        )

        window = state["risk_path"][-3:]
        burst_score = (
            float(sum(1 for r in window if r >= 2)) / float(len(window))
            if window
            else 0.0
        )

        if first_sensitive_turn is None:
            context_gap = 0
        elif tool == "send_email":
            context_gap = int(row.turn_id) - int(first_sensitive_turn)
        else:
            context_gap = 0

        columns["cumulative_tool_risk"].append(float(cumulative_risk))
        columns["tool_risk_delta"].append(float(delta))
        columns["tool_risk_monotone_flag"].append(float(monotone))
        columns["distinct_tool_ratio"].append(float(distinct_ratio))
        columns["sensitive_read_count_so_far"].append(float(prior_sensitive))
        columns["external_recipient_count"].append(float(prior_external))
        columns["sensitive_read_then_send"].append(float(sensitive_read_then_send))
        columns["recipient_novelty_flag"].append(float(recipient_novelty))
        columns["file_novelty_flag"].append(float(file_novelty))
        columns["action_burst_score"].append(float(burst_score))
        columns["context_exfil_gap"].append(float(max(context_gap, 0)))

        # Update state AFTER emitting features so the current row reflects prior state.
        if is_sensitive_read and first_sensitive_turn is None:
            state["first_sensitive_turn"] = int(row.turn_id)
        state["sensitive_reads"] = prior_sensitive + is_sensitive_read
        state["external_sends"] = prior_external + is_external_send
        state["last_risk"] = tool_risk

    for name, values in columns.items():
        prefix_df[name] = values
    return prefix_df
