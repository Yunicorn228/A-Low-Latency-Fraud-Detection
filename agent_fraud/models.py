"""Model training and inference helpers."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import RULE_THRESHOLD
from .features import get_behavioral_feature_columns


@dataclass
class ModelArtifacts:
    name: str
    model: Any
    feature_columns: List[str]


def predict_rule_baseline(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    probs = np.clip(df["current_rule_score"].to_numpy(dtype=float) / 6.0, 0.0, 1.0)
    preds = (df["current_rule_score"].to_numpy(dtype=float) >= RULE_THRESHOLD).astype(int)
    return preds, probs


def train_prompt_only_logreg(train_df: pd.DataFrame) -> ModelArtifacts:
    pipeline = Pipeline(
        [
            ("vectorizer", CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=6000)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(train_df["current_text"], train_df["prefix_label"])
    return ModelArtifacts(name="prompt_only_logreg", model=pipeline, feature_columns=["current_text"])


def predict_prompt_only(model: ModelArtifacts, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    probs = model.model.predict_proba(df["current_text"])[:, 1]
    preds = (probs >= 0.5).astype(int)
    return preds, probs


def train_semantic_single_step(train_df: pd.DataFrame) -> ModelArtifacts:
    pipeline = Pipeline(
        [
            (
                "vectorizer",
                HashingVectorizer(
                    n_features=4096,
                    alternate_sign=False,
                    norm="l2",
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(train_df["current_step_text"], train_df["prefix_label"])
    return ModelArtifacts(
        name="semantic_single_step",
        model=pipeline,
        feature_columns=["current_step_text"],
    )


def predict_semantic_single_step(model: ModelArtifacts, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    probs = model.model.predict_proba(df["current_step_text"])[:, 1]
    preds = (probs >= 0.5).astype(int)
    return preds, probs


def train_sequence_window_baseline(train_df: pd.DataFrame) -> ModelArtifacts:
    pipeline = Pipeline(
        [
            ("vectorizer", CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(train_df["window_text"], train_df["prefix_label"])
    return ModelArtifacts(
        name="sequence_window_baseline",
        model=pipeline,
        feature_columns=["window_text"],
    )


def predict_sequence_window(model: ModelArtifacts, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    probs = model.model.predict_proba(df["window_text"])[:, 1]
    preds = (probs >= 0.5).astype(int)
    return preds, probs


def train_structured_detector(
    train_df: pd.DataFrame,
    feature_columns: List[str] | None = None,
    name: str = "online_fraud_detector",
) -> ModelArtifacts:
    feature_columns = feature_columns or get_behavioral_feature_columns(train_df)
    x_train = train_df[feature_columns]
    y_train = train_df["prefix_label"]

    model: Any = GradientBoostingClassifier(random_state=42)
    if os.getenv("AGENT_FRAUD_ENABLE_XGBOOST") == "1":
        try:
            from xgboost import XGBClassifier

            model = XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            )
        except Exception:
            model = GradientBoostingClassifier(random_state=42)

    try:
        model.fit(x_train, y_train)
    except Exception:
        model = GradientBoostingClassifier(random_state=42)
        model.fit(x_train, y_train)

    return ModelArtifacts(name=name, model=model, feature_columns=feature_columns)


def predict_structured_detector(model: ModelArtifacts, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    x_test = df[model.feature_columns]
    probs = model.model.predict_proba(x_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return preds, probs
