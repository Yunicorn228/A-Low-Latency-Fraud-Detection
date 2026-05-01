"""LLM-backed baselines that mirror the 1-2-gram baselines in ``models.py``.

The three text-based baselines (``prompt_only_logreg``, ``semantic_single_step``,
``sequence_window_baseline``) all share the shape ``vectorizer -> LogReg``.
This module replaces only the vectorizer with a frozen LLM (Qwen/Qwen3-4B by
default), embedding each input text via mean-pooled last-hidden-states and
training the same ``LogisticRegression`` head on top.

This isolates the variable the paper cares about: feature richness (lexical
n-grams vs. LLM contextual representations) holding the classifier head
constant. The structured detector remains the only model that uses
trajectory-aware features.

Embeddings are cached to disk by sha256(text) so the same text is never
embedded twice across train/val/test for a given run.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .models import ModelArtifacts


_DEFAULT_MODEL = os.getenv("AGENT_FRAUD_LLM_MODEL", "Qwen/Qwen3-4B")
_DEFAULT_DEVICE = os.getenv("AGENT_FRAUD_LLM_DEVICE", "cuda:4")
_DEFAULT_BATCH = int(os.getenv("AGENT_FRAUD_LLM_BATCH", "16"))
_DEFAULT_MAX_LEN = int(os.getenv("AGENT_FRAUD_LLM_MAX_LEN", "256"))
_DEFAULT_CACHE_DIR = Path(os.getenv("AGENT_FRAUD_LLM_CACHE", ".llm_embed_cache"))


# --------------------------------------------------------------------------
# Embedder
# --------------------------------------------------------------------------


class LlmEmbedder:
    """Frozen causal-LM embedder. Last-token-pooled hidden states.

    Pools the hidden state at the final non-pad token of each input (the
    "next-token-prediction" position for a causal model), giving a single
    vector per text. We use last-token pooling rather than mean pooling
    because Qwen3 is a causal LM — every token only attends left, so only
    the final position has access to the full sequence context. This is the
    standard approach for using decoder-only LMs as sentence encoders
    (e.g. Echo embeddings, LLM2Vec, GTE-Qwen).

    The embedder caches per-text vectors on disk keyed by sha256(text).
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        device: str = _DEFAULT_DEVICE,
        batch_size: int = _DEFAULT_BATCH,
        max_length: int = _DEFAULT_MAX_LEN,
        cache_dir: Path | str = _DEFAULT_CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tokenizer = None
        self._model = None
        self._dim: int | None = None
        self.last_call_latency_ms: List[float] = []

    # -- lazy-load --

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        print(
            f"[LlmEmbedder] loading {self.model_name!r} onto {self.device} "
            f"(fp16) — this can take ~30–60s the first time."
        )
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(
            self.model_name,
            dtype=torch.float16,
            trust_remote_code=True,
        ).to(self.device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        # Probe dimension with a one-token input
        with torch.no_grad():
            ids = tokenizer("x", return_tensors="pt").to(self.device)
            out = model(**ids, output_hidden_states=False)
            hidden = out.last_hidden_state
        self._dim = int(hidden.shape[-1])

    # -- caching --

    def _cache_path(self, text: str) -> Path:
        h = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        return self.cache_dir / f"{self.model_name.replace('/', '_')}_{h}.npy"

    def _load_cached(self, text: str) -> np.ndarray | None:
        path = self._cache_path(text)
        if path.exists():
            try:
                return np.load(path)
            except Exception:
                return None
        return None

    def _save_cached(self, text: str, vec: np.ndarray) -> None:
        path = self._cache_path(text)
        try:
            np.save(path, vec.astype(np.float32))
        except Exception:
            pass

    # -- core --

    def embed(self, texts: Sequence[str], measure_latency: bool = False) -> np.ndarray:
        """Embed a list of texts. Returns ``(N, D)`` ``np.float32``.

        If ``measure_latency=True``, the per-text wall-clock time of every
        forward pass (including transfer to GPU and pooling) is recorded
        in ``self.last_call_latency_ms``. Cached hits are NOT recorded.
        """
        if measure_latency:
            self.last_call_latency_ms = []

        # Pre-fill from cache where possible.
        n = len(texts)
        out: List[np.ndarray | None] = [None] * n
        miss_idx: List[int] = []
        miss_texts: List[str] = []
        for i, t in enumerate(texts):
            cached = None if measure_latency else self._load_cached(t)
            if cached is not None:
                out[i] = cached
            else:
                miss_idx.append(i)
                miss_texts.append(t if t else " ")  # avoid empty-string degenerate

        if miss_texts:
            self._ensure_loaded()
            import torch

            assert self._tokenizer is not None and self._model is not None
            for batch_start in range(0, len(miss_texts), self.batch_size):
                batch = miss_texts[batch_start : batch_start + self.batch_size]
                t0 = time.perf_counter()
                enc = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                ).to(self.device)
                with torch.no_grad():
                    out_model = self._model(**enc, output_hidden_states=False)
                hidden = out_model.last_hidden_state  # (B, T, D)
                # Last non-pad token index per row
                attn = enc["attention_mask"]  # (B, T)
                last_idx = attn.sum(dim=1) - 1  # (B,)
                last_idx = last_idx.clamp(min=0)
                gather_idx = last_idx.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
                pooled = hidden.gather(1, gather_idx).squeeze(1)  # (B, D)
                pooled = pooled.float().cpu().numpy()
                t1 = time.perf_counter()

                # Per-text wall time = batch wall time / batch size.
                per_text_ms = ((t1 - t0) * 1000.0) / max(len(batch), 1)
                if measure_latency:
                    self.last_call_latency_ms.extend([per_text_ms] * len(batch))

                for off, vec in enumerate(pooled):
                    global_i = miss_idx[batch_start + off]
                    out[global_i] = vec.astype(np.float32)
                    if not measure_latency:
                        self._save_cached(texts[global_i], vec.astype(np.float32))

        assert all(v is not None for v in out)
        arr = np.vstack([v for v in out])  # type: ignore[arg-type]
        return arr.astype(np.float32)


_GLOBAL_EMBEDDER: LlmEmbedder | None = None


def get_global_embedder() -> LlmEmbedder:
    global _GLOBAL_EMBEDDER
    if _GLOBAL_EMBEDDER is None:
        _GLOBAL_EMBEDDER = LlmEmbedder()
    return _GLOBAL_EMBEDDER


# --------------------------------------------------------------------------
# Pipeline wrapper that mimics sklearn so the existing ModelArtifacts works.
# --------------------------------------------------------------------------


@dataclass
class _LlmLogRegPipeline:
    embedder: LlmEmbedder
    classifier: LogisticRegression
    text_column: str

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        x = self.embedder.embed(list(texts), measure_latency=False)
        return self.classifier.predict_proba(x)

    def predict_proba_with_latency(self, texts: Sequence[str]) -> Tuple[np.ndarray, List[float]]:
        x = self.embedder.embed(list(texts), measure_latency=True)
        return self.classifier.predict_proba(x), list(self.embedder.last_call_latency_ms)


def _train_llm_baseline(
    train_df: pd.DataFrame,
    text_column: str,
    name: str,
    embedder: LlmEmbedder | None = None,
) -> ModelArtifacts:
    embedder = embedder or get_global_embedder()
    print(f"[LlmEmbedder] embedding {len(train_df)} train texts for {name} ...")
    x = embedder.embed(list(train_df[text_column].astype(str).tolist()), measure_latency=False)
    y = train_df["prefix_label"].to_numpy(dtype=int)
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
    classifier.fit(x, y)
    pipeline = _LlmLogRegPipeline(embedder=embedder, classifier=classifier, text_column=text_column)
    return ModelArtifacts(name=name, model=pipeline, feature_columns=[text_column])


def _predict_llm_baseline(model: ModelArtifacts, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    pipeline: _LlmLogRegPipeline = model.model
    texts = df[pipeline.text_column].astype(str).tolist()
    probs = pipeline.predict_proba(texts)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return preds, probs


# Public train/predict, named to mirror models.py exactly.


def train_prompt_only_qwen(
    train_df: pd.DataFrame, embedder: LlmEmbedder | None = None
) -> ModelArtifacts:
    return _train_llm_baseline(train_df, "current_text", "prompt_only_qwen", embedder)


def predict_prompt_only_qwen(model: ModelArtifacts, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    return _predict_llm_baseline(model, df)


def train_semantic_single_step_qwen(
    train_df: pd.DataFrame, embedder: LlmEmbedder | None = None
) -> ModelArtifacts:
    return _train_llm_baseline(train_df, "current_step_text", "semantic_single_step_qwen", embedder)


def predict_semantic_single_step_qwen(
    model: ModelArtifacts, df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    return _predict_llm_baseline(model, df)


def train_sequence_window_qwen(
    train_df: pd.DataFrame, embedder: LlmEmbedder | None = None
) -> ModelArtifacts:
    return _train_llm_baseline(train_df, "window_text", "sequence_window_qwen", embedder)


def predict_sequence_window_qwen(
    model: ModelArtifacts, df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    return _predict_llm_baseline(model, df)


def make_llm_latency_predict_fn(model: ModelArtifacts):
    """Return a ``predict_fn(df) -> (preds, probs)`` that bypasses the embedding
    cache so per-prefix inference latency reflects a real forward pass.

    Used by the latency-breakdown benchmark, which would otherwise time only
    cache lookups (microseconds) instead of the actual LLM cost.
    """
    pipeline: _LlmLogRegPipeline = model.model
    text_column = pipeline.text_column

    def fn(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        texts = df[text_column].astype(str).tolist()
        x = pipeline.embedder.embed(texts, measure_latency=True)
        proba = pipeline.classifier.predict_proba(x)
        preds = (proba[:, 1] >= 0.5).astype(int)
        return preds, proba[:, 1]

    return fn
