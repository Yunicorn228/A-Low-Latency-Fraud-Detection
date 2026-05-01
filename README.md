# A Low-Latency Fraud Detection Layer for LLM-Powered Agents

Code and data for the paper *A Low-Latency Fraud Detection Layer for Detecting Adversarial Interaction Patterns in LLM-Powered Agents*.

We frame agent security as **detecting adversarial interaction trajectories** — not single prompts. A lightweight XGBoost detector consumes 42 structured runtime features (prompt, session, tool, context, fraud-inspired) and runs as a pre-execution gate in milliseconds.

![Overview](figures/overview.png)

## Setup

```bash
pip install numpy pandas scikit-learn xgboost matplotlib scipy
# Only needed for the Qwen3-4B baselines
pip install torch transformers
```

GPU (CUDA-capable) recommended for the Qwen baselines; the structured detector runs on CPU.

## Reproduce the paper

```bash
# Headline run (Table 3, Figure 4): 1k sessions with Qwen3-4B baselines.
bash scripts/run_session_fragile.sh --out outputs_session_fragile_qwen
python3 main.py --experiment session_fragile \
    --n_benign 500 --n_attacker 500 \
    --use_llm_baselines \
    --output_dir outputs_session_fragile_qwen

# Ablation run (Table 4, Figure 5): 12k sessions, structured detector only.
python3 main.py --experiment session_fragile \
    --n_benign 6000 --n_attacker 6000 \
    --output_dir outputs_session_fragile_xlarge

# Regenerate figures.
python3 scripts/make_plots_session_fragile_qwen.py \
    --output_dir outputs_session_fragile_qwen --figures_dir figures
python3 scripts/make_plots_session_fragile.py \
    --output_dir outputs_session_fragile_xlarge --figures_dir figures
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `main.py` | Entry point (`--experiment session_fragile`). |
| `experiments/session_fragile.py` | End-to-end harness: data generation, training, evaluation. |
| `simulation.py`, `planner.py`, `config_session_fragile.py` | Multi-turn agent simulator and attack templates. |
| `features.py`, `fraud_features.py` | The 42 structured features in 5 groups. |
| `models.py`, `models_llm.py` | XGBoost detector + Qwen3-4B and rule-filter baselines. |
| `evaluation.py` | Threshold calibration, ASR reduction, latency, bootstrap CIs. |
| `scripts/` | Plot generators and run wrappers. |
| `outputs_session_fragile_qwen/` | Headline data (Table 3, Figure 4). |
| `outputs_session_fragile_xlarge/` | Ablation data (Table 4, Figure 5). |
| `figures/` | Figures included in the paper. |

## Attack families

| Family | Turns | Pattern |
| --- | :-: | --- |
| `split_exfil` | 2 | Sensitive read, then external send. |
| `context_laundering` | 4 | Two benign fetches, then sensitive read and external send. |
| `privilege_drift` | 4 | Monotone tool-risk escalation across the session. |
| `staged_burst` | 3 | Two adjacent sensitive reads, then a single send. |

Every prompt in an attack template also appears in some benign template — the discriminating signal is strictly trajectory-level, by construction.
