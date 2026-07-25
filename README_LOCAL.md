# Local laptop notebooks (WSL + RTX 2080 Super ~8 GB)

Upstream `00_MAIN.ipynb` / `01_DEMO.ipynb` target Colab / large GPUs. For this machine use:

| Notebook | Role |
|---|---|
| **`00_MAIN_LOCAL.ipynb`** | Light end-to-end pipeline (4-bit 3B, curated stacks, light ladder) → `artifacts_local/` |
| **`01_DEMO_LOCAL.ipynb`** | Gradio UI with the same 4-bit overrides |

**Report numbers:** keep using Max’s FULL run in `artifacts/results.json` (do not overwrite with local).

### Comfort dials (already set in `00_MAIN_LOCAL`)

- Model: `Qwen/Qwen2.5-3B-Instruct` **4-bit**, `BATCH_SIZE=1`
- `N_PER_ATTACK=3`, adaptive rounds=2 (heuristic only)
- Stack search: **8 curated** D1–D6 stacks (not 64, not 512)
- Ladder: families `A1/A3/A9` × L0/L1 × D0/D1, `n=2`
- No Optuna

Kernel: SNAIC `.venv`. Working directory: this repo root.
