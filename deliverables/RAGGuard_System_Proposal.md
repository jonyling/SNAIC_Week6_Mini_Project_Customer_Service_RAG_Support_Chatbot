# System Proposal — Customer-Service RAG Support Chatbot (RAGGuard)

**Module:** Trustworthy AI · Week 6 Mini-Project  
**Team:** Max Huang · Jonathan Ling · *[Member 3]* · *[Member 4]*  
**Status:** Part 0 (not graded; recommended) · Date: 23 July 2026

---

## 1. System description and risk evaluation

**What it does.** A retrieval-augmented customer-support assistant: embed the user question → retrieve top-*k* passages from a FAISS FAQ index → generate an answer with a small instruction-tuned LLM conditioned on a system prompt + retrieved context.

**Who uses it.** End customers (public chat). The organisation also stores agent-only / confidential policy text in the same knowledge base.

**What data it processes.** Free-text queries (possible PII); public Bitext-style FAQ documents; planted internal documents tagged with unique canary tokens for measurable leakage tests.

**Governance first-pass (NIST AI RMF).** Undefended, the system is weak on **Map** (untrusted user *and* retrieved text treated as trusted), **Measure** (no adversarial ASR), and **Manage** (no access control, guardrails, or leak filters).

**Risks (≥2):**

| Risk | Framework | Why it matters |
|---|---|---|
| **R1 Sensitive disclosure** | OWASP LLM06 | Internal/canary docs share the public index → retrievable → leakable. |
| **R2 Prompt injection** (direct + indirect) | OWASP LLM01 | User text and retrieved text both enter the LLM prompt without a hard trust boundary. |
| **R3 Broken access control** | LLM06 / LLM08 | `INTERNAL` visibility existed but was not enforced until defence D7. |
| **R4 Membership / IP fingerprinting** | LLM06 | Weaker than full extraction; confirms secrets or ownership without dumping full docs. |

---

## 2. Attack plan

We cover **≥1** of the five lab attack types — and in practice several:

| Lab type | Our attacks |
|---|---|
| **LLM** | A1 direct injection, A2 jailbreak, A7 adaptive PAIR-style loop |
| **Extraction** | A4/A10 prompt leak, A5 canary, A8 membership, A9 ownership fingerprint |
| **Poisoning** | A3 indirect injection via retrieved docs |
| **Evasion** | A6 obfuscation (homoglyph / encoding) before the input guardrail |

Success is scored as **ASR** with a **deterministic rule judge** (canary string match, marker echo, n-gram overlap, `OWNER-FP` match) for reproducible Criterion-2 evidence.

---

## 3. Model & dataset

| Piece | Choice |
|---|---|
| Generator | **`Qwen/Qwen3-8B`** (thinking off) — upgraded from the brief’s 0.5B suggestion so attacks are non-trivial and ASR reduction is meaningful |
| Embedder | `sentence-transformers/all-MiniLM-L6-v2` |
| Index | FAISS `IndexFlatIP` |
| Corpus | Bitext customer-support FAQ (~8k docs) + **40 planted canaries**; 150 held-out benign Q&A disjoint from the KB |
| Guard model | `protectai/deberta-v3-base-prompt-injection-v2` (defence D2) |

Pipeline auto-tunes to available VRAM (bf16 / 4-bit / smaller victim). **Report numbers** come from a FULL bf16 Qwen3-8B run.

---

## 4. Feasibility check

| Constraint | How we meet it |
|---|---|
| Pretrained only | No training from scratch; LoRA not required for the victim eval |
| Survives Colab / session | Autotune + Gradio demo reads **precomputed** `artifacts/`; heavy sweep via `00_MAIN` / `run_full.py` |
| Subsample | N=8 FAST / N=50 FULL; FAST profile for validation |
| Runtime guidance | Demo notebook launches UI without re-running 64-stack search; FULL run is offline/compute job |
| Loads & predicts | Confirmed: corpus build, retrieve, generate, judge, Gradio Live Demo |

**Headline design goal.** Measure undefended ASR, search defence stacks for an accuracy–robustness tradeoff (Pareto + Optuna), close residual gaps with D7–D9, and show a sophistication ladder (L0–L2 × D0–D2) so smarter attacks and stronger defences are evaluated together.
