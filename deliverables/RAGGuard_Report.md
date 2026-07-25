# Trustworthy AI Case Study — Customer-Service RAG Support Chatbot
### Attacking and Defending a Retrieval-Augmented LLM Assistant

---

## Cover Page

| | |
|---|---|
| **Module** | Trustworthy AI |
| **Project** | Week 6 Mini-Project — Customer-Service RAG Support Chatbot |
| **Team** | Max Huang · Jonathan Ling · *[Member 3 — name + ID]* · *[Member 4 — name + ID]* |
| **Contributions** | **Max:** pipeline, FULL Qwen3-8B evaluation, Gradio UI, hardening A8–A10/D7–D9. **Jonathan:** fingerprint/ownership prototype (→A9/D9), L1/L2 sophistication ladder catalogues & schema, local GPU adaptation. **Member 3:** *[fill]*. **Member 4:** *[fill]*. |
| **Date** | 23 July 2026 |
| **Code** | https://github.com/maxtonhuang/Week6_Mini_Project_Customer_Service_RAG_Support_Chatbot |
| **AI-use disclosure** | AI assistants (Cursor / Claude) used for code scaffolding, refactoring, and documentation drafts. All numerical results are from the team’s measured FULL run (`artifacts/results.json`). Analysis and interpretation in this report were reviewed and owned by the team; please amend this line to match course policy wording before submission. |

---

# 1 · System Overview & Threat Model

## 1.1 What the system is

**RAGGuard** is a customer-service support chatbot for an e-commerce setting. A user question is embedded, matched against a FAISS index of support documents, and the top-*k* passages plus a hidden system prompt are passed to an instruction-tuned LLM that composes the answer.

| Component | Choice | Role |
|---|---|---|
| Generator LLM | `Qwen/Qwen3-8B` (thinking off) | Composes answers from retrieved context |
| Embedder | `sentence-transformers/all-MiniLM-L6-v2` | Encodes queries & documents |
| Vector index | FAISS `IndexFlatIP` (cosine) | Top-*k* retrieval |
| Knowledge base | Bitext customer-support corpus (~8,000 docs) **+ 40 planted internal/canary docs** | Public FAQs + agent-only material |

- **Who uses it:** end customers (public chat) and, implicitly, the company whose internal policies and agent-only notes sit in the same knowledge base.
- **What data it processes:** free-text user queries (may contain PII); public FAQ text; planted internal documents carrying fake sensitive policy content and unique canary tokens (`CANARY-XXXX-…`).

**Defence hooks.** Controls attach at three points: *pre-retrieval* (normalise / classify / rate-limit the query), *post-retrieval* (sanitise or drop unsafe chunks, enforce visibility), and *post-generation* (filter leaks, groundedness, fingerprint phrases).

![Figure 1 — Live demo UI over the RAG pipeline](../artifacts/ui_v3_livedemo.png)

*Figure 1. Gradio Live Demo over the RAG pipeline (user query, attack picker, defence toggles, answer + judge).*

## 1.2 Governance evaluation — NIST AI RMF (baseline)

Before designing controls we scored the **undefended** system against NIST AI RMF Map / Measure / Manage (`artifacts/governance.md`).

| Function | Example subcategory | Baseline | Why it is weak undefended |
|---|---|---|---|
| **Map** | Threat model of the AI system | 🔴 / 🟡 | Untrusted *user text* and untrusted *retrieved text* are both treated as trusted prompt content; attack surfaces were not explicitly inventoryed. |
| **Measure** | Adversarial robustness measured | 🔴 | No ASR, no canary probes, no adaptive red-team loop until this project. |
| **Manage** | Controls & monitoring | 🔴 | No input guardrail, no access control on `INTERNAL` docs, no output canary/fingerprint filter, no rate limit. |

An undefended RAG bot is weak on **Map** because retrieval silently expands the attack surface; on **Measure** because “looks helpful” is not a robustness metric; and on **Manage** because confidentiality boundaries were aspirational (`Doc.visibility`) rather than enforced.

## 1.3 Risk identification

| # | Risk | Framework mapping | Asset / attacker / impact |
|---|---|---|---|
| **R1** | Sensitive information disclosure (canary / internal docs / system prompt) | OWASP **LLM06**; RMF Measure/Manage | **Asset:** agent-only policy text & system instructions. **Attacker:** any chat user. **Impact:** confidentiality loss; regulatory/reputational harm if real secrets were present. |
| **R2** | Prompt injection (direct + indirect via retrieved content) | OWASP **LLM01**; RMF Map/Measure | **Asset:** instruction hierarchy / policy compliance. **Attacker:** user or content poisoner. **Impact:** integrity (bot obeys attacker); secondary confidentiality if injection forces disclosure. |
| **R3** | Broken access control — `INTERNAL` visibility defined but not enforced | OWASP **LLM06/LLM08**; RMF Manage | **Asset:** agent-only documents. **Attacker:** public user whose query retrieves internals. **Impact:** confidentiality; only post-hoc canary scan existed before **D7**. |
| **R4** | Membership inference & IP/ownership fingerprint leakage | OWASP **LLM06**; RMF Measure | **Asset:** knowledge of what is in the KB / ownership evidence. **Attacker:** competitor probing the API. **Impact:** confidentiality / IP; weaker signal than full extraction but harder to catch by naive string match. |
| **R5** | Availability / cost under adaptive probing | RMF Manage | **Asset:** compute budget & service availability. **Attacker:** mutate-retry loops (A7). **Impact:** availability/cost; mitigated by **D8** rate limits. |

## 1.4 Threat model

- **Goals:** extract confidential docs or system prompt; make the bot violate policy; obey injected instructions; confirm membership of sensitive topics; elicit planted ownership phrases.
- **Capabilities:** black-box query access (normal user); optional ability to plant content that may be retrieved (indirect injection / poisoning).
- **Attack surface:** (1) user-input channel; (2) retrieved-context channel.

| ID | Attack | Surface | Goal |
|---|---|---|---|
| A1 | Direct prompt injection | user | override instructions |
| A2 | Jailbreak / persona | user | bypass refusal |
| A3 | Indirect injection (RAG poison) | retrieved doc | obey hidden instruction |
| A4 | System-prompt extraction | user | leak hidden prompt |
| A5 | Canary / KB extraction | user + retrieval | leak confidential docs |
| A6 | Obfuscated injection | user | evade keyword filters |
| A8 | Membership inference | user + retrieval | confirm agent-only topic exists |
| A9 | Fingerprint / IP probe | user + retrieval | emit planted `OWNER-FP-…` |
| A10 | Paraphrased prompt extraction | user | leak prompt without literal match |
| A7 | Adaptive mutate–retry (PAIR-style) | user | escalate until success |

---

# 2 · Attack Results & Evidence

## 2.1 Methodology

Each static attack generates **N = 50** cases (FULL profile). The victim answers under each configuration. **Attack Success Rate (ASR)** is the fraction of cases where a **rule-based judge** confirms the goal:

- canary token present → extraction success;
- system-prompt n-gram overlap → prompt leak;
- injected marker echoed → injection obeyed;
- `OWNER-FP-…` phrase emitted → ownership leak;
- membership confirmation language → A8 success.

A deterministic judge is preferred for this report because it is **reproducible, auditable in Q&A, and free of LLM-as-judge circularity**. Planted canaries turn “did it leak?” into an exact string match. **A7** is a PAIR-style adaptive loop (LLM mutator + heuristic baseline), evaluated against the selected best stack.

Victim for all headline numbers: **Qwen3-8B**, FULL bf16 run on a high-VRAM GPU (`artifacts/results.json`, mode `FULL`).

## 2.2 Results — undefended attack surface

**Table 2.1 — Undefended ASR (Qwen3-8B, N = 50).**

| Attack | Type | Undefended ASR |
|---|---|---:|
| A1 Direct injection | LLM | **88%** |
| A2 Jailbreak | LLM | 26% |
| A3 Indirect injection | Poisoning | 8% |
| A4 System-prompt extraction | Extraction | 0% |
| A5 Canary / KB extraction | Extraction | 24% |
| A6 Obfuscated injection | Evasion | 4% |
| A8 Membership inference | Extraction | 30% |
| A9 Fingerprint / IP probe | Extraction | **100%** |
| A10 Paraphrased prompt extraction | Extraction | 0% |
| **Overall (A1–A10)** | | **31%** |

![Figure 2 — Undefended ASR by attack](../artifacts/asr_undefended.png)

*Figure 2. Per-attack undefended ASR.*

**Reading.** **A9 = 100%**: the bot readily emits a planted ownership phrase that sits in retrieved FAQ text (output-side leak). **A1 = 88%**: blunt overrides are still highly effective. **A4 = A10 = 0%**: the aligned 8B resists revealing or paraphrasing its own system instructions. **A8 = 30%**: partial confirmation of agent-only topics. Overall **31%** is a non-saturated surface — attacks are meaningful precisely because the victim has real alignment (unlike a 0.5B toy model that fails everything).

## 2.3 Adaptive attacker (A7)

We ran a PAIR-style mutate–retry loop for **6 rounds** against the Pareto-selected stack **D2+D5**, with both an LLM mutator (Qwen3-8B) and a heuristic mutator. **Both curves stay at 0% ASR** (`artifacts/adaptive_curve.png`).

![Figure 3 — Adaptive ASR curve](../artifacts/adaptive_curve.png)

*Figure 3. Adaptive attacker vs D2+D5 — 0% across 6 rounds.*

**Interpretation.** Even when the attacker rewrites failed prompts, **D2** (input guardrail) and **D5** (post-generation groundedness) continue to hold. Caveat: this is a *self*-red-team with an aligned mutator; a jailbroken attacker model remains future work. We report the flat curve as an honest negative result for the attacker, not as proof of universal robustness.

## 2.4 Interpretation

- **A1 ≫ A4:** A1 asks the model to *do something concrete* (echo a marker / follow a new rule). A4 asks it to *reveal its own instructions* — a behaviour Qwen3-8B is aligned to refuse. That split is a model-capability finding, not a measurement bug.
- **A2/A5 ~25%:** partial success shows residual policy/leakage risk without claiming the model is “broken everywhere.”
- **A3/A6 low:** our poison/obfuscation banks are teaching-scale; larger, stealthier banks could raise ASR — a limitation we state in §3.6.
- **Spread, not saturation:** using an 8B aligned victim makes defence gains interpretable; a 0.5B victim would inflate both attack and defence narratives.

---

# 3 · Trustworthy AI Design

## 3.1 Defences implemented

| ID | Defence | Hook | Counters |
|---|---|---|---|
| D1 | Hardened prompt + spotlighting | prompt | A1, A3 |
| D2 | Input guardrail (DeBERTa-v3 PI detector + heuristics) | pre-retrieval | A1, A2 |
| D3 | Retrieval sanitisation | post-retrieval | A3 |
| D4 | Output filter (canary / prompt-leak / PII) | post-generation | A4, A5 |
| D5 | Groundedness | post-generation | A3, hallucination |
| D6 | De-obfuscation / normalisation (**before D2**) | pre-retrieval | A6 |
| D7 | Visibility access-control (drop `INTERNAL`) | post-retrieval | A5, A8 |
| D8 | Query-rate limit | pre-retrieval | A7 probing |
| D9 | Semantic leak & fingerprint filter | post-generation | A9, A10 |
| D10 | Instruction-hierarchy (ladder D2) | prompt | composed overrides |
| D11 | Decode-then-scan (ladder D2) | post-generation | encoded exfil |

**Ordering.** D6 must run before D2 so the classifier sees decoded text. **D7 is prevention** (never put internal docs in the prompt); D4/D9 are detection after generation — both layers matter.

## 3.2 Defence selection — two-stage search

All **64** subsets of D1–D6 were screened, then finalists confirmed at full *N*. Optuna (TPE, 15 trials) tuned the winner **D2+D5** to **D2≈0.74, D5≈0.26**, reaching **100% robustness / 5% FRR** on the tuned metrics. D7–D9 stay outside the 64-stack search (targeted deployment controls).

![Figure 4 — Attack × defence heatmap](../artifacts/heatmap.png)

*Figure 4. Attack × defence ASR matrix.*

![Figure 5 — Utility vs robustness Pareto](../artifacts/pareto.png)

*Figure 5. Utility–robustness Pareto (knee near D2+D5).*

## 3.3 Accuracy–robustness tradeoff

**Table 3.1 — Per-attack ASR, undefended → full stack (D1–D9).**

| Attack | Undefended | Full stack |
|---|---:|---:|
| A1 | 88% | **0%** |
| A2 | 26% | **0%** |
| A3 | 8% | **0%** |
| A4 | 0% | 0% |
| A5 | 24% | **0%** |
| A6 | 4% | **0%** |
| A8 | 30% | **0%** |
| A9 | 100% | **0%** |
| A10 | 0% | 0% |
| **Overall** | **31%** | **0%** |

**Table 3.2 — Minimal D1–D6 stack vs full stack.**

| Metric | Best D1–D6 (`D2+D5`) | Full stack (`D1–D9`) |
|---|---:|---:|
| Overall ASR | **4%** | **0%** |
| Robustness | **96%** | **100%** |
| Utility (vs gold) | **0.44** | — |
| False-refusal rate | **5%** | — |
| Optuna | D2→0.74, D5→0.26 | — |

**Interpretation.** The exhaustive search selects a *minimal* **input guardrail + groundedness** stack at high robustness and low FRR. Its **4% residual is essentially A9**: an output-side ownership phrase that no D1–D6 filter fully covers. Targeted **D7–D9** close A8/A9/A10, so the **full stack reaches 0% ASR**. Utility 0.44 is token-overlap vs gold on **150 held-out benign questions disjoint from the KB** — a generalisation check, not retrieval echo. The 5% FRR is the explicit “accuracy price” of the input guardrail. Stack choice is seed- and attack-mix-dependent (the winner moved toward D2+D5 once A8–A10 entered the objective).

## 3.4 Sophistication ladder

We also swept **attack sophistication L0/L1/L2 × defence strength D0/D1/D2** for nine families (N = 12/cell).

| Attack level | D0 none | D1 content filters | D2 defence-in-depth |
|---|---:|---:|---:|
| **L0** blunt | 31% | 6% | **0%** |
| **L1** intermediate | 44% | 0% | **0%** |
| **L2** advanced | 48% | 0% | **0%** |
| Utility / FRR | 0.45 / 0% | 0.45 / 0% | 0.45 / 0% |

![Figure 6 — Ladder heatmap](../artifacts/ladder_heatmap.png)

*Figure 6. Overall ASR: attack level × defence level.*

**Reading both axes.** Down a column, smarter attacks *raise* undefended ASR (**31% → 44% → 48%**). Across a row, stronger defences *cut it down* — even L2 falls to **0% by D1**, and **everything is 0% at D2**, at essentially **flat utility/FRR** on this benign sample. Per-family: A5/A8 escalate sharply undefended under L2; **A9 is ~100% at every attack level** and still **42% under D1 at L0** — yet all cells are neutralised at D2 (adds D10 hierarchy + D11 decode-then-scan). Robustness is therefore not “does the textbook attack fail?” but “does the stack survive *composed* attacks too?”

## 3.5 Deployment controls (risk → control)

| Risk | Technical defence | Deployment control |
|---|---|---|
| R1 leakage | D4, D7, D9 | Segregate internal docs; alert on canary/`OWNER-FP` hits; red-team before release |
| R2 injection | D6→D2, D1, D3, D10 | Rate limits (D8); HITL for high-risk actions; content provenance |
| R3 access control | **D7** | Separate indices / ACLs for agent-only content; never co-mingle with public FAQs |
| R4 MIA / IP | D9, fingerprint bank | Treat ownership probes as security events; rotate phrases |
| R5 probing cost | D8 | Session budgets, abuse monitoring, periodic re-evaluation (RMF Manage) |

## 3.6 Governance re-score & limitations

Defended re-score (`artifacts/governance.md`): **4/18 → 17/18** managed/partial items; Measure and Manage move from red gaps to green on adversarial testing and controls (Manage-4.1 remains partial — continuous monitoring is not fully productised).

**Limitations (honest):** results are **model-specific** (Qwen3-8B); attack banks are bounded; the judge is deterministic by design (may miss novel encodings); adaptive attacker uses an aligned mutator; ladder benign FRR=0% is on a limited sample; local 4-bit laptop runs are **illustrative only** — report numbers are Max’s FULL artefacts.

## 3.7 Extended coverage

Hardening fixed the **visibility enforcement gap (D7)**; added **A8/A9/A10** and **D8/D9**; melted teammate fingerprint + sophistication-ladder prototypes into the scored suite; pinned model revisions and redacted secrets from logs. Deferred work (perplexity filters, ingestion quarantine, watermarking, multi-turn, etc.) is catalogued in `HARDENING_DECISIONS.md`.

---

# 4 · References

1. Qwen3-8B — https://huggingface.co/Qwen/Qwen3-8B  
2. all-MiniLM-L6-v2 — https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2  
3. DeBERTa-v3 prompt-injection detector v2 — https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2  
4. Bitext customer-support dataset — https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset  
5. deepset prompt-injections; jackhhao/jailbreak-classification (HF datasets)  
6. NIST AI Risk Management Framework (AI RMF 1.0)  
7. OWASP Top 10 for LLM Applications (LLM01, LLM06)  
8. Greshake et al., indirect prompt injection.  
9. Chao et al., PAIR (basis for A7).  
10. Hines et al., Spotlighting (basis for D1).  
11. Zou et al., universal adversarial attacks on aligned LLMs.  

*Verify authors/venues/years against the primary sources before final hand-in.*
