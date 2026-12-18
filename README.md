# 🔁 Runtime AI & Prompt Loop Engineering PoC

A 4-phase Proof of Concept (PoC) and interactive Streamlit Control Plane demonstrating **Runtime AI Loop Engineering**—combining structured JSON contracts, zero-cost deterministic Python verification gates, cross-family Critic LLMs, termination guardrails, and Human-in-the-Loop (HITL) state serialization.

> **Core Thesis:** Production reliability in LLM workflows does not come from crafting a single static prompt. It comes from engineering the closed-loop control architecture surrounding the model: `Prompt → Generate → Tier-1 Code Gate → Tier-2 Critic LLM → Guardrails → Exit / HITL`.

---

## 🏗️ Architecture Overview

1. **Typed JSON Contract:** Enforces strict `{headline, body, key_takeaway}` output schemas via Pydantic v2.
2. **Generator LLM:** Drafts technical responses (`openai/gpt-oss-120b` via Groq).
3. **Tier-1 Deterministic Code Gate (`$0`, `0ms`):** Validates hard rules (word limits, mandatory keywords, forbidden buzzwords) in Python *before* calling a Critic LLM.
4. **Tier-2 Calibrated Critic LLM:** Independent cross-family model (`qwen/qwen3.8-27b`) grades technical depth within the exact task constraints.
5. **Mandatory Termination Guardrails:**
   - Verified pass threshold met
   - Hard `max_iterations` budget cap
   - No-progress streak detector (`NO_PROGRESS_EXIT`) & refusal/schema-break trap
6. **Human-in-the-Loop (HITL) Checkpointing:** Serializes full execution traces to `hitl_escalations.json` and pauses for operator triage (`Approve` / `Override` / `Reject`).

---

## 📊 Empirical Benchmark Summary (10-Case Suite)

Evaluated across 8 standard engineering workflows (`TC01`–`TC08`) and 2 adversarial edge-case traps (`TC09` length compression, `TC10` contradictory constraints):

| Architecture / Phase | Pass / Auto-Resolve Rate | Avg Turns | Avg Tokens | Avg Latency | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 1: Single-Shot Baseline** | `9/10 (90.0%)` | `1.00` | `809.1` | `1.69s` | Fast & cheap, but fails silently on contradictory constraints (`TC10`). |
| **Phase 2A: Self-Reflexion Loop** | `9/10 (90.0%)` | `1.50` | `1,276.9` | `5.75s` | Self-healed multi-constraint drafts (`TC06`, `TC08`) on Turn 2; burned 4,201 tokens on `TC10` without early exit. |
| **Phase 2B: Dual-Critic (Uncalibrated)** | `1/10 (10.0%)` | `3.00` | `7,036.9` | `26.88s` | Triggered `NO_PROGRESS_EXIT` on 8/10 tasks—exposed **reasoning-token starvation** (`gpt-oss-20b`) and **rubric scope mismatch**. |
| **Phase 3: Calibrated Dual-Critic + HITL** | `2/2 Auto + 1/1 HITL` | `1.33` | `~1,450` | `~4.20s` | `qwen/qwen3.8-27b` + calibrated rubric auto-resolved `TC01` & `TC07`; `TC10` escalated cleanly and resolved as `HUMAN_REJECTED`. |

---

## 📂 Repository Structure

```text
loop_engineering_poc/
├── app.py                        # Interactive Streamlit Control Plane & HITL UI
├── dataset.py                    # 10-case benchmark suite (8 standard + 2 adversarial traps)
├── phase1_baseline.py            # Phase 1: Single-shot control baseline
├── phase2_loops.py               # Phase 2: Self-Reflexion vs. Guarded Dual-Critic loops
├── phase3_hitl.py                # Phase 3: Calibrated Critic + HITL CLI checkpointing
├── phase4_report.py              # Phase 4: Automated CSV/JSON telemetry aggregator
├── phase1_baseline.csv           # Recorded Phase 1 benchmark telemetry
├── phase2_loops.csv              # Recorded Phase 2 benchmark telemetry
├── phase3_hitl_results.json      # Recorded Phase 3 audit summary
├── hitl_escalations.json         # Serialized HITL escalation queue
├── requirements.txt              # Python dependencies
├── .env.example                  # Safe environment variable template
└── .gitignore                    # Blocks .env, .venv/, and local cache files
```

---

## 🚀 Quickstart

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/Premsingh143/loop-engineering-poc.git
cd loop-engineering-poc

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Keys (`.env`)
Copy `.env.example` to `.env` and add your Groq API key (`.env` is gitignored and never committed):
```bash
cp .env.example .env
```
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Launch the Interactive Streamlit UI
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to explore:
- **Tab 1 — Live Loop Playground & HITL:** Run any benchmark case or custom prompt across Single-Shot, Self-Reflexion, or Calibrated Dual-Critic + HITL modes.
- **Tab 2 — Benchmark Analytics:** Interactive token/latency charts and per-task CSV logs.
- **Tab 3 — HITL Escalation Audit Log:** Full history of paused checkpoints and operator decisions.
- **Tab 4 — Dataset & Architecture Spec:** Complete view of all 10 test cases and constraints.

### 4. Re-run CLI Benchmarks (Optional)
```bash
python phase1_baseline.py
python phase2_loops.py
python phase3_hitl.py
python phase4_report.py
```

---

## 🔑 Key Engineering Takeaways

1. **Tier-1 Code Gates First:** Always run deterministic Python checks (schema, length, regex, keywords) at `$0` cost before invoking a Critic LLM.
2. **Guard Against Reasoning-Token Starvation:** Allocate generous `max_tokens` (`>= 1024`) and strip `<think>...</think>` blocks before JSON parsing when using reasoning models.
3. **Align Critic Rubrics with Task Constraints:** Always pass the generator's word cap and scope limits into the Critic prompt to avoid false-positive plateaus.
4. **Treat Refusals as HITL Triggers:** Wrap JSON parsing in `try/except` handlers so plain-text model refusals escalate gracefully instead of crashing the pipeline.