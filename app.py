# app.py
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from dataset import TEST_CASES

# ---------------------------------------------------------
# 1. PAGE CONFIG & CREDENTIAL SETUP
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Loop Engineering Control Plane",
    page_icon="🔁",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

groq_key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
GEN_MODEL = "openai/gpt-oss-120b"
CRITIC_MODEL = "qwen/qwen3.8-27b"


@st.cache_resource
def get_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")


# ---------------------------------------------------------
# 2. SCHEMAS & DETERMINISTIC VERIFIERS
# ---------------------------------------------------------
class StructuredResponse(BaseModel):
    headline: str = Field(description="Short 5-8 word title")
    body: str = Field(description="Main technical response")
    key_takeaway: str = Field(description="One-sentence summary")


class CriticEvaluation(BaseModel):
    score: int = Field(ge=1, le=10)
    passed: bool
    critique: str
    fix_instruction: str


def extract_json_text(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    return match.group(0) if match else cleaned


def deterministic_verifier(output: StructuredResponse, case: dict) -> List[str]:
    errors = []
    full_text = f"{output.headline} {output.body} {output.key_takeaway}"
    words = len(output.body.split())

    if words > case["max_words"]:
        errors.append(f"Word limit exceeded: {words}/{case['max_words']} words.")
    for term in case["must_include"]:
        if term.strip() and term.lower() not in full_text.lower():
            errors.append(f"Missing required keyword: '{term}'.")
    for bad in case["forbidden"]:
        if bad.strip() and bad.lower() in full_text.lower():
            errors.append(f"Contains forbidden word: '{bad}'.")
    return errors


def save_hitl_checkpoint(checkpoint: dict):
    queue_file = BASE_DIR / "hitl_escalations.json"
    existing = json.loads(queue_file.read_text(encoding="utf-8")) if queue_file.exists() else []
    existing.append(checkpoint)
    queue_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")


# ---------------------------------------------------------
# 3. LIVE LOOP EXECUTION ENGINE
# ---------------------------------------------------------
def execute_loop_pipeline(
    client: OpenAI,
    case: dict,
    mode: str,
    max_iterations: int = 3,
    target_score: int = 8,
) -> dict:
    t0 = time.time()
    total_tokens = 0
    feedback = "None (Initial draft)"
    best_score = 0
    stale_streak = 0
    latest_draft: Optional[dict] = None
    trace = []

    turns_allowed = 1 if mode == "Phase 1: Single-Shot Baseline" else max_iterations

    for iteration in range(1, turns_allowed + 1):
        step_t0 = time.time()
        gen_resp = client.chat.completions.create(
            model=GEN_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior engineer. Strictly satisfy all constraints. Output raw JSON only.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Task: {case['task']}\n"
                        f"Required terms: {', '.join(case['must_include'])}\n"
                        f"Forbidden terms: {', '.join(case['forbidden'])}\n"
                        f"Strict body limit: {case['max_words']} words.\n"
                        f"Prior Feedback: {feedback}\n\n"
                        'Return ONLY raw JSON: {"headline": "...", "body": "...", "key_takeaway": "..."}'
                    ),
                },
            ],
            temperature=0.2,
        )
        iter_tokens = gen_resp.usage.total_tokens if gen_resp.usage else 0
        total_tokens += iter_tokens
        raw_gen = gen_resp.choices[0].message.content or ""

        # Parse JSON / Catch Model Refusal
        try:
            parsed = StructuredResponse.model_validate_json(extract_json_text(raw_gen))
            latest_draft = parsed.model_dump()
        except Exception:
            reason = f"Generator refused or broke JSON schema: {raw_gen[:180]}"
            trace.append({
                "iteration": iteration,
                "stage": "Generator Schema / Refusal Check",
                "status": "ESCALATE",
                "tokens": iter_tokens,
                "latency": round(time.time() - step_t0, 2),
                "details": reason,
                "draft": None,
            })
            return {
                "case_id": case["id"],
                "mode": mode,
                "final_status": "HITL_ESCALATED",
                "trigger": "MODEL_REFUSAL_OR_SCHEMA_BREAK",
                "reason": reason,
                "iterations": iteration,
                "total_tokens": total_tokens,
                "total_latency": round(time.time() - t0, 2),
                "latest_draft": None,
                "trace": trace,
            }

        # Tier-1 Deterministic Python Code Gate
        rule_errors = deterministic_verifier(parsed, case)
        if rule_errors:
            stale_streak += 1
            err_msg = "; ".join(rule_errors)
            trace.append({
                "iteration": iteration,
                "stage": "Tier-1 Deterministic Code Gate ($0)",
                "status": "FAIL",
                "tokens": iter_tokens,
                "latency": round(time.time() - step_t0, 2),
                "details": err_msg,
                "draft": latest_draft,
            })

            if mode == "Phase 1: Single-Shot Baseline":
                return {
                    "case_id": case["id"],
                    "mode": mode,
                    "final_status": "FAIL",
                    "trigger": "SINGLE_SHOT_RULE_FAIL",
                    "reason": err_msg,
                    "iterations": 1,
                    "total_tokens": total_tokens,
                    "total_latency": round(time.time() - t0, 2),
                    "latest_draft": latest_draft,
                    "trace": trace,
                }

            if mode == "Phase 3: Calibrated Dual-Critic + HITL" and stale_streak >= 2:
                return {
                    "case_id": case["id"],
                    "mode": mode,
                    "final_status": "HITL_ESCALATED",
                    "trigger": "NO_PROGRESS_RULE_CONFLICT",
                    "reason": err_msg,
                    "iterations": iteration,
                    "total_tokens": total_tokens,
                    "total_latency": round(time.time() - t0, 2),
                    "latest_draft": latest_draft,
                    "trace": trace,
                }

            feedback = f"Fix rule violations: {err_msg}"
            continue

        # Tier-1 Passed! Check if we stop here (Phase 1 or Phase 2A)
        if mode in ("Phase 1: Single-Shot Baseline", "Phase 2A: Self-Reflexion Loop"):
            trace.append({
                "iteration": iteration,
                "stage": "Tier-1 Deterministic Code Gate ($0)",
                "status": "PASS",
                "tokens": iter_tokens,
                "latency": round(time.time() - step_t0, 2),
                "details": "All deterministic length, keyword, and forbidden checks passed.",
                "draft": latest_draft,
            })
            return {
                "case_id": case["id"],
                "mode": mode,
                "final_status": "PASS",
                "trigger": "VERIFIED_CLEAN",
                "reason": "Passed all deterministic checks",
                "iterations": iteration,
                "total_tokens": total_tokens,
                "total_latency": round(time.time() - t0, 2),
                "latest_draft": latest_draft,
                "trace": trace,
            }

        # Tier-2 Calibrated Semantic Critic LLM (Phase 3)
        crit_resp = client.chat.completions.create(
            model=CRITIC_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a pragmatic tech lead. Grade 1-10 strictly within the given word limit. Output raw JSON only.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Task ({case['max_words']} words max): {case['task']}\n"
                        f"Draft: {parsed.model_dump_json()}\n"
                        f"Set passed=true if score >= {target_score} and technically accurate.\n"
                        'JSON format: {"score": 8, "passed": true, "critique": "...", "fix_instruction": "..."}'
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        crit_tokens = crit_resp.usage.total_tokens if crit_resp.usage else 0
        total_tokens += crit_tokens
        raw_crit = crit_resp.choices[0].message.content or ""

        try:
            verdict = CriticEvaluation.model_validate_json(extract_json_text(raw_crit))
        except Exception as e:
            reason = f"Critic JSON parse failure: {e}"
            return {
                "case_id": case["id"],
                "mode": mode,
                "final_status": "HITL_ESCALATED",
                "trigger": "CRITIC_PARSE_ERROR",
                "reason": reason,
                "iterations": iteration,
                "total_tokens": total_tokens,
                "total_latency": round(time.time() - t0, 2),
                "latest_draft": latest_draft,
                "trace": trace,
            }

        passed_critic = verdict.passed and verdict.score >= target_score
        trace.append({
            "iteration": iteration,
            "stage": f"Tier-2 Calibrated Critic ({CRITIC_MODEL})",
            "status": "PASS" if passed_critic else "RETRY",
            "tokens": iter_tokens + crit_tokens,
            "latency": round(time.time() - step_t0, 2),
            "details": f"Score: {verdict.score}/10 | Critique: {verdict.critique}",
            "draft": latest_draft,
        })

        if passed_critic:
            return {
                "case_id": case["id"],
                "mode": mode,
                "final_status": "AUTO_RESOLVED",
                "trigger": "CRITIC_APPROVED",
                "reason": f"Critic approved ({verdict.score}/10)",
                "iterations": iteration,
                "total_tokens": total_tokens,
                "total_latency": round(time.time() - t0, 2),
                "latest_draft": latest_draft,
                "trace": trace,
            }

        stale_streak = stale_streak + 1 if verdict.score <= best_score else 0
        best_score = max(best_score, verdict.score)
        if stale_streak >= 2:
            return {
                "case_id": case["id"],
                "mode": mode,
                "final_status": "HITL_ESCALATED",
                "trigger": "NO_PROGRESS_PLATEAU",
                "reason": f"Score plateaued at {verdict.score}/10: {verdict.critique}",
                "iterations": iteration,
                "total_tokens": total_tokens,
                "total_latency": round(time.time() - t0, 2),
                "latest_draft": latest_draft,
                "trace": trace,
            }

        feedback = f"Score {verdict.score}/10. Fix: {verdict.fix_instruction}"

    # Max turns reached
    final_state = "HITL_ESCALATED" if mode == "Phase 3: Calibrated Dual-Critic + HITL" else "MAX_ITER_ABORT"
    return {
        "case_id": case["id"],
        "mode": mode,
        "final_status": final_state,
        "trigger": "MAX_ITERATIONS_REACHED",
        "reason": f"Exhausted {turns_allowed} iterations without convergence.",
        "iterations": turns_allowed,
        "total_tokens": total_tokens,
        "total_latency": round(time.time() - t0, 2),
        "latest_draft": latest_draft,
        "trace": trace,
    }


# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.title("🔁 Loop Engineering")
    st.caption("Runtime AI Control-Plane & HITL PoC")
    st.divider()

    api_input = st.text_input(
        "Groq API Key",
        value=groq_key,
        type="password",
        help="Auto-loaded from .env if present",
    )
    st.markdown(f"**Generator:** `{GEN_MODEL}`")
    st.markdown(f"**Critic:** `{CRITIC_MODEL}`")
    st.divider()

    st.markdown("### Control-Plane Flow")
    st.markdown(
        "1. **Pydantic JSON Contract**\n"
        "2. **Generator LLM** (`gpt-oss-120b`)\n"
        "3. **Tier-1 Python Gate** (`$0`, `0ms`)\n"
        "4. **Tier-2 Critic LLM** (`qwen3.8-27b`)\n"
        "5. **Guardrails** (`Max Turns` / `No-Progress`)\n"
        "6. **HITL Checkpoint** (`Approve / Override / Reject`)"
    )

# ---------------------------------------------------------
# 5. MAIN DASHBOARD TABS
# ---------------------------------------------------------
st.title("Runtime AI & Prompt Loop Engineering Control Plane")
st.markdown(
    "Interactive execution engine, multi-phase telemetry benchmark dashboard, and Human-in-the-Loop (HITL) escalation queue."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🚀 Live Loop Playground & HITL",
    "📊 Benchmark Analytics (Phases 1–3)",
    "🛡️ HITL Escalation Audit Log",
    "📚 Dataset & Architecture Spec",
])

# =========================================================
# TAB 1: LIVE INTERACTIVE LOOP PLAYGROUND
# =========================================================
with tab1:
    col_cfg, col_out = st.columns([1.05, 1.35], gap="large")

    with col_cfg:
        st.subheader("1. Configure Task & Loop Architecture")
        source_choice = st.radio(
            "Task Source",
            ["Select Benchmark Case (dataset.py)", "Custom Engineering Prompt"],
            horizontal=True,
        )

        if source_choice == "Select Benchmark Case (dataset.py)":
            case_map = {f"{c['id']} (max {c['max_words']}w)": c for c in TEST_CASES}
            selected_label = st.selectbox("Benchmark Test Case", list(case_map.keys()))
            base_case = case_map[selected_label]

            task_text = st.text_area("Task Prompt", value=base_case["task"], height=95)
            must_inc = st.text_input("Required Keywords (comma-separated)", value=", ".join(base_case["must_include"]))
            forbid = st.text_input("Forbidden Buzzwords (comma-separated)", value=", ".join(base_case["forbidden"]))
            max_w = st.number_input("Max Body Words", min_value=10, max_value=300, value=int(base_case["max_words"]))
            case_id = base_case["id"]
        else:
            case_id = "CUSTOM_TASK"
            task_text = st.text_area(
                "Task Prompt",
                value="Explain why database connection pooling reduces latency in microservices.",
                height=95,
            )
            must_inc = st.text_input("Required Keywords (comma-separated)", value="TCP, handshake, reuse")
            forbid = st.text_input("Forbidden Buzzwords (comma-separated)", value="magic, effortlessly")
            max_w = st.number_input("Max Body Words", min_value=10, max_value=300, value=65)

        mode = st.selectbox(
            "Loop Architecture Pattern",
            [
                "Phase 3: Calibrated Dual-Critic + HITL",
                "Phase 2A: Self-Reflexion Loop",
                "Phase 1: Single-Shot Baseline",
            ],
        )

        c1, c2 = st.columns(2)
        with c1:
            max_iters = st.slider("Max Iterations Cap", min_value=1, max_value=5, value=3)
        with c2:
            target_score = st.slider("Critic Pass Threshold", min_value=6, max_value=10, value=8)

        run_clicked = st.button("▶ Execute Loop Pipeline", type="primary", use_container_width=True)

    with col_out:
        st.subheader("2. Live Execution Trace & Outcome")

        if run_clicked:
            if not api_input:
                st.error("Please enter your GROQ_API_KEY in the sidebar or .env file.")
            else:
                active_case = {
                    "id": case_id,
                    "task": task_text,
                    "must_include": [x.strip() for x in must_inc.split(",") if x.strip()],
                    "forbidden": [x.strip() for x in forbid.split(",") if x.strip()],
                    "max_words": int(max_w),
                }
                with st.spinner(f"Running {mode} on {case_id}..."):
                    client = get_client(api_input)
                    res = execute_loop_pipeline(
                        client=client,
                        case=active_case,
                        mode=mode,
                        max_iterations=max_iters,
                        target_score=target_score,
                    )
                    st.session_state["last_run"] = res
                    st.session_state["hitl_resolved_status"] = None

        res = st.session_state.get("last_run")
        if res:
            # Top KPI Strip
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Final Status", res["final_status"])
            m2.metric("Turns Used", res["iterations"])
            m3.metric("Total Tokens", f"{res['total_tokens']:,}")
            m4.metric("Latency", f"{res['total_latency']}s")

            status = res["final_status"]
            if status in ("PASS", "AUTO_RESOLVED"):
                st.success(f"**Verified Success ({res['trigger']}):** {res['reason']}")
            elif status == "HITL_ESCALATED":
                st.error(f"**HITL Escalation Triggered ({res['trigger']}):** {res['reason']}")
            else:
                st.warning(f"**Terminated ({res['trigger']}):** {res['reason']}")

            # Interactive HITL Resolution Box
            if status == "HITL_ESCALATED":
                st.markdown("#### 🧑‍💻 Human-in-the-Loop (HITL) Operator Triage")
                if st.session_state.get("hitl_resolved_status"):
                    st.info(f"Checkpoint resolved and saved to `hitl_escalations.json`: **{st.session_state['hitl_resolved_status']}**")
                else:
                    b1, b2, b3 = st.columns(3)
                    decision = None
                    if b1.button("✅ Approve As-Is", use_container_width=True):
                        decision = "HUMAN_APPROVED"
                    if b2.button("⚠️ Override & Accept", use_container_width=True):
                        decision = "HUMAN_RULE_OVERRIDDEN"
                    if b3.button("🛑 Reject Task", use_container_width=True):
                        decision = "HUMAN_REJECTED"

                    if decision:
                        checkpoint = {
                            "timestamp": datetime.now().isoformat(),
                            "case_id": res["case_id"],
                            "escalation_trigger": res["trigger"],
                            "reason": res["reason"],
                            "human_decision": decision,
                            "last_candidate_output": res["latest_draft"],
                            "execution_trace": res["trace"],
                        }
                        save_hitl_checkpoint(checkpoint)
                        st.session_state["hitl_resolved_status"] = decision
                        st.rerun()

            # Final Verified Output Card
            if res["latest_draft"]:
                st.markdown("#### 📄 Structured JSON Deliverable")
                st.json(res["latest_draft"])

            # Iteration-by-Iteration Step Trace
            st.markdown("#### 🔍 Turn-by-Turn Execution Trace")
            for step in res["trace"]:
                icon = "✅" if step["status"] == "PASS" else ("⚠️" if step["status"] == "RETRY" else "🛑")
                with st.expander(
                    f"{icon} Turn {step['iteration']} — {step['stage']} [{step['status']}] ({step['latency']}s | {step['tokens']} tok)",
                    expanded=True,
                ):
                    st.write(step["details"])
                    if step.get("draft"):
                        st.caption(f"Body ({len(step['draft']['body'].split())} words): {step['draft']['body']}")
        else:
            st.info("Select a benchmark case (try **TC06_rag_chunking** for Turn-2 self-healing or **TC10_trap_contradiction** for live HITL escalation) and click **Execute Loop Pipeline**.")

# =========================================================
# TAB 2: BENCHMARK ANALYTICS DASHBOARD
# =========================================================
with tab2:
    st.subheader("Empirical Cross-Phase Benchmark Telemetry")

    p1_path = BASE_DIR / "phase1_baseline.csv"
    p2_path = BASE_DIR / "phase2_loops.csv"

    dfs = []
    if p1_path.exists():
        df1 = pd.read_csv(p1_path).rename(columns={"phase": "architecture"})
        dfs.append(df1)
    if p2_path.exists():
        df2 = pd.read_csv(p2_path)
        dfs.append(df2)

    if dfs:
        full_df = pd.concat(dfs, ignore_index=True)

        # Summary Table
        summary_rows = []
        for arch, grp in full_df.groupby("architecture", sort=False):
            total = len(grp)
            passed = int((grp["status"] == "PASS").sum())
            summary_rows.append({
                "Architecture": arch,
                "Pass Rate": f"{passed}/{total} ({round(passed / total * 100, 1)}%)",
                "Avg Turns": round(grp["iterations"].mean(), 2),
                "Avg Tokens": round(grp["tokens"].mean(), 1),
                "Avg Latency (s)": round(grp["latency_sec"].mean(), 2),
            })
        sum_df = pd.DataFrame(summary_rows)
        st.dataframe(sum_df, use_container_width=True, hide_index=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.markdown("**Average Token Consumption per Task**")
            st.bar_chart(sum_df.set_index("Architecture")["Avg Tokens"])
        with c_chart2:
            st.markdown("**Average End-to-End Latency (Seconds)**")
            st.bar_chart(sum_df.set_index("Architecture")["Avg Latency (s)"])

        st.markdown("#### Granular Per-Task Benchmark Logs")
        arch_filter = st.multiselect(
            "Filter by Architecture",
            options=full_df["architecture"].unique().tolist(),
            default=full_df["architecture"].unique().tolist(),
        )
        st.dataframe(full_df[full_df["architecture"].isin(arch_filter)], use_container_width=True, hide_index=True)
    else:
        st.warning("No CSV benchmark files found yet. Run `phase1_baseline.py` and `phase2_loops.py` first.")

# =========================================================
# TAB 3: HITL ESCALATION AUDIT LOG
# =========================================================
with tab3:
    st.subheader("Human-in-the-Loop (HITL) Serialized Checkpoints")
    p3_res_path = BASE_DIR / "phase3_hitl_results.json"
    hitl_q_path = BASE_DIR / "hitl_escalations.json"

    if p3_res_path.exists():
        st.markdown("#### Phase 3 Automated & Escalated Summary (`phase3_hitl_results.json`)")
        p3_data = json.loads(p3_res_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(p3_data), use_container_width=True, hide_index=True)

    if hitl_q_path.exists():
        st.markdown("#### Serialized Escalation Queue (`hitl_escalations.json`)")
        q_data = json.loads(hitl_q_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(reversed(q_data), 1):
            with st.expander(
                f"Checkpoint #{idx} — {item.get('case_id')} | Trigger: {item.get('escalation_trigger')} | {item.get('timestamp', '')}",
                expanded=(idx == 1),
            ):
                st.json(item)
    else:
        st.info("No HITL escalations logged yet. Trigger an impossible case like `TC10_trap_contradiction` in Tab 1 to create one.")

# =========================================================
# TAB 4: DATASET & ARCHITECTURE SPEC
# =========================================================
with tab4:
    st.subheader("10-Case Engineering Evaluation Suite (`dataset.py`)")
    ds_rows = [
        {
            "Case ID": c["id"],
            "Max Words": c["max_words"],
            "Must Include": ", ".join(c["must_include"]),
            "Forbidden": ", ".join(c["forbidden"]) if c["forbidden"] else "(none)",
            "Task": c["task"],
        }
        for c in TEST_CASES
    ]
    st.dataframe(pd.DataFrame(ds_rows), use_container_width=True, hide_index=True)