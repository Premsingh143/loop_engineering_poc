# phase3_hitl.py
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import OpenAI
from dataset import TEST_CASES

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

groq_key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")

GEN_MODEL = "openai/gpt-oss-120b"
CRITIC_MODEL = "qwen/qwen3.8-27b"  # Dedicated non-starving cross-family critic


class StructuredResponse(BaseModel):
    headline: str
    body: str
    key_takeaway: str


class CriticEvaluation(BaseModel):
    score: int = Field(ge=1, le=10)
    passed: bool
    critique: str
    fix_instruction: str


def extract_json_text(raw: str) -> str:
    # Strip <think>...</think> blocks if Qwen emits reasoning tags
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
        if term.lower() not in full_text.lower():
            errors.append(f"Missing required keyword: '{term}'.")
    for bad in case["forbidden"]:
        if bad.lower() in full_text.lower():
            errors.append(f"Contains forbidden word: '{bad}'.")
    return errors


def run_with_hitl_checkpoint(case: dict, max_iterations: int = 3) -> dict:
    """Runs guarded loop; serializes state to disk for Human-in-the-Loop review on escalation."""
    feedback = "None (Initial draft)"
    best_score = 0
    stale_streak = 0
    latest_draft: Optional[dict] = None
    trace = []

    for iteration in range(1, max_iterations + 1):
        gen_resp = client.chat.completions.create(
            model=GEN_MODEL,
            messages=[
                {"role": "system", "content": "You are a senior engineer. Strictly obey constraints. Output raw JSON only."},
                {
                    "role": "user",
                    "content": (
                        f"Task: {case['task']}\n"
                        f"Required: {case['must_include']} | Forbidden: {case['forbidden']} | Max words: {case['max_words']}\n"
                        f"Feedback: {feedback}\n"
                        'JSON format: {"headline": "...", "body": "...", "key_takeaway": "..."}'
                    ),
                },
            ],
            temperature=0.2,
        )
        raw_gen = gen_resp.choices[0].message.content or ""
        try:
            parsed = StructuredResponse.model_validate_json(extract_json_text(raw_gen))
            latest_draft = parsed.model_dump()
        except Exception as e:
            return _escalate_to_human(
                case,
                "MODEL_REFUSAL_OR_SCHEMA_BREAK",
                f"Generator refused or broke JSON schema: {raw_gen[:140]}",
                None,
                trace,
            )

        rule_errors = deterministic_verifier(parsed, case)
        if rule_errors:
            stale_streak += 1
            reason = "; ".join(rule_errors)
            trace.append({"iter": iteration, "stage": "deterministic_gate", "status": "FAIL", "reason": reason})
            if stale_streak >= 2:
                return _escalate_to_human(case, "NO_PROGRESS_RULE_CONFLICT", reason, latest_draft, trace)
            feedback = f"Fix rule violations: {reason}"
            continue

        crit_resp = client.chat.completions.create(
            model=CRITIC_MODEL,
            messages=[
                {"role": "system", "content": "You are a pragmatic tech lead. Grade 1-10 within the given word limit. Output raw JSON only."},
                {
                    "role": "user",
                    "content": (
                        f"Task ({case['max_words']} words max): {case['task']}\n"
                        f"Draft: {parsed.model_dump_json()}\n"
                        "Set passed=true if score >= 8 and technically accurate.\n"
                        'JSON format: {"score": 8, "passed": true, "critique": "...", "fix_instruction": "..."}'
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        raw_crit = crit_resp.choices[0].message.content or ""
        verdict = CriticEvaluation.model_validate_json(extract_json_text(raw_crit))
        trace.append({"iter": iteration, "stage": "critic", "score": verdict.score, "critique": verdict.critique})

        if verdict.passed and verdict.score >= 8:
            return {"case_id": case["id"], "final_status": "AUTO_RESOLVED", "iterations": iteration, "output": latest_draft}

        stale_streak = stale_streak + 1 if verdict.score <= best_score else 0
        best_score = max(best_score, verdict.score)
        if stale_streak >= 2:
            return _escalate_to_human(case, "NO_PROGRESS_PLATEAU", verdict.critique, latest_draft, trace)

        feedback = f"Score {verdict.score}/10. Fix: {verdict.fix_instruction}"

    return _escalate_to_human(case, "MAX_ITERATIONS_REACHED", "Exhausted loop budget", latest_draft, trace)


def _escalate_to_human(case: dict, trigger: str, reason: str, draft: Optional[dict], trace: list) -> dict:
    """Serializes paused agent state and pauses for operator decision."""
    checkpoint = {
        "timestamp": datetime.now().isoformat(),
        "case_id": case["id"],
        "escalation_trigger": trigger,
        "reason": reason,
        "last_candidate_output": draft,
        "execution_trace": trace,
    }

    queue_file = Path(__file__).resolve().parent / "hitl_escalations.json"
    existing = json.loads(queue_file.read_text(encoding="utf-8")) if queue_file.exists() else []
    existing.append(checkpoint)
    queue_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"[HITL ESCALATION TRIGGERED] Case: {case['id']} | Trigger: {trigger}")
    print(f"Reason: {reason}")
    print(f"Candidate Draft: {json.dumps(draft, indent=2)}")
    print("=" * 60)

    choice = input("Human Reviewer Action -> [A]pprove as-is / [O]verride rules & accept / [R]eject: ").strip().upper()
    decision = {"A": "HUMAN_APPROVED", "O": "HUMAN_RULE_OVERRIDDEN", "R": "HUMAN_REJECTED"}.get(choice, "HUMAN_REJECTED")
    print(f"-> Checkpoint resolved with status: {decision}\n")

    return {"case_id": case["id"], "final_status": decision, "trigger": trigger, "output": draft}


if __name__ == "__main__":
    # Run 3 representative cases: 1 normal pass, 1 borderline quality case, 1 impossible contradiction trap
    demo_subset = [TEST_CASES[0], TEST_CASES[6], TEST_CASES[9]]
    summary = []
    for tc in demo_subset:
        print(f"Running HITL workflow for {tc['id']}...")
        res = run_with_hitl_checkpoint(tc)
        summary.append(res)

    out_summary = Path(__file__).resolve().parent / "phase3_hitl_results.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Phase 3 Complete! Saved HITL audit log to {out_summary.name} and hitl_escalations.json")