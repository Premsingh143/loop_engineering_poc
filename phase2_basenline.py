# phase2_loops.py
import csv
import os
import re
import time
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import OpenAI
from dataset import TEST_CASES

# 1. Load credentials cleanly
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

groq_key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")

if not groq_key:
    raise RuntimeError(f"GROQ_API_KEY missing in {env_path}")

# Generator Client (Groq - verified working on your account)
gen_client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
GEN_MODEL = "openai/gpt-oss-120b"

# Auto-discover an active second model on your Groq account for the Critic
available_models = [m.id for m in gen_client.models.list().data if "whisper" not in m.id and "guard" not in m.id]
critic_candidates = [m for m in available_models if m != GEN_MODEL and ("qwen" in m or "gpt-oss" in m or "llama" in m)]
CRITIC_MODEL = critic_candidates[0] if critic_candidates else GEN_MODEL
critic_client = gen_client

print(f"Available Groq Models: {available_models}")
print(f"Selected -> Generator: {GEN_MODEL} | Critic: {CRITIC_MODEL}")


# 2. Schemas
class StructuredResponse(BaseModel):
    headline: str = Field(description="Short 5-8 word title")
    body: str = Field(description="Main technical response")
    key_takeaway: str = Field(description="One-sentence summary")


class CriticEvaluation(BaseModel):
    score: int = Field(ge=1, le=10, description="Technical depth, clarity, and tone score (1-10)")
    passed: bool = Field(description="True ONLY if score >= 9 and response is production-ready")
    critique: str = Field(description="Specific missing technical nuance or tone flaw")
    fix_instruction: str = Field(description="Concrete edit instruction for the next iteration")


def extract_json_text(raw: str) -> str:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    return match.group(0) if match else raw


# 3. Tier-1 Deterministic Gate (Free, 0ms)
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


# 4. Architecture A: Self-Reflexion Loop (Single Model Self-Correction)
def run_self_reflexion(case: dict, max_iterations: int = 4) -> dict:
    t0 = time.time()
    total_tokens = 0
    feedback = "None (Initial draft)"
    last_errors = []

    for iteration in range(1, max_iterations + 1):
        prompt = (
            f"Task: {case['task']}\n"
            f"Required terms: {', '.join(case['must_include'])}\n"
            f"Forbidden terms: {', '.join(case['forbidden'])}\n"
            f"Strict body limit: {case['max_words']} words.\n"
            f"Previous Self-Reflection Feedback: {feedback}\n\n"
            "Return ONLY a raw JSON object with keys: "
            '{"headline": "...", "body": "...", "key_takeaway": "..."}'
        )

        resp = gen_client.chat.completions.create(
            model=GEN_MODEL,
            messages=[
                {"role": "system", "content": "You are a senior engineer. Strictly satisfy all constraints. Output raw JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        total_tokens += resp.usage.total_tokens if resp.usage else 0
        raw = resp.choices[0].message.content or ""

        try:
            parsed = StructuredResponse.model_validate_json(extract_json_text(raw))
            last_errors = deterministic_verifier(parsed, case)
        except Exception as e:
            last_errors = [f"JSON Parse Error: {e}"]

        if not last_errors:
            return {
                "architecture": "Phase2_SelfReflexion",
                "case_id": case["id"],
                "status": "PASS",
                "iterations": iteration,
                "tokens": total_tokens,
                "latency_sec": round(time.time() - t0, 2),
                "exit_reason": "Verified clean",
            }

        feedback = f"Attempt {iteration} failed checks: {'; '.join(last_errors)}. Rewrite to resolve every error."

    return {
        "architecture": "Phase2_SelfReflexion",
        "case_id": case["id"],
        "status": "MAX_ITER_ABORT",
        "iterations": max_iterations,
        "tokens": total_tokens,
        "latency_sec": round(time.time() - t0, 2),
        "exit_reason": f"Exhausted {max_iterations} turns: {'; '.join(last_errors)}",
    }


# 5. Architecture B: Cross-Model Dual-Critic Loop + No-Progress Guardrail
def run_dual_critic_loop(case: dict, max_iterations: int = 4, target_score: int = 9) -> dict:
    t0 = time.time()
    total_tokens = 0
    feedback = "None (Initial draft)"
    best_score = 0
    stale_streak = 0
    last_reason = ""

    for iteration in range(1, max_iterations + 1):
        # Step A: Generator produces draft
        gen_prompt = (
            f"Task: {case['task']}\n"
            f"Required terms: {', '.join(case['must_include'])}\n"
            f"Forbidden terms: {', '.join(case['forbidden'])}\n"
            f"Strict body limit: {case['max_words']} words.\n"
            f"Critic Feedback to Address: {feedback}\n\n"
            "Return ONLY a raw JSON object with keys: "
            '{"headline": "...", "body": "...", "key_takeaway": "..."}'
        )
        gen_resp = gen_client.chat.completions.create(
            model=GEN_MODEL,
            messages=[
                {"role": "system", "content": "You are a principal engineer writing crisp, high-signal technical notes. Raw JSON only."},
                {"role": "user", "content": gen_prompt},
            ],
            temperature=0.2,
        )
        total_tokens += gen_resp.usage.total_tokens if gen_resp.usage else 0
        raw_gen = gen_resp.choices[0].message.content or ""

        try:
            parsed = StructuredResponse.model_validate_json(extract_json_text(raw_gen))
        except Exception as e:
            stale_streak += 1
            last_reason = f"Schema parse error: {e}"
            if stale_streak >= 2:
                return _result("NO_PROGRESS_EXIT", case["id"], iteration, total_tokens, t0, last_reason)
            feedback = last_reason
            continue

        # Step B: Tier-1 Deterministic Gate (Saves Critic tokens if hard rules fail)
        rule_errors = deterministic_verifier(parsed, case)
        if rule_errors:
            stale_streak += 1
            last_reason = "; ".join(rule_errors)
            if stale_streak >= 2:
                return _result("NO_PROGRESS_EXIT", case["id"], iteration, total_tokens, t0, f"Guardrail triggered: {last_reason}")
            feedback = f"Hard rule failures: {last_reason}"
            continue

        # Step C: Tier-2 Independent Critic LLM (Grades technical depth & actionability)
        critic_prompt = (
            f"Task: {case['task']}\n"
            f"Candidate JSON:\n{parsed.model_dump_json(indent=2)}\n\n"
            "Grade strictly on technical precision, concrete engineering detail, and clarity (1-10). "
            "Set passed=true ONLY if score >= 9 and there is zero fluff.\n"
            "Return ONLY raw JSON matching: "
            '{"score": 8, "passed": false, "critique": "...", "fix_instruction": "..."}'
        )
        crit_resp = critic_client.chat.completions.create(
            model=CRITIC_MODEL,
            messages=[
                {"role": "system", "content": "You are a strict principal engineering reviewer. Output raw JSON only."},
                {"role": "user", "content": critic_prompt},
            ],
            temperature=0.1,
        )
        total_tokens += crit_resp.usage.total_tokens if crit_resp.usage else 0
        raw_crit = crit_resp.choices[0].message.content or ""

        try:
            verdict = CriticEvaluation.model_validate_json(extract_json_text(raw_crit))
        except Exception as e:
            last_reason = f"Critic JSON error: {e}"
            stale_streak += 1
            if stale_streak >= 2:
                return _result("NO_PROGRESS_EXIT", case["id"], iteration, total_tokens, t0, last_reason)
            continue

        # Step D: Check Exit Criteria
        if verdict.passed and verdict.score >= target_score:
            return _result("PASS", case["id"], iteration, total_tokens, t0, f"Critic approved ({verdict.score}/10)")

        # Step E: No-Progress Guardrail
        if verdict.score <= best_score:
            stale_streak += 1
        else:
            best_score = verdict.score
            stale_streak = 0

        last_reason = f"Score {verdict.score}/10: {verdict.critique}"
        if stale_streak >= 2:
            return _result("NO_PROGRESS_EXIT", case["id"], iteration, total_tokens, t0, f"Score plateaued ({last_reason})")

        feedback = f"Critic Score: {verdict.score}/10. Critique: {verdict.critique}. Fix: {verdict.fix_instruction}"

    return _result("MAX_ITER_ABORT", case["id"], max_iterations, total_tokens, t0, f"Budget cap hit ({last_reason})")


def _result(status: str, case_id: str, iterations: int, tokens: int, t0: float, reason: str) -> dict:
    return {
        "architecture": "Phase2_DualCritic_Guarded",
        "case_id": case_id,
        "status": status,
        "iterations": iterations,
        "tokens": tokens,
        "latency_sec": round(time.time() - t0, 2),
        "exit_reason": reason,
    }


def run_phase2():
    all_rows = []
    print("\n--- Running Pattern A: Self-Reflexion Loop ---")
    for case in TEST_CASES:
        res = run_self_reflexion(case)
        all_rows.append(res)
        print(f"[{res['status']}] {res['case_id']} | iter={res['iterations']} | {res['latency_sec']}s | {res['tokens']} tok | {res['exit_reason']}")

    print("\n--- Running Pattern B: Cross-Model Dual-Critic + No-Progress Guardrail ---")
    for case in TEST_CASES:
        res = run_dual_critic_loop(case)
        all_rows.append(res)
        print(f"[{res['status']}] {res['case_id']} | iter={res['iterations']} | {res['latency_sec']}s | {res['tokens']} tok | {res['exit_reason']}")

    out_file = Path(__file__).resolve().parent / "phase2_loops.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nPhase 2 Complete! Saved {len(all_rows)} benchmark runs to {out_file.name}")


if __name__ == "__main__":
    run_phase2()