
"""
Step 6 - L3 Agent

Investigates alerts from runtime/alerts.json,
writes incident reports and proposes actions.

Default paths:
    Dataset/output: ThesisData/dataset_output
    Runtime: runtime

Examples:

    python 06_agent.py

    python 06_agent.py --backend rules

    python 06_agent.py --backend openai \
        --base-url http://localhost:11434/v1 \
        --model qwen2.5:7b-instruct

Also trains the prompt-injection guard (guard.joblib)
on the first run.
"""

import argparse
import json
from pathlib import Path

from actions import jload, jsave, propose
from agent_tools import TOOL_SCHEMAS, Toolbox
from guard import Guard, train
from llm import OpenAICompatLLM, llm_incident, rule_incident


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"

RUNTIME_DIR = BASE_DIR / "runtime"


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Step 6 - L3 Incident Investigation Agent"
    )

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
    )

    ap.add_argument(
        "--runtime",
        default=str(RUNTIME_DIR),
    )

    ap.add_argument(
        "--backend",
        choices=["rules", "openai"],
        default="rules",
    )

    ap.add_argument(
        "--base-url",
        default="http://localhost:11434/v1",
    )

    ap.add_argument(
        "--model",
        default="qwen2.5:7b-instruct",
    )

    ap.add_argument(
        "--api-key",
        default="",
    )

    ap.add_argument(
        "--no-guard",
        action="store_true",
    )

    ap.add_argument(
        "--max-alerts",
        type=int,
        default=50,
    )

    ap.add_argument(
        "--retriever-backend",
        choices=["auto", "sbert", "tfidf"],
        default="auto",
    )

    a = ap.parse_args()

    # --------------------------------------------------------
    # DIRECTORIES
    # --------------------------------------------------------

    out = Path(a.out_dir)
    rt = Path(a.runtime)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    rt.mkdir(
        parents=True,
        exist_ok=True,
    )

    (out / "models").mkdir(
        parents=True,
        exist_ok=True,
    )

    if a.max_alerts < 0:

        raise ValueError(
            "--max-alerts cannot be negative."
        )

    print("\n========================================")
    print(" STEP 6 - L3 INCIDENT AGENT")
    print("========================================")

    print(f"Project directory : {BASE_DIR}")
    print(f"Output directory  : {out}")
    print(f"Runtime directory : {rt}")

    # --------------------------------------------------------
    # PROMPT INJECTION GUARD
    # --------------------------------------------------------

    guard = None

    if not a.no_guard:

        print("\n[1/5] Initializing injection guard...")

        gp = out / "models" / "guard.joblib"

        if not gp.exists():

            print("Training prompt-injection guard...")

            metrics = train(gp)

            jsave(
                out / "guard_results.json",
                metrics,
            )

            print(
                "Injection guard trained:",
                {
                    key: round(value, 3)
                    for key, value in metrics.items()
                    if key != "note"
                },
            )

        else:

            print(
                f"Existing guard found: {gp}"
            )

        guard = Guard(gp)

    else:

        print("\n[1/5] Prompt-injection guard disabled.")

    # --------------------------------------------------------
    # INITIALIZE TOOLBOX AND RETRIEVER
    # --------------------------------------------------------

    print("\n[2/5] Initializing agent tools and RAG...")

    tb = Toolbox(
        out,
        rt,
        guard,
        retriever_backend=a.retriever_backend,
    )

    print(
        f"Retrieval backend : {tb.retriever.backend}"
    )

    print(
        f"Agent backend     : {a.backend}"
    )

    print(
        f"Indexed documents : {len(tb.retriever.docs)}"
    )

    # --------------------------------------------------------
    # INITIALIZE LLM
    # --------------------------------------------------------

    print("\n[3/5] Initializing language model...")

    llm = (
        OpenAICompatLLM(
            a.base_url,
            a.model,
            a.api_key,
        )
        if a.backend == "openai"
        else None
    )

    if llm:
        print(f"LLM model: {a.model}")
        print(f"LLM endpoint: {a.base_url}")
    else:
        print("Using deterministic rule-based agent.")

    # --------------------------------------------------------
    # LOAD PREVIOUSLY PROCESSED ALERTS
    # --------------------------------------------------------

    print("\n[4/5] Loading alerts...")

    alerts = jload(
        rt / "alerts.json",
        [],
    )

    if not isinstance(alerts, list):
        raise ValueError(
            "runtime/alerts.json must contain a JSON list."
        )

    incidents_path = rt / "incidents.jsonl"

    done = set()

    if incidents_path.exists():

        with incidents_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                try:

                    incident = json.loads(line)

                    if "alert_id" in incident:
                        done.add(incident["alert_id"])

                except json.JSONDecodeError:

                    print(
                        "Warning: skipping invalid line "
                        "in incidents.jsonl."
                    )

    print(f"Total alerts       : {len(alerts)}")
    print(f"Already processed  : {len(done)}")

    # --------------------------------------------------------
    # INVESTIGATE ALERTS
    # --------------------------------------------------------

    print("\n[5/5] Investigating alerts...")

    n = 0

    for al in alerts:

        if not isinstance(al, dict):
            continue

        alert_id = al.get("id")

        if not alert_id:
            print("Skipping alert without ID.")
            continue

        if alert_id in done:
            continue

        if n >= a.max_alerts:
            break

        backend = a.backend
        note = ""

        print(
            f"\nInvestigating alert: {alert_id}"
        )

        # ----------------------------------------------------
        # LLM OR RULE-BASED INVESTIGATION
        # ----------------------------------------------------

        try:

            if llm:

                data, calls = llm_incident(
                    llm,
                    al,
                    tb,
                    TOOL_SCHEMAS,
                )

            else:

                data, calls = rule_incident(
                    al,
                    tb,
                )

        except Exception as exc:

            # Safe deterministic fallback.
            print(
                f"LLM failed; using rules fallback: {exc}"
            )

            data, calls = rule_incident(
                al,
                tb,
            )

            backend = "rules(fallback)"

            note = f"LLM failed: {exc}"

        # ----------------------------------------------------
        # PREPARE PROPOSED ACTION
        # ----------------------------------------------------

        act = data["action"]

        # Target MAC is fixed by the original alert.
        # Never allow model-generated target changes.
        act["target_mac"] = al.get(
            "device_mac",
            "",
        )

        # ----------------------------------------------------
        # CREATE INCIDENT REPORT
        # ----------------------------------------------------

        inc = {

            "alert_id": alert_id,

            "severity": data["severity"],

            "summary": data["summary"],

            "evidence": data.get(
                "evidence",
                [],
            ),

            "proposed_action": act,

            "rationale": data.get(
                "rationale",
                "",
            ),

            "backend": backend,

            "tool_calls": calls,

            "note": note,
        }

        # ----------------------------------------------------
        # PROPOSE ACTION
        # ----------------------------------------------------

        rec = propose(
            inc,
            rt,
            out,
        )

        inc["action_id"] = rec["id"]

        inc["action_status"] = rec["status"]

        # ----------------------------------------------------
        # SAVE INCIDENT
        # ----------------------------------------------------

        with incidents_path.open(
            "a",
            encoding="utf-8",
        ) as file:

            file.write(
                json.dumps(
                    inc,
                    ensure_ascii=False,
                ) + "\n"
            )

        n += 1

        print(
            f"Incident saved: {alert_id}"
        )

        print(
            f"Action status: {rec['status']}"
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    actions = jload(
        rt / "actions.json",
        [],
    )

    pending = sum(
        1
        for action in actions
        if action.get("status") == "pending"
    )

    print("\n========================================")
    print(" STEP 6 COMPLETED")
    print("========================================")

    print(
        f"Processed alerts : {n}"
    )

    print(
        f"Incident reports : {incidents_path}"
    )

    print(
        f"Pending approvals: {pending}"
    )

    print("========================================")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()