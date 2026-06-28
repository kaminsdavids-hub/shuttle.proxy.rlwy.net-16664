#!/usr/bin/env python3
"""Light instrumentation for the joint evaluator adapter (hypotheses A/B)."""
import json, os, time, sys
LOG = "/Users/davidkamins/Documents/DavidAlgo/Maniflood/.cursor/debug-f4374f.log"
SESSION = "f4374f"

def log(hyp, msg, data):
    entry = {
        "sessionId": SESSION,
        "id": f"log_{int(time.time()*1000)}_{os.getpid()}",
        "timestamp": int(time.time()*1000),
        "location": f"joint_evaluator_adapter.py:{sys._getframe(1).f_lineno}",
        "message": msg,
        "data": data,
        "runId": "dgx-transfer",
        "hypothesisId": hyp
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")

# Entry log when adapter is imported (proves the new code is present)
log("A", "Adapter module loaded on DGX", {"cwd": os.getcwd(), "python": sys.executable})