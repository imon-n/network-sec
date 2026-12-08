"""Tiny fake OpenAI-compatible server used to test the agent's tool-calling loop without a real model.
Per alert: call 1 -> asks for a tool, call 2 -> final JSON answer. Every 3rd alert answers with an INVALID
action type to test the safe rules fallback."""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

STATE = {"alerts": 0}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = req["messages"]
        if not [m for m in msgs if m["role"] == "tool"]:
            STATE["alerts"] += 1
            alert = json.loads(msgs[1]["content"].split("Alert:\n")[1])
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_feature_explanation", "arguments": json.dumps({"alert_id": alert["id"]})}}]}
        else:
            bad = STATE["alerts"] % 3 == 0
            ans = {"severity": "high", "summary": "mock model summary", "evidence": ["tool output seen"],
                   "action": {"type": "delete_everything" if bad else "quarantine", "params": {}}, "rationale": "mock"}
            msg = {"role": "assistant", "content": json.dumps(ans)}
        body = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
