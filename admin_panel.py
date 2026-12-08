
"""Admin panel: approve/reject proposed actions, read incidents,
and view device registry.

Standard library only.
Default host: 127.0.0.1

Run:
    python admin_panel.py

Optional:
    python admin_panel.py --port 8765 --token SECRET
"""

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import actions
from actions import jload


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"
RUNTIME_DIR = BASE_DIR / "runtime"


# --------------------------------------------------
# ADMIN PANEL HTML
# --------------------------------------------------

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IoT gateway admin</title><style>
:root{--bg:#f6f7f9;--fg:#1c2330;--card:#fff;--line:#d9dee7;--ac:#1f6feb;--bad:#c62828;--ok:#2e7d32;--warn:#ef6c00}
@media(prefers-color-scheme:dark){:root{--bg:#12161c;--fg:#e6e9ef;--card:#1b212b;--line:#2d3644;--ac:#58a6ff;--bad:#ff6b6b;--ok:#6fcf7f;--warn:#ffb74d}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}main{max-width:1000px;margin:0 auto;padding:16px}
h1{font-size:20px}h2{font-size:16px;margin-top:26px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:8px 0}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.tag{padding:1px 8px;border-radius:10px;border:1px solid var(--line);font-size:12px}
.high{color:var(--bad)}.medium{color:var(--warn)}.low{color:var(--ok)}button{padding:5px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.ok{border-color:var(--ok);color:var(--ok)}button.no{border-color:var(--bad);color:var(--bad)}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left}
.wrap{overflow-x:auto}small{opacity:.75}input{padding:4px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
</style></head><body><main><h1>IoT gateway admin</h1><div id="sum"></div>
<h2>Pending approvals</h2><div id="pending"></div>
<h2>Recent incidents</h2><div class="wrap"><table id="inc"></table></div>
<h2>Device registry</h2><div class="wrap"><table id="dev"></table></div></main>
<script>
let token=sessionStorage.getItem('tok')||'';
const $=id=>document.getElementById(id);
function el(t,txt,cls){const e=document.createElement(t);if(txt!==undefined)e.textContent=txt;if(cls)e.className=cls;return e}
async function decide(id,approve,name){
  const r=await fetch('/api/decide',{method:'POST',headers:{'Content-Type':'application/json','X-Admin-Token':token},body:JSON.stringify({action_id:id,approve:approve,name:name||''})});
  if(r.status==401){token=prompt('Admin token')||'';sessionStorage.setItem('tok',token);return decide(id,approve,name)}
  load()}
function table(t,head,rows){t.replaceChildren();const h=el('tr');head.forEach(x=>h.append(el('th',x)));t.append(h);
  rows.forEach(r=>{const tr=el('tr');r.forEach(c=>tr.append(el('td',String(c))));t.append(tr)})}
async function load(){
  const s=await (await fetch('/api/state')).json();
  const inc={};s.incidents.forEach(i=>inc[i.alert_id]=i);
  $('sum').textContent=`${s.alerts.length} alerts, ${s.incidents.length} incidents, ${s.actions.filter(a=>a.status=='pending').length} pending, ${s.devices.length} devices`;
  const p=$('pending');p.replaceChildren();
  s.actions.filter(a=>a.status=='pending').forEach(a=>{
    const i=inc[a.alert_id]||{};const c=el('div',null,'card');
    const top=el('div',null,'row');top.append(el('b',a.type),el('span',i.severity||'',(i.severity||'')),el('span',a.target_mac,'tag'),el('small',a.alert_id));c.append(top);
    c.append(el('div',i.summary||''));(i.evidence||[]).forEach(e=>c.append(el('small','• '+e)));c.append(el('br'));
    const r=el('div',null,'row');let nm=null;
    if(a.type=='enroll'){nm=el('input');nm.placeholder='device name';r.append(nm)}
    const ok=el('button','Approve','ok');ok.onclick=()=>decide(a.id,true,nm&&nm.value);
    const no=el('button','Reject','no');no.onclick=()=>decide(a.id,false);r.append(ok,no);c.append(r);p.append(c)});
  if(!p.children.length)p.append(el('small','nothing waiting'));
  table($('inc'),['alert','severity','action','status','summary'],s.incidents.slice(-30).reverse().map(i=>[i.alert_id,i.severity,i.proposed_action.type,i.action_status,i.summary]));
  table($('dev'),['name','mac','type','windows','source'],s.devices.map(d=>[d.name,d.mac,d.type,d.n_windows,d.source]));}
load();setInterval(load,5000);
</script></body></html>"""


# --------------------------------------------------
# HTTP HANDLER
# --------------------------------------------------

def make_handler(out_dir, runtime, token):

    out_dir = Path(out_dir)
    runtime = Path(runtime)

    class H(BaseHTTPRequestHandler):

        def _send(self, code, body, ctype="application/json"):

            data = body if isinstance(body, bytes) else body.encode()

            self.send_response(code)
            self.send_header(
                "Content-Type",
                ctype + "; charset=utf-8"
            )
            self.send_header(
                "Content-Length",
                str(len(data))
            )
            self.send_header(
                "X-Content-Type-Options",
                "nosniff"
            )
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):

            if self.path == "/":
                return self._send(
                    200,
                    PAGE,
                    "text/html"
                )

            if self.path == "/api/state":

                registry_path = (
                    out_dir / "models" / "registry.json"
                )

                incidents_path = (
                    runtime / "incidents.jsonl"
                )

                reg = jload(
                    registry_path,
                    {"devices": {}}
                )

                inc = []

                if incidents_path.exists():

                    with incidents_path.open(
                        "r",
                        encoding="utf-8"
                    ) as f:

                        for line in f:

                            if not line.strip():
                                continue

                            try:
                                inc.append(json.loads(line))
                            except json.JSONDecodeError:
                                continue

                devices = [
                    {
                        "name": name,
                        **{
                            k: v
                            for k, v in device.items()
                            if k != "prototype"
                        }
                    }
                    for name, device in reg.get(
                        "devices", {}
                    ).items()
                ]

                state = {
                    "alerts": jload(
                        runtime / "alerts.json",
                        []
                    ),
                    "incidents": inc,
                    "actions": jload(
                        runtime / "actions.json",
                        []
                    ),
                    "devices": devices,
                }

                return self._send(
                    200,
                    json.dumps(state, default=str)
                )

            return self._send(
                404,
                '{"error":"not found"}'
            )

        def do_POST(self):

            if (
                self.path != "/api/decide"
                or self.headers.get(
                    "Content-Type", ""
                ).split(";")[0] != "application/json"
            ):
                return self._send(
                    400,
                    '{"error":"bad request"}'
                )

            if (
                token
                and self.headers.get("X-Admin-Token") != token
            ):
                return self._send(
                    401,
                    '{"error":"token required"}'
                )

            try:

                length = int(
                    self.headers.get("Content-Length", 0)
                )

                if length <= 0 or length > 100_000:
                    raise ValueError("Invalid request size")

                d = json.loads(
                    self.rfile.read(length)
                )

                name = re.sub(
                    r"[^A-Za-z0-9_.\\- ]",
                    "",
                    str(d.get("name", ""))
                )[:40]

                if not isinstance(d.get("approve"), bool):
                    raise ValueError("approve must be boolean")

                rec = actions.decide(
                    str(d["action_id"]),
                    d["approve"],
                    str(runtime),
                    str(out_dir),
                    who="admin",
                    params_update=(
                        {"name": name}
                        if name else None
                    )
                )

            except (
                KeyError,
                ValueError,
                TypeError,
                json.JSONDecodeError
            ):

                return self._send(
                    400,
                    '{"error":"bad request"}'
                )

            return self._send(
                200 if rec else 404,
                json.dumps(
                    rec or {
                        "error": "unknown or already decided"
                    },
                    default=str
                )
            )

        def log_message(self, *args):
            pass

    return H


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR)
    )

    ap.add_argument(
        "--runtime",
        default=str(RUNTIME_DIR)
    )

    ap.add_argument(
        "--host",
        default="127.0.0.1"
    )

    ap.add_argument(
        "--port",
        type=int,
        default=8765
    )

    ap.add_argument(
        "--token",
        default=""
    )

    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    runtime = Path(a.runtime)

    if not out_dir.exists():
        raise FileNotFoundError(
            f"Output directory not found: {out_dir}"
        )

    if not runtime.exists():
        raise FileNotFoundError(
            f"Runtime directory not found: {runtime}"
        )

    print("=" * 50)
    print(" IoT GATEWAY ADMIN PANEL")
    print("=" * 50)

    print(f"Project directory : {BASE_DIR}")
    print(f"Output directory  : {out_dir}")
    print(f"Runtime directory : {runtime}")
    print(f"Admin URL         : http://{a.host}:{a.port}")
    print(
        f"Token             : "
        f"{'Required' if a.token else 'Not set'}"
    )

    print("\nPress CTRL+C to stop the server.")

    server = ThreadingHTTPServer(
        (a.host, a.port),
        make_handler(
            out_dir,
            runtime,
            a.token
        )
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAdmin panel stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
