# IoT MQTT device identity + behaviour + agent pipeline (rebuilt from raw pcap)

MQTT traffic -> **L1 Identity** (who is it?) -> **L2 Behaviour** (is it normal?) -> **L3 Agent** (what to do?) -> **Admin panel**

Everything was run end-to-end on *synthetic* traffic to test the code (`python run_all.py --synthetic`).
Numbers from synthetic data mean nothing for the thesis: run on your pcaps.

## Quick start (Windows / Linux)
```
pip install -r requirements.txt
# 0) pcap -> packet CSV (needs Wireshark/TShark in PATH)
python 00_export_pcap.py --pcap-dir D:\pcaps --out-dir raw_csv
# everything else
python run_all.py --raw-dir raw_csv --device-map devices.csv --attack-map attack_labels.csv --holdout "NameA,NameB"
# admin panel (approve / reject proposed actions)
python admin_panel.py --out-dir output --runtime runtime
```
`devices.csv`: `mac,name,type` &nbsp; `attack_labels.csv`: `file,attack_type` (file = csv stem = pcap name without extension)

## Model table -> script (SRS IDs from the overview sheet)
| # | Model / method | SRS | Script / file |
|---|---|---|---|
| 1 | MI + SHAP + ablation feature selection | C00 | `02_feature_selection.py` |
| 2 | LightGBM device classifier | C01 | `03_identity.py` |
| 3 | Contrastive encoder (fingerprint) | C02 | `03_identity.py`, `fingerprint.py` |
| 4 | Mahalanobis open-set (+ energy compared) | C02 | `03_identity.py` |
| 5 | Prototype enrollment | C02, C08 | `03_identity.py`, `actions.py` (admin-approved) |
| 6 | MUD (RFC 8520) + signature check | C08 | `mud.py`, `05_mud_verify.py`, `gateway_replay.py` |
| 7 | Autoencoder per device type | C03 | `04_behaviour.py`, `ae_bank.py` |
| 8 | LightGBM attack classifier | C04 | `04_behaviour.py` |
| 9 | Fusion rule (AE OR classifier) | C03, C04 | `04_behaviour.py`, `gateway_replay.py` |
| 10 | SHAP TreeExplainer | C05 | `04_behaviour.py` (gateway uses exact `pred_contrib`) |
| 11 | Local LLM agent with tool calling | C06 | `06_agent.py`, `llm.py`, `agent_tools.py`, `actions.py` |
| 12 | Sentence-embedding retrieval | C06 | `rag.py` (sentence-transformers, TF-IDF fallback) |
| 13 | Frontier-LLM comparison | C06 | `06_agent.py --backend openai --base-url ... --api-key ...` |
| 14 | Prompt-injection guard | C07 | `guard.py` |
| 15 | Distilled student | C11 | `08_distill.py` |
| 16 | Optuna | C10 | `09_tune.py` |
| 17 | McNemar / Wilcoxon / 95% CI | C10 | `10_stats.py` |
| 18-25 | RF, IsoForest, XGB, CatBoost, 1D-CNN/GRU/LSTM, OCSVM, LOF, max-prob, DT, KNN | C09 | `07_baselines.py` (max-prob in `03_identity.py`) |
| 26 | Suricata | C09 | `07b_suricata.py`, `rules/mqtt.rules` |
| 27 | AdaBoost | dropped | not implemented |

## Features in `dataset_windows.csv` (5 s window per device)
General traffic (rate, size, IAT, TCP/UDP ratio, fan-out, ports 80/443/53/1883/8883/123) **plus** the requested
MQTT/TCP features: `mqtt.msgtype` counters (14 types) + entropy, `mqtt.len` stats, payload (`mqtt.msg`) length / uniqueness /
entropy, `mqtt.msgid` unique + repeat ratio, QoS 0/1/2 ratio, `mqtt.dupflag` and retain ratio, `mqtt.hdrflags` variety,
`mqtt.conack.flags` / return-code counts, `tcp.flags` counts and ratios, `tcp.len` and `tcp.time_delta` stats, packet counters.
Not features: IP, MAC, checksums, raw payload text (goes to `payload_samples.csv` for the agent).
`sequences.npy` = first 32 packets per window for the 1D-CNN / GRU / LSTM baselines.

## Things to know before trusting results
* **Attack labels**: from `attack_labels.csv`, else guessed from the file name (the script warns). Real labels needed for C04.
* **Split**: chronological 60/20/20 per capture, boundary windows dropped. Held-out devices (`--holdout`) are never trained on;
  their *val* windows tune the unknown threshold, *test* windows evaluate it. Use >= 2 held-out devices if you can.
* **Port 8883 is TLS**: `mqtt.*` fields are empty there unless traffic is decrypted.
* **Unknown device flow**: needs `--probation-windows` windows (default 24 = 2 min) before an alert; the MUD check runs on them.
* **MUD signature** is RSA-PSS over the file bytes (stand-in for CMS/.p7s). **Enforcement** (nft/iptables) is *simulated*: commands are logged only.
* **Not tested here**: `07b_suricata.py` (Suricata not available), the `openai` agent backend against a real model (tested with
  `tests/mock_llm_server.py` only), sentence-transformers retrieval (TF-IDF fallback tested), Raspberry Pi latency (`latency_ms` is for the machine you run on).
* **Guard** is trained on synthetic strings: retrain on a real injection corpus before reporting numbers.
* `10_stats.py` measures training-subsample / seed variability; it does not replace a second capture day or device.
* Admin panel binds to 127.0.0.1; set `--token` if anyone else can reach the machine.

## Layout
```
00_export_pcap.py  01_make_dataset.py  02_feature_selection.py  03_identity.py  04_behaviour.py  05_mud_verify.py
06_agent.py  07_baselines.py  07b_suricata.py  08_distill.py  09_tune.py  10_stats.py
gateway_replay.py  admin_panel.py  run_all.py
common.py  fingerprint.py  ae_bank.py  mud.py  guard.py  rag.py  llm.py  agent_tools.py  actions.py  model_zoo.py
tools/make_synthetic.py  tests/mock_llm_server.py  rules/mqtt.rules
```
