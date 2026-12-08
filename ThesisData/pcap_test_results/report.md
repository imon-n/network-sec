# PCAP test: attacksplug.pcap

2169 packets (0 MQTT), 12 windows of 5s, 2 device(s).

| Device MAC | Registry name | Windows | Status | L2 alert rate | Labels |
|---|---|---:|---|---:|---|
| 3e:f8:62:d4:99:eb | (not in registry) | 6 | {'unknown_device': 6} | 0% | {} |
| 40:4c:ca:f7:d5:48 | (not in registry) | 6 | {'unknown_device': 6} | 0% | {} |

## Timeline
. = normal, X = attack classifier, a = autoencoder-only anomaly, U = unknown device

3e:f8:62:d4:99:eb  UUUUUU
40:4c:ca:f7:d5:48  UUUUUU

## Alerts
2

## Ground truth checks
{}

A raw PCAP does not contain ground-truth labels. Detection rate / false-alarm rate is meaningful only when the supplied label is correct.