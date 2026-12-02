#!/bin/bash
# Modern: HTTPS command-and-control beaconing. Every ~4 s (+/- 50% jitter) the implant-like loop
# opens a new TLS connection, POSTs a small encoded "status" and reads back a small "task".
# Pure traffic generator: it executes nothing it receives.
END=$((SECONDS + 180))
while [ $SECONDS -lt $END ]; do
    body=$(head -c 96 /dev/urandom | base64 -w0)
    curl -sk -o /dev/null -X POST -H "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64)" \
        -H "Content-Type: application/json" -d "{\"id\":\"a1f3\",\"s\":\"$body\"}" \
        https://172.30.0.10/api/v1/update
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", 2 + 4 * r / 32767}')"
done
