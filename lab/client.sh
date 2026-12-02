#!/bin/bash
# Benign user traffic towards the victim: web pages and downloads (HTTP/HTTPS), successful
# logins, DNS lookups and short SSH sessions. WORKERS parallel loops, random pauses.
V=172.30.0.10
WORKERS=${WORKERS:-4}
NAMES=(www mail intranet wiki git files api docs cdn portal)
SSH="sshpass -p Lab-Throwaway-2026 ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"

worker() {
    while true; do
        case $((RANDOM % 10)) in
            0|1) curl -sk -o /dev/null "https://$V/" ;;
            2)   curl -sk -o /dev/null "https://$V/small.bin" ;;
            3)   curl -sk -o /dev/null "https://$V/big.bin" ;;
            4)   curl -s  -o /dev/null "http://$V/" ;;
            5)   curl -sk -o /dev/null -u labuser:Lab-Throwaway-2026 "https://$V/login" ;;
            6|7) dig +short +tries=1 +time=2 @$V "${NAMES[$((RANDOM % 10))]}.lab.internal" >/dev/null ;;
            8)   $SSH labuser@$V "uptime; ls -la; sleep $((RANDOM % 3))" >/dev/null 2>&1 ;;
            9)   curl -sk -o /dev/null "https://$V/" && curl -sk -o /dev/null "https://$V/small.bin" ;;
        esac
        sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", 0.5 + 3.5 * r / 32767}')"
    done
}
for _ in $(seq "$WORKERS"); do worker & done
wait
