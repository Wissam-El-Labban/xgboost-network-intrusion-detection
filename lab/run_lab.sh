#!/bin/bash
# Orchestrate the full lab capture. Brings up victim + client (benign traffic), captures a
# normal-only baseline, then runs each attack scenario in its own time window, each to its own
# pcap. Capture is host-side on the bridge br-idslab, so no privileged capture container is needed.
#
# Usage:  sudo lab/run_lab.sh          (needs root for tcpdump on the bridge and for docker)
#   BASELINE=600 SETTLE=60 env-overridable durations (seconds).
set -euo pipefail
cd "$(dirname "$0")"

DC="docker compose"
IFACE=br-idslab
ATTACKER=172.30.0.30
PCAPS=pcaps
WINDOWS=windows.jsonl
BASELINE=${BASELINE:-600}
SETTLE=${SETTLE:-45}
GAP=${GAP:-15}

mkdir -p "$PCAPS"
: > "$WINDOWS"

now() { date -u +%s.%N; }

# Record a scenario's time window and attacker IP as one JSON line for exact labelling later.
mark() { # name era start end
    printf '{"scenario":"%s","era":"%s","start":%s,"end":%s,"src_ip":"%s"}\n' \
        "$1" "$2" "$3" "$4" "$ATTACKER" >> "$WINDOWS"
}

capture_start() { # pcapfile  -> echoes tcpdump pid
    # stdout must go to /dev/null, not inherit the $(...) pipe: otherwise the command
    # substitution blocks until tcpdump exits instead of returning its pid.
    tcpdump -i "$IFACE" -w "$PCAPS/$1" -s 0 -n not arp >/dev/null 2>&1 &
    local pid=$!
    sleep 2   # let tcpdump attach before traffic starts
    echo "$pid"
}
capture_stop() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; }

run_window() { # name era script pcap
    local name=$1 era=$2 script=$3 pcap=$4
    echo ">> scenario $name ($era)"
    local pid; pid=$(capture_start "$pcap")
    local start; start=$(now)
    $DC exec -T attacker bash "/attacks/$script"
    local end; end=$(now)
    capture_stop "$pid"
    mark "$name" "$era" "$start" "$end"
    sleep "$GAP"
}

echo "== building and starting victim + client =="
$DC up -d --build victim client attacker
echo "waiting ${SETTLE}s for services and benign traffic to settle..."
sleep "$SETTLE"

echo "== isolation checks from the attacker container (all must FAIL) =="
$DC exec -T attacker bash -c '
    for t in "https://1.1.1.1" "http://169.254.169.254/latest/meta-data/"; do
        if curl -m 5 -sk -o /dev/null "$t"; then echo "LEAK: reached $t"; exit 1; fi
    done
    ping -c1 -W2 8.8.8.8 >/dev/null 2>&1 && { echo "LEAK: pinged 8.8.8.8"; exit 1; }
    echo "isolation OK: no route to internet or metadata"'

echo "== normal-only baseline (${BASELINE}s) =="
pid=$(capture_start "normal_baseline.pcap")
s=$(now); sleep "$BASELINE"; e=$(now)
capture_stop "$pid"
mark "normal_baseline" "normal" "$s" "$e"

echo "== 2015-era scenarios =="
run_window nmap_scan      era2015 nmap_scan.sh      nmap_scan.pcap
run_window syn_flood      era2015 syn_flood.sh      syn_flood.pcap
run_window ssh_bruteforce era2015 ssh_bruteforce.sh ssh_bruteforce.pcap
run_window slowloris      era2015 slowloris.sh      slowloris.pcap

echo "== modern scenarios =="
run_window c2_beacon      modern  c2_beacon.sh      c2_beacon.pcap
run_window dns_tunnel     modern  dns_tunnel.sh     dns_tunnel.pcap
run_window cred_stuffing  modern  cred_stuffing.sh  cred_stuffing.pcap

echo "== tearing down =="
$DC down
echo "done. pcaps in $PCAPS/, windows in $WINDOWS"
ls -la "$PCAPS"
