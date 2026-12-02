"""Turn the lab pcaps into UNSW-NB15-style flow records (the PORTABLE feature subset).

A flow is a bidirectional 5-tuple (proto, {srcip,sport}, {dstip,dsport}); the first packet seen
fixes the source direction. Flows end on a 60 s idle gap or a 120 s active cap (UNSW-like), and a
TCP FIN/RST also closes one. For every flow we compute only the features a pcap can honestly give
and that also exist in UNSW-NB15, with units checked against the dataset in src/common.py:

  dur       seconds (last - first packet)
  sbytes    source->dest IP-layer bytes        dbytes  dest->source IP-layer bytes
  Spkts     source->dest packet count          Dpkts   dest->source packet count
  smeansz   sbytes / Spkts (bytes/packet)      dmeansz dbytes / Dpkts
  Sload     source bits per second (sbytes*8/dur)   Dload  dest bits per second
  Sintpkt   mean source inter-packet gap (ms)  Dintpkt mean dest inter-packet gap (ms)
  tcprtt    synack + ackdat (s)   synack  SYN->SYNACK (s)   ackdat  SYNACK->ACK (s)
  is_sm_ips_ports  1 if srcip==dstip and sport==dsport

  proto    tcp / udp / <name> (lowercase)
  service  from the server (lower) port: 80->http 443->ssl 53->dns 22->ssh 21->ftp 25->smtp else '-'
  state    FIN (TCP, saw a FIN), RST (saw a RST), CON (TCP established or UDP 2-way),
           REQ (TCP SYN, no reply / UDP one-way with request), INT (single packet)

Labels come from windows.jsonl: a flow whose source OR dest is the attacker IP and whose start time
falls inside an attack window gets that scenario/era/attack_cat; everything else is Normal.

Usage:  python lab/extract_flows.py           (reads lab/pcaps/*.pcap, lab/windows.jsonl)
Output: lab/flows.parquet
"""
import argparse
import json
import math
import socket
from collections import Counter, defaultdict
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "lab"
IDLE_TIMEOUT = 60.0
ACTIVE_TIMEOUT = 120.0
SERVICES = {80: "http", 443: "ssl", 53: "dns", 22: "ssh", 21: "ftp", 25: "smtp"}

# scenario -> UNSW attack_cat (closest family; used only for grouping, not for scoring thresholds)
ATTACK_CAT = {"nmap_scan": "Reconnaissance", "syn_flood": "DoS", "ssh_bruteforce": "Exploits",
              "slowloris": "DoS", "c2_beacon": "Backdoor", "dns_tunnel": "Exfiltration",
              "cred_stuffing": "Exploits"}


def ip_str(b):
    return socket.inet_ntoa(b)


def shannon_entropy(s):
    """Shannon entropy (bits/char) of a string — high for encoded/tunnelled DNS names."""
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


class Flow:
    __slots__ = ("proto", "sip", "sp", "dip", "dp", "first", "last",
                 "spkts", "dpkts", "sbytes", "dbytes", "s_times", "d_times",
                 "saw_fin", "saw_rst", "syn_t", "synack_t", "ack_t", "established",
                 "s_sizes", "dns_names")

    def __init__(self, proto, sip, sp, dip, dp, t):
        self.proto, self.sip, self.sp, self.dip, self.dp = proto, sip, sp, dip, dp
        self.first = self.last = t
        self.spkts = self.dpkts = self.sbytes = self.dbytes = 0
        self.s_times, self.d_times = [], []
        self.saw_fin = self.saw_rst = self.established = False
        self.syn_t = self.synack_t = self.ack_t = None
        self.s_sizes = []        # source-side per-packet IP sizes (enriched only)
        self.dns_names = []      # query names seen in this flow (enriched only)

    def add(self, t, fwd, iplen, tcp, store_size=False):
        self.last = t
        if fwd:
            self.spkts += 1; self.sbytes += iplen; self.s_times.append(t)
            if store_size:
                self.s_sizes.append(iplen)
        else:
            self.dpkts += 1; self.dbytes += iplen; self.d_times.append(t)
        if tcp is not None:
            f = tcp.flags
            syn, ack, fin, rst = f & dpkt.tcp.TH_SYN, f & dpkt.tcp.TH_ACK, f & dpkt.tcp.TH_FIN, f & dpkt.tcp.TH_RST
            if fin: self.saw_fin = True
            if rst: self.saw_rst = True
            if syn and not ack and fwd and self.syn_t is None:
                self.syn_t = t
            elif syn and ack and not fwd and self.synack_t is None:
                self.synack_t = t
            elif ack and not syn and fwd and self.synack_t is not None and self.ack_t is None:
                self.ack_t = t
                self.established = True

    def state(self):
        if self.proto == "tcp":
            if self.saw_rst: return "RST"
            if self.saw_fin: return "FIN"
            if self.established: return "CON"
            if self.spkts + self.dpkts <= 1: return "INT"
            return "REQ"
        # udp / other
        if self.spkts + self.dpkts <= 1: return "INT"
        return "CON" if self.dpkts > 0 else "REQ"

    def service(self):
        # the server port is the lower of the two (well-known services sit on low ports)
        return SERVICES.get(min(self.sp, self.dp), "-")

    def record(self, enriched=False):
        dur = max(self.last - self.first, 0.0)
        synack = (self.synack_t - self.syn_t) if (self.syn_t and self.synack_t) else 0.0
        ackdat = (self.ack_t - self.synack_t) if (self.synack_t and self.ack_t) else 0.0
        synack = max(synack, 0.0); ackdat = max(ackdat, 0.0)

        def intpkt(times):  # mean inter-arrival in ms
            return float(np.mean(np.diff(sorted(times))) * 1000.0) if len(times) > 1 else 0.0
        rec = {
            "proto": self.proto, "service": self.service(), "state": self.state(),
            "dur": dur,
            "sbytes": float(self.sbytes), "dbytes": float(self.dbytes),
            "Spkts": float(self.spkts), "Dpkts": float(self.dpkts),
            "Sload": (self.sbytes * 8.0 / dur) if dur > 0 else 0.0,
            "Dload": (self.dbytes * 8.0 / dur) if dur > 0 else 0.0,
            "smeansz": (self.sbytes / self.spkts) if self.spkts else 0.0,
            "dmeansz": (self.dbytes / self.dpkts) if self.dpkts else 0.0,
            "Sintpkt": intpkt(self.s_times), "Dintpkt": intpkt(self.d_times),
            "tcprtt": synack + ackdat, "synack": synack, "ackdat": ackdat,
            "is_sm_ips_ports": float(self.sip == self.dip and self.sp == self.dp),
            "_sip": self.sip, "_dip": self.dip, "_first": self.first,
        }
        if enriched:
            s = np.array(self.s_sizes, dtype="float64")
            names = self.dns_names
            ents = [shannon_entropy(n) for n in names]
            lens = [len(n) for n in names]
            rec.update({
                # per-flow source-payload-size dispersion (uniform small payloads = beacon/stuffing)
                "src_sz_cv": float(s.std() / s.mean()) if s.size > 1 and s.mean() > 0 else 0.0,
                # per-flow DNS-name signals (encoded tunnelling -> long, high-entropy names)
                "dns_qname_entropy": float(np.mean(ents)) if ents else 0.0,
                "dns_qname_len": float(np.mean(lens)) if lens else 0.0,
                "dns_qcount": float(len(names)),
                "_server_port": min(self.sp, self.dp),
            })
        return rec


def flow_key(proto, a_ip, a_p, b_ip, b_p):
    """Direction-independent key; returns (key, forward?) where forward is a->b order as stored."""
    if (a_ip, a_p) <= (b_ip, b_p):
        return (proto, a_ip, a_p, b_ip, b_p), True
    return (proto, b_ip, b_p, a_ip, a_p), False


def extract_pcap(path, enriched=False):
    flows = {}        # key -> Flow (currently open)
    done = []
    with open(path, "rb") as fh:
        for ts, buf in dpkt.pcap.Reader(fh):
            try:
                eth = dpkt.ethernet.Ethernet(buf)
            except Exception:
                continue
            ip = eth.data
            if not isinstance(ip, dpkt.ip.IP):
                continue
            iplen = ip.len
            p = ip.data
            if isinstance(p, dpkt.tcp.TCP):
                proto, sp, dp, tcp = "tcp", p.sport, p.dport, p
            elif isinstance(p, dpkt.udp.UDP):
                proto, sp, dp, tcp = "udp", p.sport, p.dport, None
            else:
                proto, sp, dp, tcp = {1: "icmp"}.get(ip.p, str(ip.p)), 0, 0, None
            sip, dip = ip_str(ip.src), ip_str(ip.dst)
            key, fwd = flow_key(proto, sip, sp, dip, dp)

            fl = flows.get(key)
            if fl is not None and (ts - fl.last > IDLE_TIMEOUT or ts - fl.first > ACTIVE_TIMEOUT):
                done.append(fl); fl = None
            if fl is None:
                # orient the flow so its source is the (a) side of the key
                _, a_ip, a_p, b_ip, b_p = key
                fl = Flow(proto, a_ip, a_p, b_ip, b_p, ts)
                flows[key] = fl
                fwd = (sip, sp) == (a_ip, a_p)
            fl.add(ts, fwd, iplen, tcp, store_size=enriched)
            if enriched and proto == "udp" and (sp == 53 or dp == 53) and fwd:
                try:
                    dns = dpkt.dns.DNS(p.data)
                    for q in dns.qd:
                        name = q.name.decode() if isinstance(q.name, bytes) else q.name
                        fl.dns_names.append(name)
                except Exception:
                    pass
            if proto == "tcp" and (fl.saw_rst or fl.saw_fin) and ts - fl.first > 0.001:
                # close shortly after teardown so late ACKs still count
                pass
    done.extend(flows.values())
    return [f.record(enriched) for f in done]


def label(df, windows):
    df["scenario"], df["era"], df["attack_cat"], df["label"] = "Normal", "normal", "Normal", 0
    for w in windows:
        if w["scenario"] in ("normal_baseline",):
            continue
        hit = ((df["_sip"] == w["src_ip"]) | (df["_dip"] == w["src_ip"])) & \
              (df["_first"] >= w["start"]) & (df["_first"] <= w["end"])
        df.loc[hit, ["scenario", "era", "label"]] = [w["scenario"], w["era"], 1]
        df.loc[hit, "attack_cat"] = ATTACK_CAT.get(w["scenario"], "Generic")
    # a baseline flow is explicitly normal; tag which capture each flow came from already set via source pcap
    return df


def add_group_features(df):
    """Cross-flow aggregates per (pcap, proto, host-pair, server-port): beacon regularity and
    request-size uniformity. A clockwork C2 beacon has many connections with a low gap CV; a
    DNS tunnel has a very high connection count to port 53. Computed within a pcap so windows
    don't bleed together."""
    pair = df[["_sip", "_dip"]].min(axis=1) + "|" + df[["_sip", "_dip"]].max(axis=1)
    gkey = df["_pcap"] + "|" + df["proto"] + "|" + pair + "|" + df["_server_port"].astype(int).astype(str)
    df["grp_conn_count"] = 0.0
    df["grp_gap_cv"] = 0.0
    df["grp_gap_mean"] = 0.0
    df["grp_sbytes_cv"] = 0.0
    for _, idx in df.groupby(gkey).groups.items():
        sub = df.loc[idx]
        n = len(sub)
        starts = np.sort(sub["_first"].to_numpy())
        gaps = np.diff(starts)
        gap_cv = float(gaps.std() / gaps.mean()) if gaps.size >= 2 and gaps.mean() > 0 else 0.0
        gap_mean = float(gaps.mean()) if gaps.size >= 1 else 0.0
        sb = sub["sbytes"].to_numpy()
        sb_cv = float(sb.std() / sb.mean()) if n >= 2 and sb.mean() > 0 else 0.0
        df.loc[idx, "grp_conn_count"] = float(n)
        df.loc[idx, "grp_gap_cv"] = gap_cv
        df.loc[idx, "grp_gap_mean"] = gap_mean
        df.loc[idx, "grp_sbytes_cv"] = sb_cv
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enriched", action="store_true",
                    help="also compute beacon-timing/DNS-entropy features -> lab/flows_enriched.parquet")
    args = ap.parse_args()
    windows = [json.loads(l) for l in (LAB / "windows.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for pcap in sorted((LAB / "pcaps").glob("*.pcap")):
        name = pcap.stem
        recs = extract_pcap(pcap, enriched=args.enriched)
        for r in recs:
            r["_pcap"] = name
        rows.extend(recs)
        print(f"{name}: {len(recs)} flows")
    df = pd.DataFrame(rows)
    df = label(df, windows)
    # flows from the normal_baseline pcap are the calibration set
    df["is_baseline"] = df["_pcap"] == "normal_baseline"
    if args.enriched:
        df = add_group_features(df)
        df = df.drop(columns=["_sip", "_dip", "_first", "_server_port"])
        out = LAB / "flows_enriched.parquet"
    else:
        df = df.drop(columns=["_sip", "_dip", "_first"])
        out = LAB / "flows.parquet"
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}  ({len(df)} flows, {df.shape[1]} columns)")
    print(df.groupby(["_pcap", "era", "label"]).size())
    return df


if __name__ == "__main__":
    main()
