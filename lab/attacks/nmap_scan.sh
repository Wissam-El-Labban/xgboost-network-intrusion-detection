#!/bin/bash
# 2015-era: TCP SYN port scan of the victim (normal timing template), then a version probe of open ports.
nmap -sS -T3 -p 1-3000 -Pn 172.30.0.10
nmap -sV -T3 -p 22,53,80,443 -Pn 172.30.0.10
