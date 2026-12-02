#!/bin/bash
# Victim: sshd, nginx (HTTP + HTTPS) and dnsmasq answering for the lab zones.
/usr/sbin/sshd
nginx
exec dnsmasq --keep-in-foreground --no-resolv --no-hosts --log-facility=- \
    --address=/lab.internal/172.30.0.10 --address=/exfil.lab/172.30.0.10
