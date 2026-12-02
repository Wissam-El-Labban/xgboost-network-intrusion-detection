#!/bin/bash
# 2015-era: slowloris (slow HTTP headers), 200 connections opened at 20/s, 120 s test.
slowhttptest -H -c 200 -r 20 -i 10 -l 120 -u http://172.30.0.10/ -p 3 -o /tmp/slowloris >/dev/null 2>&1 || true
