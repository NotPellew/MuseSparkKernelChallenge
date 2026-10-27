"""Summarize an r21 lab log: [smb] stream rates, FULL paired deltas, MAIN rates. usage: parse_lab.py <log>"""
import re, sys
txt = open(sys.argv[1]).read()
for line in txt.splitlines():
    if line.startswith("[smb]") or " FULL " in line or " MAIN" in line or line.startswith("[cal]") or line.startswith("[lab]") \
            or line.startswith("[fsk]") or " | eq " in line or "Traceback" in line or "Error" in line:
        print(line[:400])
