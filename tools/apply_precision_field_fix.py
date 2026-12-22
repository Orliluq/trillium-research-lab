#!/usr/bin/env python3
"""Idempotently rename the benchmark's precision label to avoid metrics collision."""
from pathlib import Path

p = Path("run_benchmark.py")
s = p.read_text(encoding="utf-8")
old = '"precision": label,'
new = '"compute_precision": label,'
if new in s:
    print("Already patched: compute_precision is present.")
elif old in s:
    p.write_text(s.replace(old, new, 1), encoding="utf-8")
    print("Patched: precision label renamed to compute_precision.")
else:
    raise SystemExit("Expected field not found; no changes made.")
