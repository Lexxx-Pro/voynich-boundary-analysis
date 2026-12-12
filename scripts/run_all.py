#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py — End-to-end verification runner for voynich-boundary-analysis.
Executes all analysis scripts in sequence and verifies zero exit codes.
"""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')

REQUIRED = [
    'ZL3b-n.txt', 'RF1b-e.txt', 'naibbe_tables.csv', 'nathist_cipher.txt',
    'caesar_bg.txt', 'italian_dante.txt', 'welsh_cartrefi.txt',
    'sanskrit_mbh.txt', 'hebrew_corpus.txt'
]

SCRIPTS = [
    'zl_parse.py',
    'zl_label_class_strict.py',
    'parisel_benchmark.py',
    'build_singulion_map.py',
    'stage11_stress_and_singulion.py',
    'stage11_deep_check.py',
    'stage11_minimal_pairs.py',
    'stage12_sandhi_and_stateful.py',
    'stage13_hidden_states_svd.py',
    'stage14_line_reset_and_2layer.py',
]

def main():
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(DATA, f))]
    if missing:
        print("ERROR: Missing required files in data/ (see data/README.md):", missing)
        sys.exit(1)

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    t0 = time.time()
    for sc in SCRIPTS:
        path = os.path.join(HERE, sc)
        ts = time.time()
        print(f"==> Running {sc} ...", flush=True)
        res = subprocess.run([sys.executable, path], cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
        dt = time.time() - ts
        if res.returncode != 0:
            print(f"FAILED {sc} (exit {res.returncode}) in {dt:.1f}s")
            print(res.stderr)
            sys.exit(res.returncode)
        print(f"    OK ({dt:.1f}s, {len(res.stdout.splitlines())} lines)")
    print(f"\nALL {len(SCRIPTS)} SCRIPTS PASSED in {time.time() - t0:.1f}s.")

if __name__ == '__main__':
    main()
