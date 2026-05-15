#!/usr/bin/env python3

import argparse
from eval_utils import run_eval_from_eval_yaml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_config", required=True)
    ap.add_argument("--device", default=None)  # e.g. "cuda:0" or "cpu"
    args = ap.parse_args()

    written = run_eval_from_eval_yaml(args.eval_config, device=args.device)
    for p in written:
        print(f"[ok] wrote {p}")

if __name__ == "__main__":
    main()
