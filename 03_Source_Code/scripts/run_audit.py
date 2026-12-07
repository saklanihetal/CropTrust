"""Thin wrapper: python scripts/run_audit.py [--datasets ...] [--near-threshold 4] [--workers N]"""
from croptrust.audit.run import main

if __name__ == "__main__":
    main()
