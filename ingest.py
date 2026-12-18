"""Convenience entry point: python ingest.py path/to/report.pdf"""
import sys
from main import main

if __name__ == "__main__":
    raise SystemExit(main(["ingest", *sys.argv[1:]]))
