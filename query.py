"""Convenience entry point: python query.py "your question""" 
import sys
from main import main

if __name__ == "__main__":
    raise SystemExit(main(["ask", " ".join(sys.argv[1:])]))
