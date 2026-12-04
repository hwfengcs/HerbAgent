"""Convenience launcher for HerbAgent Web Studio.

Usage:
    python run_server.py
    python run_server.py --offline
    python run_server.py --host 0.0.0.0 --port 8000 --no-browser
"""
from __future__ import annotations

import sys

from herbagent.cli import main

if __name__ == "__main__":
    main(["serve", *sys.argv[1:]])
