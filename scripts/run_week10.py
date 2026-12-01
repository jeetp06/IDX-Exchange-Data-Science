"""Reproduce Week 10 selection, verification, and retrospective May evaluation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.week10 import run

if __name__ == '__main__':
    run(ROOT)
