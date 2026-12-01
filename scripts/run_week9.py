"""Tune gradient boosters on chronological training folds and compare on April."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.week9 import run

if __name__ == '__main__':
    run(ROOT)
