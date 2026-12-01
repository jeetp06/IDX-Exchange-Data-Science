"""Command-line entry point for the frozen Week 10 estimator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prediction import main

if __name__ == '__main__':
    main(ROOT)
