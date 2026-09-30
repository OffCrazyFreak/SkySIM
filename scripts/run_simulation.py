"""Run every experiment and write results/results.json (about 80 s on a six-core laptop)."""

import json
import time
from pathlib import Path

from skysim.experiments import run_all

RESULTS = Path(__file__).resolve().parent.parent / "results" / "results.json"


def main():
    start = time.time()
    results = run_all()

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    print(f"Wrote {RESULTS} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
