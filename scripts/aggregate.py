"""Print the mean ± std table of an experiment (one row per run name), and optionally save it.

    python scripts/aggregate.py part2/example_linear
    python scripts/aggregate.py part2/example_linear --save   # also writes summary.md next to the JSONs
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # so we can import from src/

from results import RESULTS_DIR, summary_table

experiment = sys.argv[1]
table = summary_table(experiment)
print(table)
if "--save" in sys.argv:
    path = RESULTS_DIR / experiment / "summary.md"
    path.write_text(table + "\n", encoding="utf-8")   # utf-8 so "±" survives on Windows
    print(f"saved {path}")
