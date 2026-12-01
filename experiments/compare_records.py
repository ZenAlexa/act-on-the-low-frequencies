"""Compare reproduced outputs with the recorded files.

Equal bytes print `match`. JSON that differs only in floating-point values, each within a relative 1e-12 of the recorded
value, prints `close` with the count of such values: the platform's BLAS and Python's float summation set the last
digits. Any other difference prints `MISMATCH`, and the exit status is 1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def float_differences(produced, recorded) -> int | None:
    """Count the floats that differ within the tolerance; None when anything else differs."""
    if isinstance(produced, float) and isinstance(recorded, float):
        if produced == recorded or (math.isnan(produced) and math.isnan(recorded)):
            return 0
        return 1 if math.isclose(produced, recorded, rel_tol=1e-12, abs_tol=1e-15) else None
    if type(produced) is not type(recorded):
        return None
    if isinstance(produced, dict):
        if produced.keys() != recorded.keys():
            return None
        pairs = [(produced[key], recorded[key]) for key in produced]
    elif isinstance(produced, list):
        if len(produced) != len(recorded):
            return None
        pairs = list(zip(produced, recorded))
    else:
        return 0 if produced == recorded else None
    total = 0
    for pair in pairs:
        count = float_differences(*pair)
        if count is None:
            return None
        total += count
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pairs", nargs="+", metavar="PRODUCED:RECORDED")
    failed = False
    for pair in parser.parse_args().pairs:
        produced, recorded = (Path(part) for part in pair.split(":", 1))
        if produced.read_bytes() == recorded.read_bytes():
            print(f"match     {produced}")
            continue
        count = float_differences(json.loads(produced.read_bytes()), json.loads(recorded.read_bytes()))
        if count:
            print(f"close     {produced} ({count} floats within 1e-12 of {recorded})")
        else:
            print(f"MISMATCH  {produced} vs {recorded}")
            failed = True
    sys.exit(failed)


if __name__ == "__main__":
    main()
