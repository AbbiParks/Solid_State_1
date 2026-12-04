"""
run_all.py -- reproduce every number, table and figure in the Chapter 4 report.

    python3 run_all.py            # then: pdflatex report.tex (twice)

Runs Problems 1-3, confirms that every PNG carries 600-DPI metadata, and writes
results/checks.tex.  A failed check raises AssertionError, so a clean exit means
every validation test passed.
"""

import glob
import os

from PIL import Image  # bundled with Matplotlib; used only to read PNG metadata

import problem1
import problem2
import problem3
from common import CHECKS, OUT, check, write_checks_table


def main():
    problem1.run()
    problem2.run()
    problem3.run()
    print("Figure metadata")
    for path in sorted(glob.glob(os.path.join(OUT, "*.png"))):
        dpi = Image.open(path).info.get("dpi", (0, 0))
        name = os.path.basename(path).replace("_", r"\_")
        check("All", rf"\texttt{{{name}}} DPI $=600$", max(abs(dpi[0] - 600), abs(dpi[1] - 600)), 0.01)
    write_checks_table()
    print(f"\n{sum(c[-1] for c in CHECKS)}/{len(CHECKS)} checks passed")


if __name__ == "__main__":
    main()
