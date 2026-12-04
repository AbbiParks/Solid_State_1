"""
flatten_tex.py -- build the single, self-contained LaTeX report.

Reads report_src.tex and inlines (1) every \\tabinput{results/...} fragment written by
the programs and (2) every \\lstinputlisting{*.py} as a lstlisting environment, so the
output .tex needs only the PNG figures in results/ to compile.
"""
import re
import sys

src = open("report_src.tex", encoding="utf8").read()


def tab(m):
    return open(m.group(1) + ".tex", encoding="utf8").read().rstrip("\n")


def lst(m):
    code = open(m.group(1), encoding="utf8").read().rstrip("\n")
    return "\\begin{lstlisting}\n" + code + "\n\\end{lstlisting}"


out = re.sub(r"\\tabinput\{(results/[A-Za-z0-9_]+)\}", tab, src)
out = re.sub(r"\\lstinputlisting\{([A-Za-z0-9_]+\.py)\}", lst, out)
# \tabinput definition is no longer needed once everything is inlined
out = out.replace("\\makeatletter\n\\newcommand\\tabinput[1]{\\@@input #1 }% primitive input: safe inside tabular\n\\makeatother\n", "")
target = sys.argv[1] if len(sys.argv) > 1 else "PHYS537_Ch6_Homework_Solutions.tex"
open(target, "w", encoding="utf8").write(out)
print("wrote", target, "(", len(out.splitlines()), "lines )")
