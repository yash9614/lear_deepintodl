#!/usr/bin/env python3
"""Sanity-check the LaTeX math in Markdown for GitHub rendering.

GitHub renders $...$ and $$...$$ only. This script flags, outside code blocks and inline code:
  * \\( ... \\) and \\[ ... \\] delimiters (GitHub does not render them),
  * an odd number of $$ fences or of inline $ in a paragraph,
  * unbalanced { } inside a formula,
  * \\begin{x} without a matching \\end{x},
  * macros GitHub's MathJax does not support (\\newcommand, \\mathbbm, \\bm, \\boldsymbol is fine).
It is a lint, not a renderer: it catches the mistakes that make a whole paragraph show raw TeX.

Usage:  python tools/check_math.py            (README, ROADMAP, docs/, concepts_code/, Krish notes)
        python tools/check_math.py docs/DL_MATH.md
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
FENCE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
BAD_MACROS = ["\\newcommand", "\\mathbbm", "\\bm{", "\\usepackage", "\\def\\"]


def formulas(text):
    """Yield (kind, body) for display and inline math; text must be code-free."""
    for m in re.finditer(r"\$\$(.+?)\$\$", text, re.S):
        yield "display", m.group(1)
    rest = re.sub(r"\$\$.+?\$\$", "", text, flags=re.S)
    rest = rest.replace("\\$", "")
    for m in re.finditer(r"\$([^$\n]+?)\$", rest):
        yield "inline", m.group(1)


def balanced(s):
    depth = 0
    s = s.replace("\\{", "").replace("\\}", "")
    for ch in s:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            return False
    return depth == 0


def check(path):
    problems = []
    with open(path, encoding="utf-8") as fh:
        text = INLINE_CODE.sub("", FENCE.sub("", fh.read()))
    if re.search(r"\\\(|\\\)|\\\[|\\\]", re.sub(r"\$\$.+?\$\$|\$[^$\n]+\$", "", text, flags=re.S)):
        # \[ and \] also appear in plain-text regexes; only flag \( \) \[ \] that wrap math
        for m in re.finditer(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", text, re.S):
            problems.append("unsupported \\( \\) / \\[ \\] delimiter: " + m.group(0)[:60].replace("\n", " "))
    if text.count("$$") % 2:
        problems.append("odd number of $$ fences")
    for para in re.split(r"\n\s*\n", text):
        stripped = re.sub(r"\$\$.+?\$\$", "", para, flags=re.S).replace("\\$", "")
        if stripped.count("$") % 2:
            problems.append("odd number of inline $ in paragraph: " + para.strip()[:70].replace("\n", " "))
    for kind, body in formulas(text):
        if not balanced(body):
            problems.append(f"unbalanced braces in {kind} math: {body.strip()[:70]}")
        for env in re.findall(r"\\begin\{(\w+\*?)\}", body):
            if f"\\end{{{env}}}" not in body:
                problems.append(f"\\begin{{{env}}} without \\end: {body.strip()[:50]}")
        for bad in BAD_MACROS:
            if bad in body:
                problems.append(f"unsupported macro {bad}: {body.strip()[:50]}")
    return problems


def main(argv):
    if argv:
        files = argv
    else:
        names = subprocess.check_output(["git", "ls-files", "*.md"], text=True).splitlines()
        files = [n for n in names if os.path.exists(n) and (n.startswith(("docs/", "concepts_code/", "Krish_Naik_Bootcamp_DL/")) or n in ("README.md", "ROADMAP.md", "CHANGELOG.md", "CONTRIBUTING.md"))]
    total = 0
    n_math = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            t = INLINE_CODE.sub("", FENCE.sub("", fh.read()))
        n_math += sum(1 for _ in formulas(t))
        for p in check(f):
            print(f"{f}: {p}")
            total += 1
    print(f"files: {len(files)} | formulas scanned: {n_math} | problems: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
