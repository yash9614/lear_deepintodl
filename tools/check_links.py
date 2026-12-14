#!/usr/bin/env python3
"""Check relative Markdown links and #anchors across the repo.

Usage:  python tools/check_links.py            (all tracked .md files)
        python tools/check_links.py docs/DL_MATH.md ...

Anchors follow GitHub's rule: lowercase, drop characters outside [\\w -], spaces -> '-',
and repeated headings get -1, -2, ... suffixes. Code fences are ignored. External (http) links
are not fetched. Exit code 1 if anything is broken.
"""
import os
import re
import subprocess
import sys
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
FENCE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")


def strip_code(text):
    return INLINE_CODE.sub("", FENCE.sub("", text))


def slug(heading):
    h = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return h.replace(" ", "-")


_anchor_cache = {}


def anchors(path):
    if path not in _anchor_cache:
        seen, out = {}, set()
        with open(path, encoding="utf-8") as fh:
            body = FENCE.sub("", fh.read())
        for h in re.findall(r"^#{1,6} (.*?)\s*$", body, flags=re.M):
            h = re.sub(r"<[^>]+>", "", h)           # drop inline HTML
            h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h)  # [text](url) -> text
            h = h.replace("`", "").replace("*", "")
            s = slug(h)
            k = seen.get(s, 0)
            out.add(s if k == 0 else f"{s}-{k}")
            seen[s] = k + 1
        _anchor_cache[path] = out
    return _anchor_cache[path]


def tracked_markdown():
    names = subprocess.check_output(["git", "ls-files", "*.md"], text=True).splitlines()
    return [n for n in names if os.path.exists(n)]


def main(argv):
    files = argv or tracked_markdown()
    bad = checked = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            text = strip_code(fh.read())
        for m in re.finditer(r"\]\(<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\)", text):
            link = m.group(1)
            if re.match(r"^(https?:|mailto:)", link):
                continue
            path, _, anchor = link.partition("#")
            target = f if path == "" else os.path.normpath(os.path.join(os.path.dirname(f), urllib.parse.unquote(path)))
            checked += 1
            if not os.path.exists(target):
                print(f"BROKEN LINK  {f}: {link}")
                bad += 1
            elif anchor and target.endswith(".md") and urllib.parse.unquote(anchor) not in anchors(target):
                print(f"BROKEN ANCHOR {f}: {link}")
                bad += 1
    print(f"links checked: {checked} | broken: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
