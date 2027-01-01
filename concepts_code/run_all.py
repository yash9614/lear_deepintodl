#!/usr/bin/env python3
"""Run the concept scripts one after another and print a pass/fail table.

Usage:  python run_all.py                 run all 21 (about a minute on a laptop CPU)
        python run_all.py 01 05 14        run only the scripts whose number is listed
        python run_all.py --show 03       also print that script's output
        python run_all.py optimizers_and_lr_schedules    run a script by name

Each script is run in a fresh process with the current Python interpreter; the exit code is
non-zero if any script fails or takes longer than the timeout (default 300 s).
"""
import argparse
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("numbers", nargs="*", help="script numbers such as 01 05, or script names (default: all)")
    ap.add_argument("--show", action="store_true", help="print each script's output")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per script")
    args = ap.parse_args()

    scripts = sorted(p for p in HERE.glob("[0-9][0-9]_*.py"))
    if args.numbers:
        wanted = set()
        by_name = {}
        for p in scripts:
            for name in (p.name, p.stem, p.stem[3:]):
                by_name[name] = p.name[:2]
        for n in args.numbers:
            key = n.replace("\\", "/").rsplit("/", 1)[-1]
            wanted.add(by_name.get(key, n.zfill(2)))
        scripts = [p for p in scripts if p.name[:2] in wanted]
    if not scripts:
        sys.exit("no matching scripts")

    failed = []
    for p in scripts:
        start = time.time()
        try:
            r = subprocess.run([sys.executable, str(p)], cwd=HERE, capture_output=True, text=True, timeout=args.timeout)
            ok, out = r.returncode == 0, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e:
            ok, out = False, f"timed out after {args.timeout}s\n{e.stdout or ''}"
        secs = time.time() - start
        print(f"{'PASS' if ok else 'FAIL'}  {p.name:<45} {secs:5.1f}s")
        if args.show or not ok:
            print("\n".join("    " + line for line in out.strip().splitlines()[-25:]))
        if not ok:
            failed.append(p.name)
    print(f"\n{len(scripts) - len(failed)}/{len(scripts)} scripts passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
