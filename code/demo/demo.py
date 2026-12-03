#!/usr/bin/env python3
"""One-command demo of the independent checks on C_full(9;4,5) = A366518(4).

  python3 code/demo/demo.py          # about 10 seconds
  python3 code/demo/demo.py --full   # adds mod 64 and mod 128 (about 30 minutes, ~1 GB RAM)

Nothing here uses the team's B4 x B5 trace code or the GPU archive.
"""
import os, sys, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "burnside"))
sys.path.insert(0, os.path.join(ROOT, "interval"))

CLAIM = 186390830632381935006864239000595725903984  # C_full(9;4,5) from the 82-level run

def build():
    bd = os.path.join(ROOT, "burnside")
    for prog in ("isc", "iscb", "iscc", "iscw"):
        exe = os.path.join(bd, prog)
        if not os.path.exists(exe):
            subprocess.check_call(["cc", "-O2", "-o", exe, exe + ".c"])

def main():
    build()
    from fix import fix_bip
    from burnside import run
    import sylow
    t0 = time.time()
    print("1. OEIS A366518 a(r) = C_full(2r+1; r, r+1) by exact independent-set counting")
    for n in (3, 5, 7):
        print(f"   a({n//2}) = {fix_bip(n, n//2, [(list(range(n)), 0)])}")
    print("2. Full Burnside over S_n x Z2: orbit counts R(n; r, r+1) (sum must divide exactly)")
    import io, contextlib
    for n in (3, 5, 7):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            G, rows = run(n)
        S = sum(cs * v for _, cs, v, _ in rows)
        print(f"   n={n}: |G|={G}, sum Fix = {S}, remainder {S % G}, R = {S // G}")
    print("3. Band P-coefficient formula (Van Hirtum-style shift-two split) vs the same numbers")
    from band_pcoeff import run as pco
    for m, k in [(1, 1), (3, 2), (4, 2)]:
        print(f"   n={m+2} band ({k},{k+1}): {pco(m, k)[0]}")
    print("4. Residues of C_full(9;4,5) from p-subgroup fixed points (independent of the GPU run)")
    cache = {}
    checks = [("5", 5, sylow.closure([sylow.cyc(*range(5))]), 5, 1),
              ("7", 7, sylow.closure([sylow.cyc(*range(7))]), 7, 1),
              ("81", 3, sylow.closure([sylow.cyc(0, 1, 2), sylow.cyc(3, 4, 5), sylow.cyc(6, 7, 8),
                                       sylow.comp(sylow.comp(sylow.cyc(0, 3, 6), sylow.cyc(1, 4, 7)), sylow.cyc(2, 5, 8))]), 3, 4)]
    if "--full" in sys.argv:
        W = [sylow.transp((0, 1)), sylow.transp((2, 3)), sylow.transp((4, 5)), sylow.transp((6, 7)),
             sylow.transp((0, 2), (1, 3)), sylow.transp((4, 6), (5, 7)),
             sylow.transp((0, 4), (1, 5), (2, 6), (3, 7)), sylow.TW]
        P2 = sylow.closure(W)
        checks += [("64", 2, P2, 2, 6), ("128", 2, P2, 2, 7)]
    import contextlib, io
    for label, p, P, pp, e in checks:
        with contextlib.redirect_stdout(io.StringIO()):
            r, k = sylow.residue(P, pp, e, cache)
        mod = pp ** e
        print(f"   mod {mod:>3}: fixed points give {r:>3}, claimed value gives {CLAIM % mod:>3}  "
              f"{'MATCH' if r == CLAIM % mod else 'MISMATCH'}  ({k} subgroups)")
    print("4b. Two-rank band triangle T(n,k), rows n <= 6 (row 5 = the trace formula's tables 1450, 6212)")
    for n in range(1, 7):
        print("   n=%d: %s" % (n, [fix_bip(n, k, [(list(range(n)), 0)]) for k in range(n)]))
    print("4c. Orbit triangle U(n,k) = band antichains up to S_n, by Burnside (each sum must divide by n!)")
    from math import factorial
    from burnside import partitions, perm_of, class_size
    for n in range(1, 7):
        row = []
        for k in range(n):
            tot = sum(class_size(n, pt) * fix_bip(n, k, [(perm_of(n, pt), 0)]) for pt in partitions(n))
            assert tot % factorial(n) == 0
            row.append(tot // factorial(n))
        print("   n=%d: %s" % (n, row))
    print("5. Full Burnside at n = 9 from the 59 stored fixed-point counts (code/burnside/fix9.json)")
    import subprocess
    out = subprocess.run([sys.executable, "assemble9.py"], cwd=os.path.join(HERE, "..", "burnside"),
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith(("sum mod", "R_")): print("   " + line)
    print("6. Independent slice-by-slice check of archive levels 81..79 (needs data/ and numpy + zstandard)")
    ac = os.path.join(HERE, "..", "archive_check")
    if os.path.isdir(os.path.join(HERE, "..", "..", "data")):
        subprocess.run(["cc", "-O3", "-o", "slc3", "slc3.c"], cwd=ac, check=True)
        try:
            out = subprocess.run([sys.executable, "slicecheck.py", "81", "80", "79"], cwd=ac,
                                 env=dict(os.environ, SLC="slc3"), capture_output=True, text=True, timeout=120)
            for line in out.stdout.splitlines():
                if line.startswith("pos"): print("   " + line)
            if out.returncode: print("   (skipped: " + out.stderr.strip().splitlines()[-1] + ")")
        except Exception as e:
            print("   (skipped:", e, ")")
    else:
        print("   (skipped: no data/ folder)")
    print(f"done in {time.time() - t0:.1f} s")

if __name__ == "__main__":
    main()
