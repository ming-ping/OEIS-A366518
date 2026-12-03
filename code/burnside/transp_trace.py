"""Fix of a single transposition, put on A: pi = (01) x id_B, up-set view.  Fibres {0}={1},
{0,2}={1,2} (v2 = u1), {0,3}={1,3} (v1 = u2), {0,2,3}={1,2,3}; the a- and b-sums factorise:
  Fix = sum_{x,y} w_x w_y sum_{u1,u2} P_xy(u1,u2) Q_xy(u1,u2),
  P = sum_a L_x(a&u1&u2) U_y(a|u1) U_y(a|u2),   Q = sum_b L_x(b&u1) L_x(b&u2) U_y(b|u1|u2)."""
from untw_trace import setup
def fix_transp(n):
    J, pJ, L, U, xs, ys, img = setup(n, list(range(n - 4)))
    tot = 0
    for x, wx in xs:
        for yt, wy in ys:
            cL, cU = {}, {}
            Lc = lambda a: cL[a] if a in cL else cL.setdefault(a, L(x, a))
            Uc = lambda b: cU[b] if b in cU else cU.setdefault(b, U(yt, b))
            for u1 in J:
                for u2 in J:
                    P = sum(Lc(a[1] & u1[1] & u2[1]) * Uc(a[0] | u1[0]) * Uc(a[0] | u2[0]) for a in J)
                    Q = sum(Lc(b[1] & u1[1]) * Lc(b[1] & u2[1]) * Uc(b[0] | u1[0] | u2[0]) for b in J)
                    tot += wx * wy * P * Q
    return tot
if __name__ == "__main__":
    from fix import fix_bip
    print(fix_transp(7), fix_bip(7, 3, [([1, 0, 2, 3, 4, 5, 6], 0)]))
