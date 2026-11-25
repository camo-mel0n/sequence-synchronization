
#!/usr/bin/env python3
"""Evaluate Q22 probability models. Python 3.9+, standard library only."""

import math

DELETION_PROBS = (0.01, 0.001)
LENGTHS = (140, 60, 40, 30)


def configuration_count(l, r, t):
    return (l - r) // (r + t)


def partial_upper_bound(p, l):
    terms = []
    for t in range(1, l - 1):
        # Enforce 2r+t <= l: at least one long and one short block.
        for r in range(1, (l - t) // 2 + 1):
            count = configuration_count(l, r, t)
            term = (2 * count * math.comb(r + t, t)
                    * math.ldexp(1.0, -l) * p**t
                    * math.exp((l + r) * math.log1p(-p)))
            terms.append(term)
    return math.fsum(terms)


def cyclic_upper_bound(p, l):
    # Include every nontrivial period r dividing l.
    return math.fsum(
        math.ldexp(1.0, 1 - l)
        * (-math.expm1(r * math.log1p(-p)))
        * math.exp(l * math.log1p(-p))
        for r in range(2, l) if l % r == 0
    )


def random_estimate(p, n, l):
    candidates = n - 3 * l + 2
    # No disjoint accidental-copy model when candidate count is nonpositive.
    if candidates <= 0:
        return None

    logq = math.log1p(-p)
    damaged = -math.expm1(l * logq)
    one_copy = math.ldexp(1.0, -l) * math.exp(l * logq)
    any_copy = -math.expm1(candidates * math.log1p(-one_copy))
    return damaged * any_copy


def format_value(value):
    return "N/A" if value is None else f"{value:.6e}"


def main():
    header = (
        f"{'Pd':>7} {'n':>5} {'l':>3} {'Candidates':>10} "
        f"{'P_random':>13} {'Cyclic_UB':>13} {'Partial_UB':>13} "
        f"{'R_cyclic':>13} {'R_partial':>13}"
    )
    print(header)
    print("-" * len(header))

    for p in DELETION_PROBS:
        for n in LENGTHS:
            # Recalculate delimiter length at each recursion stage.
            l = math.ceil(3 * math.log2(n))
            candidates = n - 3 * l + 2

            pr = random_estimate(p, n, l)
            pc = cyclic_upper_bound(p, l)
            pp = partial_upper_bound(p, l)

            rc = pc / pr if pr is not None else None
            rp = pp / pr if pr is not None else None

            print(
                f"{p:7g} {n:5d} {l:3d} {candidates:10d} "
                f"{format_value(pr):>13} "
                f"{format_value(pc):>13} "
                f"{format_value(pp):>13} "
                f"{format_value(rc):>13} "
                f"{format_value(rp):>13}"
            )


if __name__ == "__main__":
    main()
