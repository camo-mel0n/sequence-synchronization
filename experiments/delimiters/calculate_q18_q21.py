#!/usr/bin/env python3
"""Evaluate handout ver4 Q18--21. Deterministic calculation, not simulation.

Python 3.9+, standard library only. Run: python3 calculate_q18_q21.py
Writes full-precision CSVs plus LaTeX table rows to --output (default results).
"""
import argparse
import csv
import math
from pathlib import Path

CASES = [(0.01, 300, 24), (0.005, 600, 30), (0.001, 3000, 36)]

def configuration_count(l, r, t):
    # Number of valid configurations: N(l,r,t) = floor((l-r)/(r+t)).
    return max(0, (l - r) // (r + t))

def random_estimate(p, n, l):
    """Handout's corrected accidental-match MODEL, not exact decoder rate."""
    if not 0 < p < 1 or l < 1 or n - 3*l + 2 < 0:
        raise ValueError('Require 0 < p < 1, l >= 1, and n - 3*l + 2 >= 0.')
    logq = math.log1p(-p)
    delimiter_damaged = -math.expm1(l * logq)
    one_copy = math.ldexp(1.0, -l) * math.exp(l * logq)
    # Probability of at least one accidental match among n-3l+2 candidate positions.
    any_copy = -math.expm1((n - 3*l + 2) * math.log1p(-one_copy))
    return delimiter_damaged * any_copy

def one_structure(p, l, r, t=1):
    # Single-structure probability: C(r+t,t) * 2^(-l) * p^t * (1-p)^(l+r).
    return (math.comb(r+t, t) * math.ldexp(1.0, -l)
            * p**t * math.exp((l+r)*math.log1p(-p)))

def summands(p, l):
    for t in range(1, l-1):
        # Enforce the derived constraint 2r+t <= l.
        for r in range(1, (l-t)//2 + 1):
            count = configuration_count(l, r, t)
            # Factor 2 accounts for both left- and right-shift orientations.
            yield t, r, count, 2 * count * one_structure(p, l, r, t)

def evaluate(p, n, l):
    terms = list(summands(p, l))
    # Sum all (t,r) contributions to obtain the total partially cyclic upper bound.
    ub = math.fsum(row[3] for row in terms)
    pr = random_estimate(p, n, l)
    old3, old6 = (one_structure(p, l, r) for r in (3, 6))
    return dict(Pd=p, n=n, l=l, P_random=pr, P_partial_UB=ub,
                R_UB=ub/pr, R_old_r3=old3/pr, R_old_r6=old6/pr,
                increase_vs_r3=ub/old3, increase_vs_r6=ub/old6,
                random_over_UB=pr/ub,
                t1_fraction=math.fsum(v for t,r,k,v in terms if t==1)/ub)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument('--output', type=Path, default=script_dir / 'results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(*case) for case in CASES]
    with (args.output/'q21_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output/'q21_summands.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Pd','n','l','t','r','N','contribution_including_orientations'])
        for p,n,l in CASES:
            for t,r,k,v in summands(p,l):
                writer.writerow([p,n,l,t,r,k,v])
    latex = []
    for row in rows:
        print(f"Pd={row['Pd']:g}, n={row['n']}, l={row['l']}: "
              f"P_random={row['P_random']:.9e}, UB={row['P_partial_UB']:.9e}, "
              f"R_UB={row['R_UB']:.9g}")
        print(f"  Increase vs r=3: {row['increase_vs_r3']:.3f}; "
              f"vs r=6: {row['increase_vs_r6']:.3f}; "
              f"random/UB: {row['random_over_UB']:.3f}")
        fields = [str(row[k]) if k in ('Pd','n','l') else f'{row[k]:.6e}'
                  for k in ('Pd','n','l','P_random','P_partial_UB','R_UB')]
        latex.append(' & '.join(fields) + r' \\')
    (args.output/'q21_table_rows.tex').write_text('\n'.join(latex)+'\n')
    print('These are model calculations, not empirical simulation frequencies.')

if __name__ == '__main__':
    main()
