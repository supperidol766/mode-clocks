import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np


FOUR = np.array([[168, 56, 12, 9], [252, 24, 21, 8]]) / 24
QA = np.array([.25, .5, 1., 2., 4.])
PA = np.poly(-QA)
PB = PA + [0., -.1, .1, 0., 0., 0.]


def initial(q, s):
    # Differentiate the weight equations, then the product.
    x = np.sqrt(q)
    u = x.prod()
    v = (s-u)*u/x
    du = u*sum(v/x)
    a = (s-2*u)*du/x - v*v/x
    ddu = u*(sum(v/x)**2 + sum(a/x - (v/x)**2))
    jerk = ((s-2*u)*ddu - 2*du**2 - 3*v*a)/x
    d3u = u*sum(jerk/x - 3*v*a/x**2 + 2*(v/x)**3) + 3*du*ddu/u - 2*du**3/u**2
    normal = a - v*(a @ v)/(v @ v)
    h = (normal @ normal)/(v @ v)
    return np.array([u, du, ddu, d3u, h])


def bisect(f, lo, hi):
    left, right = f(lo), f(hi)
    if not (lo < hi and isfinite(left) and isfinite(right)):
        raise ValueError('Invalid bracket')
    if left == 0:
        return lo
    if right == 0:
        return hi
    if (left > 0) == (right > 0):
        raise ValueError('Root is not bracketed')
    for _ in range(54):
        mid = (lo+hi)/2
        value = f(mid)
        if not isfinite(value):
            raise ValueError('Nonfinite value in bisection')
        if value == 0 or mid == lo or mid == hi:
            return mid
        if (value > 0) == (left > 0):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def displacement(p, u):
    # For these two polynomials, P(0)=1 and P(1)=7.5**2.
    return bisect(lambda z: np.polyval(p, z) - u*u, 0., 1.)


def rate_gap(u):
    def k(p):
        return np.polyval(np.polyder(p), displacement(p, u))
    return float(k(PB) - k(PA))


def passage(nodes, weights, p, u, s):
    # Integrate dt/dz from 0 to the displacement of this particular run.
    end = displacement(p, u)
    y = np.sqrt(np.polyval(p, end*(nodes+1)/2))
    return float(end/4 * (weights @ (1/(y*(s-y)))))


def step(x, s, dt):
    def rhs(w):
        u = w.prod(axis=-1, keepdims=True)
        return (s-u)*u/w
    a = rhs(x)
    b = rhs(x + dt*a/2)
    c = rhs(x + dt*b/2)
    d = rhs(x + dt*c)
    return x + dt*(a+2*b+2*c+d)/6


def integrate(qb, s, steps):
    x = np.sqrt([QA, qb])
    dt = .1/steps
    previous = 0.
    crossings = []
    for i in range(steps):
        y = step(x, s, dt)
        ua, ub = y.prod(axis=1)
        gap = ub-ua
        if previous*gap < 0:
            offset = bisect(lambda t: np.diff(step(x, s, t).prod(axis=1))[0], 0., dt)
            u = step(x, s, offset)[0].prod()
            crossings.append(dict(time=i*dt+offset, output=float(u)))
        # Keep the last nonzero sign. A tie on the grid is a crossing
        # only if the order reverses, in which case bisect returns zero.
        if gap != 0:
            previous = gap
        x = y
    return dict(target=s, k_gap=rate_gap(s), gap_at_0_1=float(gap), crossings=crossings)


def five_initial(qb, s):
    a, b = initial(QA, s), initial(qb, s)
    # The difference in the z^3 coefficients is 1/10 and both products start at 1.
    predicted = .3*(2*(s-1))**3
    return dict(target=s, u=float(a[0]), du=float(a[1]), ddu=float(a[2]),
                max_initial_error=float(max(abs(b[:3]-a[:3]))),
                third_gap=float(b[3]-a[3]), predicted=predicted,
                turning_error=float(abs(b[3]-a[3] - 8*a[1]*(b[4]-a[4]))))


def verify(mode):
    steps, order = (2500, 96) if mode == 'formal' else (250, 48)
    a, b = [initial(q, 4.) for q in FOUR]
    turn_error = float(abs(b[3]-a[3] - 8*a[1]*(b[4]-a[4])))

    # Each interval in Section 4 contains one negative root.
    edges = [-5., -3., -1.5, -.75, -.375, 0.]
    qb = np.array([-bisect(lambda z: np.polyval(PB, z), lo, hi)
                   for lo, hi in zip(edges, edges[1:])])
    critical = bisect(rate_gap, 3.5, 7.5)
    nearby = [rate_gap(critical + offset) for offset in (-.01, 0., .01)]
    starts = [five_initial(qb, s) for s in (3.5, 7.5)]
    nodes, weights = np.polynomial.legendre.leggauss(order)

    def arrival(p, u):
        return passage(nodes, weights, p, u, 7.5)

    u = bisect(lambda y: arrival(PB, y)-arrival(PA, y), critical, 7.3)
    t = arrival(PA, u)
    low, high = [integrate(qb, s, steps) for s in (3.5, 7.5)]
    refined = integrate(qb, 7.5, 2*steps)['crossings']
    times = [arrival(p, critical) for p in (PA, PB)]
    time_tol, output_tol = (1e-9, 1e-7) if mode == 'formal' else (1e-6, 1e-4)

    def agrees(rows):
        return (len(rows) == 1 and abs(rows[0]['time']-t) < time_tol
                and abs(rows[0]['output']-u) < output_tol)

    coarse = high['crossings']
    checks = dict(
        matching_initial_derivatives=np.max(abs(b[:3]-a[:3])) < 1e-10,
        turning_identity=turn_error < 1e-8 and b[3] > a[3],
        positive_factors=min(qb) > 0 and np.max(abs(np.poly(-qb)-PB)) < 1e-12,
        five_weight_derivatives=all(row['max_initial_error'] < 1e-9
                                    and abs(row['third_gap']-row['predicted']) < 1e-7
                                    and row['turning_error'] < 1e-7 for row in starts),
        critical_output=abs(critical-4.248446505) < 1e-8,
        threshold_signs=nearby[0] > 0 and abs(nearby[1]) < 1e-10 and nearby[2] < 0,
        lead_at_equal_speed=times[1] < times[0],
        low_target=low['k_gap'] > 0 and not low['crossings'] and low['gap_at_0_1'] > 0,
        high_target=high['k_gap'] < 0 and len(coarse) == 1 and high['gap_at_0_1'] < 0,
        arrival_crossing=abs(t-.044947126) < 1e-8 and abs(u-6.87765796) < 1e-7,
        rk4_agreement=agrees(coarse) and agrees(refined),
        rk4_refinement=(len(coarse) == len(refined) == 1
                        and abs(coarse[0]['time']-refined[0]['time']) < time_tol
                        and abs(coarse[0]['output']-refined[0]['output']) < output_tol),
    )
    return dict(
        mode=mode, status='PASS' if all(checks.values()) else 'FAIL',
        checks={k: bool(v) for k, v in checks.items()},
        four_weights=[dict(zip(['u', 'du', 'ddu', 'd3u', 'h'], row.tolist())) for row in (a, b)],
        turning_error=turn_error, five_weights=starts,
        critical_output=critical, nearby_rate_gaps=nearby, times_at_critical=times,
        quadrature_order=order, passage_crossing=dict(time=t, output=u),
        rk4_steps=steps, rk4=[low, high], refined_steps=2*steps, refined_crossings=refined,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'formal'], default='formal')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f'{args.out} already exists')
    path = args.out / 'results.json'
    result = verify(args.mode)
    text = json.dumps(result, indent=2, allow_nan=False)
    with path.open('x') as f:
        f.write(text + '\n')
    print(text)
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
