"""Angular-resolution study of the upper AN3 band of the b=3, d=3 diamond.

Run python -m scripts.upper_band from the repository root.
The probes straddle boundaries reported in results/lockin_map.txt.
"""
import math

import numpy as np

from .boundary_scaling import refine
from .edge_harmonics import follow_sectors
from .lockin import Lock, circle_sample
from .mkflow import bare, step


def initial(phi, temp, grid):
    angle = math.radians(phi)
    return bare(math.cos(angle) / temp, math.sin(angle) / temp, grid)[0]


def harmonics(weight):
    coeff = np.fft.rfft(np.exp(weight)).real
    return coeff[1:4] / coeff[0]


def contact(phi, temp, generation, grid):
    """Match the first two harmonics in successive full periodic iterates."""
    def residual(p):
        weight = initial(*p, grid)
        for _ in range(generation):
            weight, _ = step(weight)
        c = harmonics(weight)
        later = harmonics(step(weight)[0])
        return (later - c)[:2], c

    point = np.array([phi, temp])
    for _ in range(8):
        difference, c = residual(point)
        shifts = np.diag([1e-5, 1e-7]) * 2.7**(6-generation)
        columns = [(residual(point+s)[0] - residual(point-s)[0]) / (2*s.max())
                   for s in shifts]
        correction = np.linalg.solve(np.column_stack(columns), difference)
        if max(abs(correction)) < 2e-13:
            return point, c
        point -= correction
    raise RuntimeError(f"Unconverged contact at {point}")


def sink(phi, temp, grid, switch, local):
    """Resolve each sink in the periodic weight or in narrow AN3 sectors."""
    weight = initial(phi, temp, grid)
    h = 2*math.pi/grid
    for generation in range(1, 80):
        weight, _ = step(weight)
        if weight.min() > -1e-8:
            return "D", 0
        if weight.min() > -80:
            continue
        half = weight[:grid//2+1]
        peak = half.argmax()
        c1, c2, _ = harmonics(weight)
        if peak == 0 and c1 > 0.999999:
            return "F", 0
        if abs(peak-grid//4) <= 1 and c2 < -0.999999:
            return "AN", 0
        # Use the +60 sector even when the pi sector has the taller peak.
        j = grid//12 + np.argmax(weight[grid//12:grid//4])
        if weight[0] < -300 and weight[grid//3] < -300 and abs(j-grid//6)*h < 0.15:
            dx, _, curvature = refine(weight, j, h)
            width = 1/math.sqrt(curvature)
            if 4*h < width < switch and abs(j*h+dx-math.pi/3) < 5*width:
                _, _, c, mass, _ = follow_sectors(weight, width, local, generation)
                if abs(mass - 1/3) < 1e-12 and max(abs(c[:2])) < 1e-12:
                    return "AN3", generation
                if abs(mass - 0.0000509192) < 1e-8:
                    return "C", generation
                raise RuntimeError(f"Unresolved local sink: {phi}, {temp}, mass={mass}")
        if 2 < peak < grid//2-2:
            dx, _, curvature = refine(weight, peak, h)
            width = 1/math.sqrt(curvature)
            pos = peak*h + dx
            # The generic sink has a resolved satellite at 3t* of relative
            # height 5.09e-5; exclude coincidences near 0, 60 and 90 degrees.
            separation = min(abs(pos-a) for a in (0, math.pi/3, math.pi/2))
            if width > 4*h and separation > 8*width:
                satellite = math.exp(float(circle_sample(weight, 3*pos)))
                if abs(satellite/5.092179e-5-1) < 0.01:
                    return "C", 0
    raise RuntimeError(f"Unresolved periodic flow: {phi}, {temp}")


# Neighbourhoods below M1, between contacts, just below M2, and above M2.
EDGES = (
    (.3825, -35.039861, "AN3", "C"),
    (.3830, -35.060838, "AN3", "D"),
    (.3880, -35.863037, "C", "AN3"),
    (.3880, -35.338449, "AN3", "D"),
    (.3960, -36.036695, "C", "AN3"),
    (.3960, -36.006439, "AN3", "D"),
    (.3965, -36.047374, "AN", "D"),
)
CONTACTS = (("M1", -35.0426384, .3826004, (0.357852, -0.055158, -0.350356)),
            ("M2", -36.0401207, .3961858228, (0.098266, -0.347692, -0.346954)))


def main():
    print("Full periodic flow: solve c_p(n+1)=c_p(n) for p=1,2.")
    print("contact grid generation phi_deg T c1 c2 c3")
    centers = {}
    for name, phi, temp, target in CONTACTS:
        for grid in (3072, 6144, 12288):
            for n in (7, 10, 13):
                p, c = contact(phi, temp, n, grid)
                if n == 13 and max(abs(c - target)) > 2e-6:
                    raise ValueError(f"{name} misses the reference fixed function: {c}")
                if n == 13:
                    prior = centers.setdefault(name, p)
                    if abs(prior[0]-p[0]) > 1e-7 or abs(prior[1]-p[1]) > 1e-9:
                        raise ValueError(f"{name} shifts under angular refinement")
                print(name, grid, n, f"{p[0]:.10f} {p[1]:.11f}",
                      " ".join(f"{v:+.7f}" for v in c))
    print("Upper-band cuts. Probe both sides of each tabulated angle at +/-0.000002 degrees.")
    print("grid switch_width T phi_deg lower_sink upper_sink switch_generation_lower upper (0=full circle)")
    local = Lock(1, 3, X=24, N=4801)
    for grid in (245760, 491520):
        for switch in (.03, .015):
            for t, angle, left, right in EDGES:
                lower, a = sink(angle-2e-6, t, grid, switch, local)
                upper, b = sink(angle+2e-6, t, grid, switch, local)
                print(grid, switch, t, angle, lower, upper, a, b, flush=True)
                if (lower, upper) != (left, right):
                    raise ValueError(f"Changed sink bracket at {angle}, {t}: {lower} {upper}")
            # Sample the four basins on a small circle around each contact,
            # including the thin canted sector beside M1.
            for name, directions in (
                    ("M1", ((0, "F"), (36, "D"), (60, "AN3"), (85, "C"))),
                    ("M2", ((0, "D"), (43, "AN"), (66, "C"), (88, "AN3")))):
                phi, temp = centers[name]
                for index, expected in directions:
                    a = 2*math.pi*index/96
                    label, switched = sink(phi+.005*math.cos(a),
                                           temp+.005*math.sin(a)/30, grid, switch, local)
                    print(name, grid, switch, index, label, switched, flush=True)
                    if label != expected:
                        raise ValueError(f"Unexpected sink at {name} direction {index}: {label}")


if __name__ == "__main__":
    main()
