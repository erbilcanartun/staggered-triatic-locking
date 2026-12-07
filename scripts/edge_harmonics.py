"""Endpoint harmonics on the two sides of the canted–AN3 locking edges."""
import math

import numpy as np

from .boundary_scaling import refine
from .generality import counts
from .lockin import Lock, circle_sample
from .mkflow import bare, step


def moments(local, profiles, width):
    """Integrated harmonics and pi-sector mass, including both reflected main sectors."""
    main = np.exp(profiles[1])
    satellite = np.exp(profiles[3])
    total = 2 * main.sum() + satellite.sum()
    offset = width * local.x
    values = [(2 * np.dot(main, np.cos(p * (math.pi / 3 + offset)))
               + np.dot(satellite, np.cos(p * (math.pi + offset)))) / total
              for p in (1, 2, 3)]
    return np.array(values), satellite.sum() / total


def follow(phi, temp, grid, points):
    j, k = np.cos(np.deg2rad(phi)) / temp, np.sin(np.deg2rad(phi)) / temp
    log_weight, _ = bare(j, k, grid)
    h = 2 * math.pi / grid
    local = Lock(1, 3, X=24, N=points)
    for generation in range(1, 31):
        log_weight, _ = step(log_weight)
        # The peak in the positive 60-degree sector remains present even when
        # the pi sector reaches the same height.
        peak = grid // 12 + np.argmax(log_weight[grid // 12:grid // 4])
        if log_weight[0] > -300 or log_weight[grid // 3] > -300:
            continue
        dx, _, curv = refine(log_weight, peak, h)
        width = 1 / math.sqrt(curv)
        if 4*h < width < 0.03 and abs(peak*h + dx - math.pi/3) < 5*width:
            break
    else:
        raise ValueError(f"Unresolved angular peaks at {phi}, {temp}")
    return follow_sectors(log_weight, width, local, generation)


def follow_sectors(log_weight, width, local, switch_generation):
    """Continue a resolved full-circle weight to the integrated AN3 or canted sink signature."""
    profiles = {r: np.maximum(circle_sample(log_weight, r*math.pi/3 + width*local.x), -300)
                for r in local.rep}
    profiles[3] = (profiles[3] + profiles[3][::-1]) / 2
    previous = None
    for generation in range(switch_generation + 1, 151):
        profiles, x, _, scale, _ = local.step(profiles)
        width *= scale
        values, pi_mass = moments(local, profiles, width)
        if abs(x) > 2 and local.X == 24:
            # Preserve the incoming spacing while making room for the two
            # satellites displaced by +/-3 times the primary displacement.
            expanded = Lock(1, 3, X=120, N=5*(local.N-1)+1)
            pad = (expanded.N - local.N) // 2
            profiles = {r: np.pad(g, pad, constant_values=-300) for r, g in profiles.items()}
            local = expanded
        if abs(x) > 15:
            if previous is None or abs(pi_mass - previous) > 1e-9 or 3*abs(x) + 8 >= local.X:
                raise ValueError("Unresolved satellite mass in the canted sector")
            return generation, x*width, values, pi_mass, previous
        if abs(pi_mass - 1/3) < 1e-12 and max(abs(values[:2])) < 1e-12:
            return generation, x*width, values, pi_mass, previous
        previous = pi_mass
    raise ValueError(f"Undecided sector flow after switch at generation {switch_generation}")


def report():
    lines = ["b=3, d=3 diamond. Endpoints free; c_p from integrated angular weights.",
             "Generic canted sink evaluated first, followed by t* -> pi/3.",
             "height cutoff, pi-sector fraction, c1, c2, c3"]
    for cutoff in (15, 31):
        w, _, _ = counts(3, 3, 2*cutoff + 1, False)
        mass_canted = float(w[np.arange(-cutoff, cutoff+1) % 3 == 0].sum() / w.sum())
        c = (1-3*mass_canted)/2
        lines.append(f"{cutoff}  {mass_canted:.11f}  {c:.9f}  {-c:.9f}  -1")
    edges = {0.10: (-28.654161225413, -28.640716784633),
             0.30: (-33.713876680271, -33.662124521450)}  # angle_beta.txt
    lines.append("T edge grid local_points signed_outward_distance_deg n offset_deg "
                 "c1 c2 c3 pi_mass pi_mass_previous")
    for t, pair in edges.items():
        for edge, sign, label in zip(pair, (-1, 1), ("lower", "upper")):
            for grid, points in ((122880, 2401), (245760, 4801)):
                for d in (1e-3, 1e-5, 1e-7, -1e-7):
                    n, offset, c, mass, prev = follow(edge + sign*d, t, grid, points)
                    expected = mass_canted if d > 0 else 1/3
                    if abs(mass - expected) > 1e-9:
                        raise ValueError(f"Unexpected sector mass at the {label} edge, T={t}")
                    lines.append(f"{t:.2f} {label} {grid} {points} {d:+.0e} {n} "
                                 f"{math.degrees(offset):+.8e} "
                                 + " ".join(f"{v:+.9f}" for v in c)
                                 + f" {mass:.10f} {prev:.10f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
