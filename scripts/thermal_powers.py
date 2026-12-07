"""Specific-heat powers on the b=3, d=3 diamond. Run python -m scripts.thermal_powers."""
import math

import numpy as np

from .boundary_scaling import refine
from .lockin import Lock, circle_sample
from .mkflow import bare, step
from .multicritical import critical_coupling, start
from .thermo import thermo
from .paths import RESULTS_DIR


def fn_coupling(n, steps):
    """Bisect the Ising peak ratio u(pi)/u(0) on the K=2 section."""
    def label(j):
        u, _ = bare(j, 2.0, n)
        for _ in range(steps):
            u, _ = step(u)
        return "D" if u[n // 2] - u[0] > -2 * 0.3541912 else "O"
    return critical_coupling(label, 0.35, 0.40)


def bulk_power(j, k, spacing, n, steps):
    """Fourth centered difference cancels the constant and quadratic background of C.
    The radial fractional displacement x multiplies the inverse temperature by 1+x.
    Geometric spacing by one RG period compares the same phase of any log-periodic amplitude.
    """
    def cv(x):
        return thermo(j * (1 + x), k * (1 + x), nit=steps, n=n)["cv"]

    center = cv(0)
    previous = None
    for index in range(7, 15):
        x = spacing ** -index
        stencil = math.fsum([6 * center, cv(2*x), cv(-2*x), -4*cv(x), -4*cv(-x)])
        if previous is not None:
            yield x, stencil, math.log(abs(previous / stencil)) / math.log(spacing)
        previous = stencil


def shell_series(phi, delta, points, switch, last):
    """Free-end increments H_n = log Z[n+1] - 27 log Z[n] on a critical ray at T=.30."""
    n = 49152
    angle = math.radians(phi)
    radius = (1 + delta) / 0.30
    u, _ = bare(radius * math.cos(angle), radius * math.sin(angle), n)
    for _ in range(switch):
        u, _ = step(u)
    j = np.argmax(u[:n // 2])
    width = 1 / math.sqrt(refine(u, j, 2 * math.pi / n)[2])
    local = Lock(1, 3, N=points)
    shapes = {r: np.maximum(circle_sample(u, r * math.pi / 3 + local.x * width), -300.0)
              for r in local.rep}
    shapes[3] = (shapes[3] + shapes[3][::-1]) / 2
    values = []
    for _ in range(switch, last + 1):
        result, increment = local.advance(shapes, width)
        shapes, _, _, scale, _ = result
        width *= scale
        values.append(increment)
    # Direct angle-grid overlap includes the physical angular integration measure.
    u_next, g = step(u)
    grid_increment = g + math.log(np.exp(u_next).mean()) - 27 * math.log(np.exp(u).mean())
    return np.array(values), values[0] - grid_increment


def main():
    jd = critical_coupling(lambda j: start(j, 0, 200)[1], 0.73, 0.74)
    jf = fn_coupling(49152, 17)
    jf_control = fn_coupling(12288, 15)
    lines = [f"Inverse-temperature rays. D-F Jc={jd:.15f}, K=0.",
             f"F-N Jc={jf:.15f}, K=2. Grid/step control Jc={jf_control:.15f}.",
             "Bulk C per original bond. x, fourth difference, local power -alpha."]
    for name, j, k, lam in (("D-F", jd, 0, 2.61135), ("F-N", jf, 2, 2.76590)):
        for n, steps in ((3072, 30), (12288, 40)):
            lines.append(f"{name}, grid={n}, generations={steps}, expected {math.log(27)/math.log(lam)-2:.5f}")
            for x, stencil, power in bulk_power(j, k, lam, n, steps):
                lines.append(f"  {x:.7e}  {stencil:+.9e}  {power:.6f}")
    lines.extend(["Canted-AN3, T=.30, free ends. Shell curvature H_n'' / 27^(n+1) = C[n+1]-C[n].",
                  "n, C difference per original bond, power inferred by thermal finite-size scaling."])
    for phi in (-33.713876680271, -33.662124521450):
        for points, switch in ((2401, 7), (4801, 7), (4801, 8)):
            center, overlap = shell_series(phi, 0, points, switch, 36)
            lines.append(f"phi={phi:.12f}, points={points}, switch={switch}, local-grid H error={overlap:.2e}")
            for h in (1.e-9, 3.e-10):
                plus, _ = shell_series(phi, h, points, switch, 36)
                minus, _ = shell_series(phi, -h, points, switch, 36)
                thermal = ((plus - center) + (minus - center)) / h**2
                lines.append(f" fractional inverse-temperature difference h={h:.0e}")
                for n in (28, 30, 32, 33, 34, 35, 36):
                    i = n - switch
                    ratio = thermal[i] / thermal[i-1]
                    power = 2 * math.log(27) / math.log(ratio) - 2
                    lines.append(f"  {n}  {thermal[i] / 27.**(n+1):+.8e}  {power:.5f}")
    report = "\n".join(lines) + "\n"
    (RESULTS_DIR / "thermal_powers.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
