# Staggered triatic locking in the two-harmonic XY model

Erbil Can Artun

This study follows the formation and closing of the staggered triatic phase on a three-dimensional diamond hierarchical lattice. It also examines finite periodic samples on the simple cubic lattice where the far-pair angle distribution peaks at 60°.

The diamond calculation renormalizes the end-spin weight `exp(J cos(t) + K cos(2t))`, where `t` is the spin-angle difference and `J` and `K` include the inverse physical temperature. Each RG step decimates `b` bonds in series by angular convolution and then multiplies the weights of `m` parallel paths. The main phase diagram uses `b = 3` and `m = 9`. Its coordinates are `(J, K) = (cos(phi), sin(phi))/T`, with `phi` in degrees. The staggered triatic phase (AN3, stored as `L3` in the output) has equal end-spin peaks at ±60° and 180°.

- [`scripts/`](scripts/) contains the renormalization-group calculations, cubic simulation and plotting code.
- [`results/`](results/) contains phase boundaries, locking thresholds and cubic simulation data.
- [`figures/`](figures/) contains the phase diagrams and scaling plots.

## Setup

Run the commands below from this directory. The reference environment is Python 3.14 with NumPy 2.5.5 and Matplotlib 3.11.2. The cubic Monte Carlo also requires a C++17 compiler available as `c++`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Numerical figures

![Phase diagram of the two-harmonic XY model on the b=3, m=9 diamond lattice](figures/plane.png)

**Figure 2.** Phase diagram for nonnegative `J`. The two four-phase contacts are marked by the box.

![Reduced Potts recursion, shrinking AN3 band and locking threshold](figures/potts_band.png)

**Figure 3.** Reduced three-state Potts recursion, the AN3 width vs. `m`, and the Gaussian detuning threshold. Panel (c) uses the slope from the saddle-node passage time and fits the intercept over `9.10 ≤ m ≤ 9.23`.

![Plateau of the sink angle and effective angular exponents at the two AN3 edges](figures/locking_scaling.png)

**Figure 4.** Locking plateau at `T = 0.37` and the approach to the angular exponent on the canted sides of the two edges.

![Magnified phase diagram around the upper end of the AN3 band](figures/top_region.png)

**Figure 5.** Upper end of the AN3 band, with four-phase contacts M1 and M2.

The supplied inputs in `results/` let you redraw the figures and recover the cubic table before rerunning the larger calculations. The plotting commands write to `figures/` and the cubic report writes to `results/`. Figure 4(a) also evaluates the RG flow on a cut.

```sh
python -m scripts.plot_plane
python -m scripts.plot_potts
python -m scripts.plot_locking
python -m scripts.plot_top
python -m scripts.cubic_locus report
```

## Recompute the diamond results

### Phase diagram and angular scaling

```sh
python -m scripts.scan
python -m scripts.scan extra
python -m scripts.multicritical points
python -m scripts.lockin map
python -m scripts.lockin top
python -m scripts.angle
python -m scripts.lockin widths
```

The phase scan uses 245,760 angular grid points and eight worker processes. It produces the grid and the bisected boundaries for Fig. 2. The extra scan refines the highest ordered temperatures and the low-temperature edges. The contact coordinates, dense upper-band cuts and angular slopes supply Figs. 2, 4 and 5. The `widths` command reproduces the width table, with both edges in `phi` and the ratio to `0.0483° sqrt(T)`.

### Potts reduction and band closure

```sh
python -m scripts.potts_margin map
python -m scripts.potts_band xc 9,9.025,9.05,9.075,9.1,9.125,9.15,9.175,9.2,9.21,9.22,9.23 > results/potts_xc.txt
python -m scripts.potts_band band 0.10 9,9.05,9.1,9.15,9.2,9.22,9.24 -29 -28 > results/potts_band_T010.txt
python -m scripts.potts_band band 0.30 9,9.05,9.1,9.15,9.2,9.22,9.24 -34.5 -33 > results/potts_band_T030.txt
python -m scripts.potts_band fit
```

The reduced map gives `m_c = 9.251091` for `b = 3` and a predicted slope of about 3.385 in `ln(1/x_c)` versus `1/sqrt(m_c - m)`. Real `m` continues the recursion exponent. Widths at or below the angular bisection tolerance of `10⁻⁹` degrees are unresolved and omitted from Fig. 3(b). The `scan` and `trace` modes of `potts_margin.py` give the periodic-grid comparison with the reduced map.

### Additional numerical results

| Result | Command from the repository root |
| --- | --- |
| Near-edge critical profiles, width ratios and relevant eigenvalues | `python -m scripts.lockin lowT` |
| Sink weights and limiting end-spin harmonics | `python -m scripts.lockin sink` and `python -m scripts.edge_harmonics` |
| Outer canted boundaries and their scaling exponents | `python -m scripts.boundary_scaling` |
| Multicritical coordinates and angular-resolution dependence | `python -m scripts.upper_band` |
| Other commensurate angles and five-bond diamond flows | `python -m scripts.commensurate` and `python -m scripts.generality` |
| Harmonic response of the interior spins | `python -m scripts.field_eigen zero` and `python -m scripts.field_eigen site -34.0 0.34 9 13` |
| Specific-heat powers and critical lines | `python -m scripts.thermal_powers` and `python -m scripts.multicritical lines` |

## Recompute the simple cubic results

The cubic calculation uses a periodic box and reports uniform first and staggered second and third squared moments. Here the temperature is `tau = 1/|K|` and the bare angle satisfies `cos(t0) = J/(4|K|)`. The mode of the far opposite-sublattice angle distribution defines `t*`. Run `map` before `line` so that the first scan can locate the couplings around `t* = 60°`.

```sh
python -m scripts.cubic_locus map
python -m scripts.cubic_locus line
python -m scripts.cubic_locus cut
python -m scripts.cubic_locus top
python -m scripts.cubic_locus sub
python -m scripts.cubic_locus report
```

Each simulation stage compiles the C++ driver locally. The largest jobs can take hours. The default is eight concurrent jobs, adjustable with `THREADS`. Seeds and run lengths are specified in `cubic_locus.py`. Means over independent chains, their standard errors and summed histograms are supplied as CSV files. The report interpolates the moments to the 60° line and computes the size ratios. Monte Carlo outputs can vary across platforms and C++ standard-library implementations.
