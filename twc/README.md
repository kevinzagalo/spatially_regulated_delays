# Decoding delay with successive interference cancellation

This directory contains the figures for the TWC paper. Figure 4 follows the current revision. The other targets keep their earlier numbering. All paths are relative to `twc/`. The saved CSV tables suffice to build the figures without running the simulations.

## Build the figures

Use GNU Make and pdfLaTeX with IEEEtran, Times fonts, newtxmath, TikZ and PGFPlots 1.18 or later. From the repository root, run

```sh
cd twc
make
```

The single-page PDFs are written to `build/`. To build Figure 4 alone from the saved tables, run `make build/Figure_4.pdf`.

| Figure | Quantity or diagram | TikZ source | Data generator |
|---|---|---|---|
| 1 | SIC order for three transmissions | [sic_bis.tex](figures/sic_bis.tex) | Drawn directly |
| 3 | Guaranteed coverage distance with ball and ring regulation | [tau.tex](figures/tau.tex) | [generate_bounds.py](scripts/generate_bounds.py) |
| 4 | Delay CDF and span per bit under fast Rayleigh fading | [fast_delay.tex](figures/fast_delay.tex) | [simulate_fast_fading.py](scripts/simulate_fast_fading.py) |
| 5 | Cellular decoding delay in a Matérn type-II network | [cellular_delay.tex](figures/cellular_delay.tex) | [simulate_cellular_delay.py](scripts/simulate_cellular_delay.py) |
| 6 | Conditional SrINR distribution under Rayleigh fading | [srinr_cdf.tex](figures/srinr_cdf.tex) | [simulate_srinr_cdf.py](scripts/simulate_srinr_cdf.py) |
| 7 | Network decoding delay with SISO and MRC | [cf_delay.tex](figures/cf_delay.tex) | [simulate_cf_delay.py](scripts/simulate_cf_delay.py) |
| 8 | Interference common to two receivers | [mrc_bisector.tex](figures/mrc_bisector.tex) | Drawn directly |

## Reproduce the data

Use Python 3 with NumPy and install Poppler's `pdftocairo` for the supplementary plots. The reference run used Python 3.15.2 and NumPy 2.5.5. From `twc/`, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy
make reproduce
```

This runs the generators, checks the results and builds the PDFs. The generators overwrite the corresponding tables in `figures/` and save trial data and diagnostics under `simulations/`. Run `make data` to regenerate the data alone and `make check` to repeat the checks afterwards. For Fig. 6 alone, run `python3 scripts/simulate_srinr_cdf.py --tex-plots`. Once the full grid exists, `--manuscript-only` reuses it.

### Figure 4 in the current revision

Run `make reproduce-4` from `twc/` to regenerate the six tables, run both checks and build the PDF. This target needs Python with NumPy and the TeX tools above. After the first run, `python3 scripts/simulate_fast_fading.py --plot-only` reuses `simulations/fast_fading/virtual_times.npz`. Run `make check-4` to repeat the checks.

Four transmitters at (±3, 0) and (0, ±3√3) m send messages to the origin. The simulation uses the same 10,000 fading sequences with and without cancellation (seed 20261218). The threshold is −20 dB. The columns use noise ratios of −10, −30 and −50 dB.

The top row gives the probability of decoding all four 10-bit messages by the indicated time. The bottom row gives the span per bit at 99% reliability. The red curves use the known locations in (34). The green curves use the logarithmic bound in (35) of Corollary 18. The tables retain negative CDF lower bounds outside the displayed range.

[fast_fading_bounds.py](scripts/fast_fading_bounds.py) evaluates both bounds and checks the quadrature. For 1,000 bits, the spatial bound gives 75,020, 8,448 and 7,895 channel uses, respectively. [check_fast_fading.py](scripts/check_fast_fading.py) replays sample paths and checks the empirical percentiles, CDFs and the separate disk example in (40).

## Earlier numerical experiments

- **Fig. 3.** The dotted curve uses only the ball count bound. At a noise ratio of −50 dB and a threshold of −20 dB, accounting for the empty inner disk after cancellation increases the guaranteed distance from 19.16 to 23.37 m.
- **Fig. 5.** The same noise ratio and threshold are used for 2,000 independent layouts at 24 distances (seed 20261218). The delay is the largest observation time through the tagged transmitter. The band spans the sample extremes. The red curve is the analytical upper bound. The simulation also bounds the effect of interference beyond 500 m.
- **Fig. 6.** Panel (a) uses γ₀ = 0.1 and panel (b) uses γ₀ = 0.001. Both panels use the same 200,000 realizations of the interfering fading powers (seed 20261124). The target fading power is fixed at one. The additive confidence limits are saved without clipping.
- **Fig. 7.** Each of 20,000 finite networks (seed 20261217) is evaluated with SISO, MRC with random phases and the MRC delay bound for worst phases. Each network has 75 transmitters and 50 receivers. The median completion times are 279, 234 and 244 channel uses, respectively.

### Reading the two bounds in Fig. 6

Fix the transmitter locations and the normalized received power p of the target. For a linear SrINR threshold t, the blue curve estimates the probability that the normalized residual interference after cancellation of stronger signals is at least p/t − γ₀. The remaining randomness comes from the fading powers of the other transmitters.

Both curves use Chernoff’s inequality for the same interference event. They differ in how they evaluate the log moment generating function.

- **Chernoff (known geometry)** uses the distances of the 1,451 interferers within 120 m and an upper bound on the contribution from outside the disk. Red triangles mark this curve.
- **Chernoff (spatial regulation)** uses the radial slots allowed by the spatial count constraint and omits the slot reserved for the target. Green squares mark this curve.

For known geometry the code retains the smaller bound at each threshold. The minimization grid includes zero, so a value of one can occur without clipping.

For example, at 0 dB in panel (b), t = 1 and p = 1/81. The simulated fraction is about 0.245. The geometry and spatial upper bounds are about 0.798 and 1, respectively. These curves concern the target after cancellation. A decoding deadline also requires the stronger messages to be decoded in time.
