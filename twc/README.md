# Decoding delay with successive interference cancellation

This directory contains the figures for the TWC paper. Figures 1–6 follow the current numbering. Run `make legacy` to build the earlier plots separately. All paths are relative to `twc/`. The saved CSV tables suffice to build the figures without running the simulations.

## Build the figures

Use GNU Make and pdfLaTeX with IEEEtran, Times fonts, newtxmath, subfig, TikZ and PGFPlots 1.18 or later. From the repository root, run

```sh
cd twc
make
```

The single-page PDFs are written to `build/`. To build one plot from the saved tables, run `make build/Figure_5.pdf` with the desired figure number.

| Figure | Quantity or diagram | TikZ source | Data generator |
|---|---|---|---|
| 1 | SIC order for three transmissions | [sic_bis.tex](figures/sic_bis.tex) | Drawn directly |
| 2 | Guaranteed coverage distance with ball and ring regulation | [tau.tex](figures/tau.tex) | [generate_bounds.py](scripts/generate_bounds.py) |
| 3 | Cellular SIC delay and the two bounds of Proposition 14 | [cellular_delay.tex](figures/cellular_delay.tex) | [simulate_cellular_delay.py](scripts/simulate_cellular_delay.py) |
| 4 | Cellular SIC under fast Rayleigh and Nakagami fading | [fast_delay.tex](figures/fast_delay.tex) | [simulate_fast_fading.py](scripts/simulate_fast_fading.py) |
| 5 | Network decoding delay with SISO and MRC, without and with fast fading | [cf_delay.tex](figures/cf_delay.tex) | [Without fading](scripts/simulate_cf_delay.py) and [fast fading](scripts/simulate_cf_fast.py) |
| 6 | Interference common to two receivers | [mrc_bisector.tex](figures/mrc_bisector.tex) | Drawn directly |

## Reproduce the data

Use Python 3 with NumPy. The reference run used Python 3.15.2 and NumPy 2.5.5. From `twc/`, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy
make reproduce
```

This runs the generators, checks the results and builds the PDFs. The generators overwrite the corresponding tables in `figures/` and save trial data and diagnostics under `simulations/`. Run `make data` to regenerate the data alone and `make check` to repeat the checks afterwards. For faster simulation, set `JOBS` to the number of worker processes, for example `make reproduce-5 JOBS=3`. Each generator uses a fixed random seed. The raw trajectories are generated locally and are excluded from Git.

### Figure 3 in the current revision

Run `make reproduce-3` from `twc/` to regenerate all three tables, run [the checks](scripts/check_cellular_delay.py) and build `build/Figure_3.pdf`. Run `make check-3` to repeat the checks after the simulation. The saved tables are `delay_data_20dB.csv`, `delay_data_30dB.csv` and `delay_data.csv` in `figures/`.

The three panels use the same 2,000 Matérn type-II layouts (seed 20261218) at noise ratios of −20, −30 and −50 dB. The blue dashed curves give mean SIC delays and the shaded bands span the sample extremes. The red curves give the distance-dependent bound in (19). The dotted lines show the uniform bound $m/\log_2(1+\eta_0)$, about 69,661 channel uses for 1,000 bits and a threshold of −20 dB. Each red curve meets the dotted line at its own guaranteed distance, approximately 9.33, 15.06 and 23.37 m, respectively.

### Figure 4 in the current revision

Run `make reproduce-4 JOBS=3` to regenerate the six tables, run both checks and build the PDF. To rebuild the tables from saved paths, run `python3 scripts/simulate_fast_fading.py --plot-only`. This uses `virtual_times.npz` and `virtual_times_k2.npz` in `simulations/fast_fading/`. Run `make check-4` to repeat the checks.

Four transmitters at (±3, 0) and (0, ±3√3) m send messages to the origin. For each law, SIC and treating interference as noise (TIN) use the same 10,000 fading sequences (seed 20261218). With TIN the receiver decodes each message separately. All three other signals interfere throughout the slot, even after decoding. The CSV columns `no_sic` and `no_sic_k2` give the TIN results for Rayleigh and Nakagami fading, respectively. The threshold is −20 dB and the noise ratios are −20, −30 and −50 dB. The fading powers have mean one and shape κ = 1 for Rayleigh or κ = 2 for Nakagami.

Figure 4(a) gives the probability of decoding all four 10-bit messages by the indicated time. Figure 4(b) gives the normalized decoding delay in channel uses per bit. In each trial we take the maximum of the four message delays. We divide the empirical 99th percentile of this maximum by m, the number of bits in one message. Both upper bounds on the SIC delay use the same divisor. In Figure 4(b) the vertical scale is linear in the first column and logarithmic in the other two. With SIC, the empirical 99th percentile is smaller under Nakagami fading for 10-bit messages at all three noise ratios. The simulated SIC percentiles reverse order between 50 and 100 bits only at −50 dB. For 1,000 bits the third message determines the delay at −20 and −30 dB, and the first at −50 dB. The red Chernoff bound uses the four locations. Only the first message at each distance can maximize the failure bound since the second has the same desired-power law and fewer interferers. The union bound still counts all four messages. The green spatial regulation bound uses (35) and (39) for the two fading laws. Equation (36) bounds the probability of missing the deadline for at least one message in the disk. Equation (37) gives a sufficient span for all messages in the disk. The farthest transmitter is at 3√3 m, below 2H = 6 m, so the ring correction vanishes and the ball bound applies throughout. Both analytical curves bound the delay CDF from below and the required span from above. The CSV tables retain negative lower bounds outside the displayed CDF range.

To explain the reversal with SIC, the check first changes only the desired link from Nakagami to Rayleigh fading, then changes all interfering links. For a Rayleigh desired link, the survival probability with shape-2 interferers is the square of the expression in (34) evaluated at t/2. For each interfering link of relative path loss u, switching to Rayleigh changes the factor (1 + tu/2)⁻² to (1 + tu)⁻¹. This increases the probability of exceeding each positive threshold. At −50 dB the resulting gain in mean service at the first step exceeds the loss on the desired link. At −20 and −30 dB the gain at the third step is smaller than the loss.

With TIN the farthest pair has the smallest mean service. For either far transmitter the three interfering signals have relative mean powers 9, 9 and 1 throughout the slot. At all three noise ratios the gain from Rayleigh fading on the interfering links exceeds the loss on the desired link. This gives a smaller normalized decoding delay under Rayleigh fading for long messages. At 1,000 bits one of the far messages finishes last in all 10,000 trials per law and noise ratio. At 10 bits and −20 dB the empirical TIN percentiles coincide.

The comparison uses the service in (26), including the decoding threshold. If p(t) is the survival probability of the ratio in (25), the mean service equals log₂(1 + η₀) p(η₀) + ∫ p(t)/((1 + t) ln 2) dt, where the integral runs from η₀ to infinity. The check brackets the integral by left and right sums on a uniform grid in log₂(1 + t), with an exponential bound on the omitted tail. The three calculations separate the effects of fading and leave the two simulated laws unchanged.

[fast_fading_bounds.py](scripts/fast_fading_bounds.py) evaluates both bounds and checks the quadrature. [check_fast_fading.py](scripts/check_fast_fading.py) replays sample paths and checks the empirical percentiles and CDFs. Run `python3 scripts/nakagami.py` for additional calculations at κ = 1, 2, 4 and 8.

### Figure 5 in the current revision

Run `make reproduce-5 JOBS=3` to simulate both panels, run the checks and build `build/Figure_5.pdf`. The plotted tables are [cf_delay.csv](figures/cf_delay.csv) and [cf_fast.csv](figures/cf_fast.csv). Run `make check-5` after generating the raw data.

The network has 75 transmitters and 50 receivers on a finite 5 × 5 grid of groups. Both methods use the same layouts. SISO takes the earlier completion time over the two local decoding orders. MRC decodes each receiver’s nearest message first, then combines the observations for the central message. Network delay includes all preceding cancellations.

- Panel (a) uses 20,000 layouts (seed 20261217). The random phases are fixed over a slot. The worst phases align the interfering terms in (44). The median network delays are 279, 234 and 244 channel uses for SISO, MRC with random phases and MRC with worst phases, respectively.
- Panel (b) uses the first 2,000 layouts and fresh powers and phases at each channel use (fading seed 2026121805). For each law, SISO and MRC share the same channels. The medians decrease from 303 to 238 under Rayleigh fading and from 290 to 236 for Nakagami fading with κ = 2.

[check_cf_fast.py](scripts/check_cf_fast.py) replays complex channels for six layouts, verifies all 2,000 matched baseline outcomes and checks the CDFs and percentiles. [check_cf_fast_bound.py](scripts/check_cf_fast_bound.py) tests (55) and (57) numerically. The other checks exercise the [baseline](scripts/check_cf_delay.py), [causal order](scripts/check_cf_schedule.py) and [interference covariance](scripts/check_mrc_bound.py).

## Coverage and earlier experiments

- **Fig. 2.** The dotted curve uses only the ball count bound. At a noise ratio of −50 dB and a threshold of −20 dB, accounting for the empty inner disk after cancellation increases the guaranteed distance from 19.16 to 23.37 m.

The `make legacy` target writes four additional PDFs under `build/`.

- `Figure_legacy_5.pdf` shows the earlier single-panel cellular delay at −50 dB.
- `Figure_legacy_6.pdf` shows the conditional SrINR distribution at γ₀ = 0.1 and 0.001 over 200,000 common realizations (seed 20261124).
- `Figure_7.pdf` shows the earlier single-panel SISO and MRC comparison without fading.
- `Figure_8.pdf` reproduces the diagram now numbered Fig. 6.

Run `make data-legacy` and then `make check-legacy` to regenerate and check the earlier SrINR experiment. Its supplementary plots require Poppler's `pdftocairo`.

### Reading the earlier SrINR bounds

Fix the transmitter locations and the normalized received power p of the target. For a linear SrINR threshold t, the blue curve estimates the probability that the normalized residual interference after cancellation of stronger signals is at least p/t − γ₀. The remaining randomness comes from the fading powers of the other transmitters.

Both curves use Chernoff’s inequality for the same interference event. They differ in how they evaluate the log moment generating function.

- **Chernoff (known geometry)** uses the distances of the 1,451 interferers within 120 m and an upper bound on the contribution from outside the disk. Red triangles mark this curve.
- **Chernoff (spatial regulation)** uses the radial slots allowed by the spatial count constraint and omits the slot reserved for the target. Green squares mark this curve.

For known geometry the code retains the smaller bound at each threshold. The minimization grid includes zero, so a value of one can occur without clipping.

For example, at 0 dB in panel (b), t = 1 and p = 1/81. The simulated fraction is about 0.245. The geometry and spatial upper bounds are about 0.798 and 1, respectively. These curves concern the target after cancellation. A decoding deadline also requires the stronger messages to be decoded in time.
