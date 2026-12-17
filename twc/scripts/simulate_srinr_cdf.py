#!/usr/bin/env python3
"""Reproduce conditional SIC SrINR CDFs and the proposed Chernoff bounds.

Dependencies: NumPy, plus Matplotlib or (--tex-plots) pdflatex and pdftocairo.
Manuscript from saved data: python3 scripts/simulate_srinr_cdf.py --manuscript-only
Full simulation and supplementary plots: python3 scripts/simulate_srinr_cdf.py

The simulated marks lie in a finite disk of an infinite triangular lattice.
An exponential-mark tail bound and simultaneous DKW margins enclose the
infinite-network CDF. Neither target fading nor geometry is resampled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
from srinr_cdf_bounds import exponents, outer_tail_control


ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = dict(sigma=1.0, rho=2 / 3, nu=1 / 9, C=1.0, beta=4.0,
                  ring_regulated=True)  # Packing with minimum separation 2H = 6 m.
TARGET_RADIUS = 3.0
SPACING = 6.0
TARGET_FADING = np.array([0.25, 1.0, 4.0])
NOISE_RATIOS = [0.1, 0.001]


def triangular_geometry(radius):
    """Lattice shifted by (3,0), with the target at (3,0)."""
    extent = math.ceil(2 * radius / SPACING) + 4
    indices = np.arange(-extent, extent + 1)
    ii, jj = np.meshgrid(indices, indices, indexing="ij")
    points = np.column_stack((SPACING * (ii.ravel() + jj.ravel() / 2) + 3,
                              SPACING * math.sqrt(3) * jj.ravel() / 2))
    radii = np.linalg.norm(points, axis=1)
    keep = radii <= radius
    points, radii = points[keep], radii[keep]
    order = np.argsort(radii, kind="stable")
    points, radii = points[order], radii[order]
    target = np.all(np.isclose(points, [TARGET_RADIUS, 0]), axis=1)
    assert target.sum() == 1
    # Checking every ordered radius also checks the last point of radial ties.
    count_ceiling = (1 + radii / 3) ** 2
    assert np.all(np.arange(1, len(radii) + 1) <= count_ceiling + 1e-10)
    # For every observed subarray i..j, check the tight endpoint r_i
    # for the inner edge. The other extreme r=0 is the ball test above.
    # An intermediate edge cannot give a smaller value of rho*r-nu*r**2.
    inner = PARAMETERS['rho']*radii - PARAMETERS['nu']*radii**2
    indices = np.arange(len(radii))
    assert np.all(indices+1+np.maximum.accumulate(-indices-inner)
                  <= count_ceiling + 1e-10)
    return points, radii, target


def sample_interference(other_radii, powers, trials, seed, batch_size, radius):
    rng = np.random.default_rng(seed)
    losses = np.maximum(1, PARAMETERS["C"] * other_radii) ** (-PARAMETERS["beta"])
    inner_half = other_radii <= radius / 2
    residual = np.empty((len(powers), trials))
    residual_half = np.empty_like(residual)
    uncancelled = np.empty(trials)
    cancelled_sum = np.zeros(len(powers), dtype=np.int64)
    cancelled_trials = np.zeros_like(cancelled_sum)
    started = time.monotonic()
    for start in range(0, trials, batch_size):
        stop = min(trials, start + batch_size)
        received = rng.exponential(size=(stop - start, len(losses))) * losses
        uncancelled[start:stop] = received.sum(axis=1)
        for j, p in enumerate(powers):
            retained = received < p
            residual[j, start:stop] = np.sum(received, axis=1, where=retained)
            residual_half[j, start:stop] = np.sum(
                received, axis=1, where=retained & inner_half[None, :])
            cancelled = np.sum(~retained, axis=1)
            cancelled_sum[j] += cancelled.sum()
            cancelled_trials[j] += np.count_nonzero(cancelled)
        if stop == trials or start % (batch_size * 25) == 0:
            print(f"Fading realizations: {stop:,}/{trials:,}", flush=True)
    assert np.all(residual <= uncancelled[None, :] + 1e-14)
    assert np.all(residual_half <= residual + 1e-14)
    return residual, residual_half, uncancelled, dict(
        elapsed_seconds=time.monotonic() - started,
        mean_cancelled_users=(cancelled_sum / trials).tolist(),
        probability_at_least_one_cancellation=(cancelled_trials / trials).tolist())


def survival(sorted_values, thresholds):
    """P_hat(I >= y), including the equality required for SrINR <= t."""
    return 1 - np.searchsorted(sorted_values, thresholds, side="left") / len(sorted_values)


def chernoff_cdf(t, gamma0, p, b_grid, cumulants):
    scaled_threshold = 1 / t - gamma0 / p
    values = cumulants[:, None] - b_grid[:, None] * scaled_threshold[None, :]
    indices = np.argmin(values, axis=0)
    # z=0 is an admissible candidate. The minimum itself is at most one.
    assert b_grid[0] == cumulants[0] == 0.
    logarithm = values[indices, np.arange(len(t))]
    assert np.all(logarithm <= 0.)
    with np.errstate(under="ignore"):
        bound = np.exp(logarithm)
    return bound, indices


def csv_bound(value, log_value):
    """Keep the original scale in the data even below binary64 precision."""
    if value < np.finfo(float).tiny:
        return Decimal.from_float(float(log_value)).exp()
    return value


def build_panel(p, hx, gamma0, sorted_i, sorted_half, sorted_no_sic,
                b_grid, cumulants, dkw, tail_delta, tail_probability):
    ceiling_db = 10 * math.log10(p / gamma0)
    broad_db = np.linspace(ceiling_db - 45, ceiling_db + .15, 1600)
    broad_t = 10 ** (broad_db / 10)
    broad_bound, _ = chernoff_cdf(broad_t, gamma0, p, b_grid, cumulants["count"])
    nonzero = np.flatnonzero(broad_bound >= .001)
    bound_start = broad_db[nonzero[0]] if len(nonzero) else ceiling_db - 10
    no_sic_start = 10 * math.log10(p / (gamma0 + np.quantile(sorted_no_sic, .999)))
    xmin = min(bound_start, no_sic_start) - .25
    xmax = ceiling_db + .15
    db = np.unique(np.r_[np.linspace(xmin, xmax, 501), ceiling_db])
    t = 10 ** (db / 10)
    threshold = p / t - gamma0
    empirical = survival(sorted_i, threshold)
    empirical_half = survival(sorted_half, threshold)
    no_sic = survival(sorted_no_sic, threshold)
    # Report the additive uncertainty envelopes without projection onto [0,1].
    lower = empirical - dkw
    upper = survival(sorted_i, threshold - tail_delta) + dkw + tail_probability
    # Above the noise-only ceiling the CDF is known exactly.
    lower[t >= p / gamma0] = upper[t >= p / gamma0] = 1
    spatial, spatial_indices = chernoff_cdf(t, gamma0, p, b_grid, cumulants["count"])
    geometry, geometry_indices = chernoff_cdf(t, gamma0, p, b_grid, cumulants["geometry"])
    # The exact-geometry estimate also bounds the infinite network, via its
    # separately controlled outer tail. Retain the stronger valid alternative.
    def optimized_log(which, indices):
        return cumulants[which][indices] - b_grid[indices]*(1/t - gamma0/p)
    spatial_log = optimized_log("count", spatial_indices)
    geometry_log = np.minimum(optimized_log("geometry", geometry_indices), spatial_log)
    geometry = np.minimum(geometry, spatial)
    coarse = np.r_[0, np.arange(1, len(b_grid), 2)]
    coarse_spatial, _ = chernoff_cdf(t, gamma0, p, b_grid[coarse], cumulants["count"][coarse])
    coarse_geometry, _ = chernoff_cdf(t, gamma0, p, b_grid[coarse], cumulants["geometry"][coarse])
    assert np.all(no_sic + 1e-12 >= empirical)
    assert np.all(np.diff(spatial) >= -1e-12)
    assert np.all(np.diff(geometry) >= -1e-12)
    assert np.all(empirical - dkw <= geometry + 1e-10)
    assert np.all(empirical - dkw <= spatial + 1e-10)
    assert np.all(lower <= upper)
    significant = (spatial > 1e-6) & (spatial < .999)
    assert not np.any((spatial_indices == len(b_grid) - 1) & significant)
    significant_g = (geometry > 1e-6) & (geometry < .999)
    assert not np.any((geometry_indices == len(b_grid) - 1) & significant_g)
    median = p / (gamma0 + np.median(sorted_i))
    median_no_sic = p / (gamma0 + np.median(sorted_no_sic))
    return dict(p=float(p), hx=float(hx), gamma0=gamma0, db=db, threshold=t,
                empirical=empirical, infinite_lower=lower, infinite_upper=upper,
                no_sic=no_sic, spatial=spatial, geometry=geometry,
                spatial_log=spatial_log, geometry_log=geometry_log,
                summary=dict(
                    p=float(p),target_fading=float(hx),gamma0=gamma0,
                    empirical_median_srinr=float(median),
                    empirical_median_srinr_db=float(10 * np.log10(median)),
                    no_sic_median_srinr=float(median_no_sic),
                    median_sic_gain_db=float(10 * np.log10(median / median_no_sic)),
                    spatial_bound_at_empirical_median=float(chernoff_cdf(
                        np.array([median]), gamma0, p, b_grid, cumulants["count"])[0][0]),
                    geometry_bound_at_empirical_median=float(min(
                        chernoff_cdf(np.array([median]), gamma0, p, b_grid, cumulants["geometry"])[0][0],
                        chernoff_cdf(np.array([median]), gamma0, p, b_grid, cumulants["count"])[0][0])),
                    max_empirical_cdf_excess_over_spatial=float(np.max(empirical-spatial)),
                    max_empirical_cdf_excess_over_geometry=float(np.max(empirical-geometry)),
                    max_infinite_cdf_enclosure_width=float(np.max(upper-lower)),
                    max_half_window_cdf_difference=float(np.max(empirical-empirical_half)),
                    max_chernoff_grid_refinement_change=float(max(
                        np.max(coarse_spatial-spatial),
                        np.max(np.minimum(coarse_geometry,coarse_spatial)-geometry))),
                    significant_optima_at_upper_grid_endpoint=False))


def draw_panel(ax, panel, legend=False):
    """Use the blue/red, marked curves and dashed grid of original Figure 5."""
    x = panel["db"]
    ax.fill_between(x, panel["infinite_lower"], panel["infinite_upper"],
                    color="blue", alpha=.22, linewidth=0, zorder=2)
    ax.plot(x, panel["no_sic"], color=".5", lw=.8, ls=":", zorder=1)
    ax.plot(x, panel["spatial"], color="#008000", lw=.9, ls="-.",
            marker="s", markersize=2.5, markevery=25, zorder=3)
    ax.plot(x, panel["geometry"], color="red", lw=.9, ls="-",
            marker="^", markersize=3, markevery=25, zorder=4)
    ax.plot(x, panel["empirical"], color="blue", lw=.9, ls="--",
            marker="o", markersize=2.5, markevery=25, zorder=5)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-.012, 1.03)
    ax.set_yticks(np.linspace(0,1,6))
    ax.set_xlabel(r"SrINR threshold $t$ (dB)")
    ax.set_ylabel("Conditional CDF")
    ax.grid(which="both",color=".8",linestyle="--",linewidth=.45)
    ax.tick_params(direction="in",top=True,right=True,width=.5)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)
    if legend:
        location="upper left" if panel["gamma0"] == .1 else "lower right"
        ax.legend(handles=legend_handles(),loc=location,frameon=True,
                  fancybox=False,framealpha=.8,edgecolor="black",
                  fontsize=6.5,labelspacing=.28,borderpad=.4,
                  handlelength=2.4,handletextpad=.5)


def legend_handles():
    return [Line2D([],[],color="blue",lw=.9,ls="--",marker="o",markersize=2.5,
                   label="SIC (Monte Carlo)"),
            Line2D([],[],color="red",lw=.9,ls="-",marker="^",markersize=3,
                   label="Bound: exact geometry"),
            Line2D([],[],color="#008000",lw=.9,ls="-.",marker="s",markersize=2.5,
                   label="Bound: spatial regulation"),
            Line2D([],[],color=".5",lw=.8,ls=":",label="Without SIC")]


def load_plot_panels(directory):
    """Load saved numerical results without rerunning the fading simulation."""
    data=np.genfromtxt(directory/"cdf_data.csv",delimiter=",",names=True)
    panels=[]
    columns={"db":"threshold_db","threshold":"threshold_linear",
             "empirical":"empirical_sic_cdf","infinite_lower":"infinite_cdf_lower_99",
             "infinite_upper":"infinite_cdf_upper_99","spatial":"proposed_spatial_upper_bound",
             "geometry":"geometry_chernoff_upper_bound","no_sic":"empirical_no_sic_cdf"}
    for hx in TARGET_FADING:
        for gamma in NOISE_RATIOS:
            rows=data[(data["target_fading_hx"]==hx)&(data["gamma0"]==gamma)]
            if len(rows)==0:
                raise ValueError(f"Missing saved CDF panel h_x={hx}, gamma0={gamma}")
            panel=dict(hx=float(hx),gamma0=gamma,p=float(rows["p"][0]))
            panel.update({key:rows[column] for key,column in columns.items()})
            panels.append(panel)
    return panels


def export_pgfplots(panels):
    """Use one CDF with two SrINR scales for the same interference event."""
    figures = ROOT/"figures"
    figures.mkdir(exist_ok=True)
    by_noise = {s["gamma0"]: s for s in panels if s["hx"] == 1.}
    low, high = by_noise[.001], by_noise[.1]
    p = low["p"]
    assert high["p"] == p
    keys = ["db", "empirical", "infinite_lower", "infinite_upper",
            "geometry", "spatial", "no_sic"]
    for gamma, panel in by_noise.items():
        with (figures/f"srinr_cdf_noise_{gamma:g}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(keys)
            writer.writerows(zip(*(panel[key] for key in keys)))

    # Verify both grids sample a common nondecreasing function of gamma0-p/t.
    abscissa = np.concatenate([s["gamma0"] - p/s["threshold"] for s in (low, high)])
    order = np.argsort(abscissa)
    for name in keys[1:]:
        curve = np.concatenate([s[name] for s in (low, high)])[order]
        # At the noise-only ceiling the upper/lower bands switch to exactly one.
        mask = abscissa[order] < -1e-12
        if np.any(np.diff(curve[mask]) < -1e-10):
            raise ValueError(f"{name} is inconsistent between noise settings")
    high_db = np.array([-12., -11., -10., -9.5, -9.25, -9.1])
    inverse = 10**(-high_db/10) - (high["gamma0"]-low["gamma0"])/p
    assert np.all(inverse > 0)
    positions = -10*np.log10(inverse)
    np.testing.assert_allclose(p*10**(-positions/10)-low["gamma0"],
                               p*10**(-high_db/10)-high["gamma0"], atol=1e-14)
    block = r"""% Regenerated from the saved samples by simulate_srinr_cdf.py --manuscript-only.
% At the same abscissa p/t - gamma0 is identical on the two scales.
\begin{tikzpicture}
\begin{axis}[
    name=loweraxis, scale only axis, width=.835\linewidth,height=4.15cm,
    xmin=-9.3,xmax=11.1,ymin=-.012,ymax=1.04,
    xtick={-8,-6,-4,-2,0,2,4,6,8,10},
    ytick={0,.2,.4,.6,.8,1},xtick pos=left,
    tick label style={font=\scriptsize},label style={font=\footnotesize},
    xlabel={\SINR\ threshold (dB), $\gamma_0=0.001$},
    ylabel={Conditional CDF},
    grid=major,grid style={dashed,gray!35,very thin},
    legend style={at={(.5,-.30)},anchor=north,
      font=\scriptsize,draw=none,inner sep=0pt,
      /tikz/every even column/.append style={column sep=6pt}},
    legend cell align=left,legend columns=2,
    legend image post style={scale=0.76}
]
\addplot[draw=none,name path=lower,forget plot]
  table[x=db,y=infinite_lower,col sep=comma]{figures/srinr_cdf_noise_0.001.csv};
\addplot[draw=none,name path=upper,forget plot]
  table[x=db,y=infinite_upper,col sep=comma]{figures/srinr_cdf_noise_0.001.csv};
\addplot[blue,fill opacity=.28,forget plot] fill between[of=lower and upper];
\addplot[blue!85!black,semithick,dashed,mark=*,mark size=1pt,mark repeat=32]
  table[x=db,y=empirical,col sep=comma]{figures/srinr_cdf_noise_0.001.csv};
\addlegendentry{SIC (simulation)}
\addplot[black!65,thick,densely dotted]
  table[x=db,y=no_sic,col sep=comma]{figures/srinr_cdf_noise_0.001.csv};
\addlegendentry{Without SIC}
\addplot[red!80!black,semithick,mark=triangle*,mark size=1.45pt,mark repeat=32]
  table[x=db,y=geometry,col sep=comma]{figures/srinr_cdf_noise_0.001.csv};
\addlegendentry{Geometry bound}
\addplot[green!45!black,semithick,dashdotted,mark=square*,mark size=1pt,mark repeat=32]
  table[x=db,y=spatial,col sep=comma]{figures/srinr_cdf_noise_0.001.csv};
\addlegendentry{Spatial bound}
\end{axis}
\begin{axis}[
    at={(loweraxis.south west)},anchor=south west,scale only axis,
    width=.835\linewidth,height=4.15cm,
    xmin=-9.3,xmax=11.1,ymin=-.012,ymax=1.04,
    axis x line*=top,axis y line=none,xtick align=inside,
    tick label style={font=\scriptsize},label style={font=\footnotesize},
    xtick={XPOS},xticklabels={XLABELS},
    xlabel={\SINR\ threshold (dB), $\gamma_0=0.1$}
]
\end{axis}
\end{tikzpicture}
"""
    block = block.replace("XPOS", ",".join(f"{x:.8f}" for x in positions))
    block = block.replace("XLABELS", ",".join(f"${x:g}$" for x in high_db))
    (figures/"srinr_cdf.tex").write_text(block)

def save_tex_plots(panels, directory):
    """Render the same comparisons with PGFPlots and Poppler."""
    import subprocess
    from tempfile import TemporaryDirectory

    # Page and panel sizes in PostScript points. Each panel uses a separate
    # table and a separate axis for its noise-specific threshold scale.
    preamble = r"""\documentclass{article}
\usepackage{times,pgfplots}
\usepgfplotslibrary{fillbetween}
\pgfplotsset{compat=1.18}
\begin{document}
\pagestyle{empty}
\pdfhorigin=0pt\pdfvorigin=0pt
"""
    panel_tex = r"""\begin{axis}[
    name=p@id,at={(@left bp,@bottom bp)},anchor=south west,scale only axis,
    width=@width bp,height=@height bp,grid=major,
    xmin=@min,xmax=@max,ymin=-.012,ymax=1.03,xtick distance=@step,
    ytick={0,.2,.4,.6,.8,1},major tick length=2.7bp,tick align=inside,
    tick label style={font=\scriptsize},label style={font=\footnotesize},
    title style={font=\footnotesize,yshift=-3bp},
    xlabel={SrINR threshold $t$ (dB)},ylabel={@ylabel},title={@title},
    grid style={dashed,gray!40,very thin},
    legend style={at={(@loc)},anchor=@anchor,font=\scriptsize,
      draw=black,thin,fill=white,fill opacity=.9,text opacity=1,
      inner sep=2bp},legend cell align=left,legend image post style={scale=.8}]
\addplot[draw=none,name path=low,forget plot] table[x=db,y=infinite_lower]{@id.dat};
\addplot[draw=none,name path=high,forget plot] table[x=db,y=infinite_upper]{@id.dat};
\addplot[blue,fill opacity=.22,forget plot] fill between[of=low and high];
\addplot[blue,semithick,dashed,mark=*,mark size=1bp,mark repeat=25]
  table[x=db,y=empirical]{@id.dat};
\addplot[red,semithick,mark=triangle*,mark size=1.35bp,mark repeat=25]
  table[x=db,y=geometry]{@id.dat};
\addplot[green!50!black,semithick,dashdotted,mark=square*,mark size=1bp,mark repeat=25]
  table[x=db,y=spatial]{@id.dat};
\addplot[black!60,thick,densely dotted] table[x=db,y=no_sic]{@id.dat};
@legend
\end{axis}
"""
    legend = r"\legend{SIC (Monte Carlo),Geometry bound,Spatial bound,Without SIC}"
    keys = "db empirical infinite_lower infinite_upper geometry spatial no_sic".split()
    outputs = []
    with TemporaryDirectory() as work:
        for sweep in (False, True):
            name = "srinr_cdf_" + ("power_sweep" if sweep else "comparison")
            w, h = (522, 334.8) if sweep else (252, 360)
            source = [preamble, rf"\pdfpagewidth={w}bp\pdfpageheight={h}bp",
                      r"\setbox0=\hbox{\begin{tikzpicture}"]
            for i, gamma in enumerate(NOISE_RATIOS):
                for j, hx in enumerate(TARGET_FADING if sweep else [1.]):
                    panel = next(p for p in panels if p["gamma0"] == gamma and p["hx"] == hx)
                    idx = str(3*i + j)
                    np.savetxt(Path(work)/(idx+".dat"), np.column_stack([panel[k] for k in keys]),
                               header=" ".join(keys), comments="", fmt="%.15g")
                    title = rf"$h_x={hx:g}$, $\gamma_0={gamma:g}$"
                    if not sweep:
                        title = ("(a) " if i == 0 else "(b) ") + title
                        if i == 1:
                            title += " (sensitivity case)"
                    fields = dict(id=idx, left=37+164*j, bottom=32+(1-i)*(162 if sweep else 176),
                                  width=144 if sweep else 206, height=119 if sweep else 130,
                                  min=panel["db"][0], max=panel["db"][-1],
                                  step=(1 if sweep else .5) if i == 0 else (5 if sweep else 2),
                                  ylabel="Conditional CDF" if j == 0 else "", title=title,
                                  loc=".03,.96" if i == 0 else ".97,.04",
                                  anchor="north west" if i == 0 else "south east",
                                  legend=legend if not sweep or i == j == 0 else "")
                    code = panel_tex
                    for key, value in fields.items():
                        code = code.replace("@"+key, str(value))
                    source.append(code)
            # Fix the page box independently of the tick labels.
            source.extend([r"\pgfresetboundingbox",
                           rf"\path[use as bounding box] (0,0) rectangle ({w}bp,{h}bp);",
                           r"\end{tikzpicture}}\shipout\box0\end{document}"])
            Path(work, "plot.tex").write_text("\n".join(source))
            run = subprocess.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                                  "-halt-on-error", "plot.tex"], cwd=work, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout[-1800:])
            base = directory / name
            pdf = base.with_suffix(".pdf")
            pdf.write_bytes(Path(work, "plot.pdf").read_bytes())
            subprocess.run(["pdftocairo", "-svg", pdf, base.with_suffix(".svg")], check=True)
            subprocess.run(["pdftocairo", "-singlefile", "-png", "-r", "240", pdf, base], check=True)
            outputs.extend(base.with_suffix(ext) for ext in (".pdf", ".svg", ".png"))
    return outputs

def save_plots(panels, directory, *, tex_plots=False):
    export_pgfplots(panels)
    paths = save_tex_plots(panels, directory) if tex_plots else save_matplotlib(panels, directory)
    return [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            for path in paths]


def save_matplotlib(panels, directory):
    # The supplementary two-panel comparison and power sweep retain separate axes.
    global plt, Line2D, matplotlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    # Figure 5 uses native TeX serif text, boxed axes, dashed grid, blue Monte
    # Carlo curves and red bound curves with markers. Match that visual style.
    plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral"],
                         "mathtext.fontset":"stix","font.size":8,
                         "axes.titlesize":8,"axes.labelsize":8,
                         "xtick.labelsize":7,"ytick.labelsize":7,
                         "pdf.fonttype":42,"ps.fonttype":42})
    paths=[]
    for name,sweep in [("srinr_cdf_comparison",False),("srinr_cdf_power_sweep",True)]:
        if sweep:
            fig,axes=plt.subplots(2,3,figsize=(7.25,4.65))
            for i,gamma in enumerate(NOISE_RATIOS):
                for j,hx in enumerate(TARGET_FADING):
                    panel=next(p for p in panels if p["gamma0"]==gamma and p["hx"]==hx)
                    ax=axes[i,j]; draw_panel(ax,panel,legend=(i==0 and j==0))
                    ax.set_title(rf"$h_x={hx:g}$, $\gamma_0={gamma:g}$")
                    if j>0:
                        ax.set_ylabel("")
            fig.subplots_adjust(left=.075,right=.985,top=.94,bottom=.10,hspace=.38,wspace=.28)
        else:
            fig,axes=plt.subplots(2,1,figsize=(3.5,5.0))
            for i,(ax,gamma) in enumerate(zip(axes,NOISE_RATIOS)):
                panel=next(p for p in panels if p["gamma0"]==gamma and p["hx"]==1.)
                draw_panel(ax,panel,legend=True)
                suffix=" (sensitivity case)" if gamma != .1 else ""
                ax.set_title(rf"({chr(97+i)}) $h_x=1$, $\gamma_0={gamma:g}$"+suffix)
            fig.subplots_adjust(left=.17,right=.98,top=.95,bottom=.085,hspace=.40)
        for extension in ["png","pdf","svg"]:
            path=directory/f"{name}.{extension}"
            fig.savefig(path,dpi=240,facecolor="white")
            paths.append(path)
        plt.close(fig)
    return paths

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-plots", action="store_true",
                        help="Use pdflatex and pdftocairo for supplementary plots instead of Matplotlib")
    parser.add_argument("--manuscript-only", action="store_true",
                        help="Recreate the merged native LaTeX plot from the saved CDF grids")
    parser.add_argument("--plots-only",action="store_true",
                        help="Restyle existing CDF data without resampling fading or evaluating bounds")
    parser.add_argument("--trials",type=int,default=200000)
    parser.add_argument("--radius",type=float,default=120.0)
    parser.add_argument("--seed",type=int,default=20261124)
    parser.add_argument("--batch-size",type=int,default=2048)
    parser.add_argument("--count-terms",type=int,default=8192)
    parser.add_argument("--output",type=Path,default=ROOT/"simulations"/"srinr_cdf")
    args=parser.parse_args()
    assert args.trials>0 and args.radius>2*SPACING
    args.output.mkdir(parents=True,exist_ok=True)
    if args.manuscript_only:
        export_pgfplots(load_plot_panels(args.output))
        print("Verified both CDF grids and regenerated the single dual-scale plot.")
        return
    if args.plots_only:
        panels=load_plot_panels(args.output)
        outputs=save_plots(panels,args.output,tex_plots=args.tex_plots)
        print(json.dumps(dict(plots_only=True,figure_files=outputs),indent=2))
        return
    points,radii,target=triangular_geometry(args.radius)
    other_radii=radii[~target]
    powers=TARGET_FADING*np.maximum(1,PARAMETERS['C']*TARGET_RADIUS)**(-PARAMETERS['beta'])
    print(f"Geometry: {len(radii)} transmitters in {args.radius:g} m; target excluded from {len(other_radii)} interferers.",flush=True)
    tail=outer_tail_control(PARAMETERS,args.radius,epsilon=1e-4)
    alpha=.01
    dkw=math.sqrt(math.log(2*len(powers)/alpha)/(2*args.trials))
    residual,half,uncancelled,sampling=sample_interference(
        other_radii,powers,args.trials,args.seed,args.batch_size,args.radius)
    sorted_no_sic=np.sort(uncancelled)
    panels=[]; exponent_diagnostics=[]
    b_grid=np.r_[0.,np.geomspace(1e-7,120.,1201)]
    for j,(p,hx) in enumerate(zip(powers,TARGET_FADING)):
        print(f"Computing Chernoff exponents for p={p:.8g} ...",flush=True)
        cumulants=exponents(b_grid,float(p),PARAMETERS,other_radii,TARGET_RADIUS,
                            cutoff_radius=args.radius,count_terms=args.count_terms)
        sorted_i=np.sort(residual[j]); sorted_half=np.sort(half[j])
        for gamma in NOISE_RATIOS:
            panels.append(build_panel(float(p),float(hx),gamma,sorted_i,sorted_half,
                                      sorted_no_sic,b_grid,cumulants,dkw,tail['delta'],1e-4))
        exponent_diagnostics.append(dict(p=float(p),count_terms=int(cumulants['count_terms']),
            maximum_count_tail_upper=float(np.max(cumulants['count_tail_upper'])),
            maximum_count_tail_bracket_width=float(np.max(cumulants['count_tail_upper']-cumulants['count_tail_lower'])),
            maximum_geometry_tail_upper=float(np.max(cumulants['geometry_tail_upper']))))
        with (args.output/f"exponents_h{hx:g}.csv").open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['b=z*p','z','spatial_log_MGF_upper','geometry_log_MGF_upper','spatial_tail_lower','spatial_tail_upper'])
            writer.writerows(zip(b_grid,b_grid/p,cumulants['count'],cumulants['geometry'],
                                 cumulants['count_tail_lower'],cumulants['count_tail_upper']))
    with (args.output/'cdf_data.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['target_fading_hx','p','gamma0','threshold_db','threshold_linear',
                         'empirical_sic_cdf','infinite_cdf_lower_99','infinite_cdf_upper_99',
                         'proposed_spatial_upper_bound','geometry_chernoff_upper_bound','empirical_no_sic_cdf',
                         'log_spatial_upper_bound','log_geometry_upper_bound'])
        for panel in panels:
            for i,t in enumerate(panel['threshold']):
                writer.writerow([panel['hx'],panel['p'],panel['gamma0'],panel['db'][i],t,
                                 panel['empirical'][i],panel['infinite_lower'][i],panel['infinite_upper'][i],
                                 csv_bound(panel['spatial'][i],panel['spatial_log'][i]),
                                 csv_bound(panel['geometry'][i],panel['geometry_log'][i]),panel['no_sic'][i],
                                 panel['spatial_log'][i],panel['geometry_log'][i]])
    with (args.output/'geometry.csv').open('w',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['x_m','y_m','radius_m','is_target'])
        writer.writerows((x,y,r,int(t)) for (x,y),r,t in zip(points,radii,target))
    outputs=save_plots(panels,args.output,tex_plots=args.tex_plots)
    report=dict(
        status='passed',parameters=PARAMETERS,spacing_m=SPACING,target_location_m=[3.,0.],
        target_fading_values=TARGET_FADING.tolist(),target_normalized_powers=powers.tolist(),
        noise_ratios=NOISE_RATIOS,noise_note='0.1 is the manuscript setting; 0.001 is a labeled sensitivity case.',
        conditioning='Frozen triangular geometry and fixed Px; only other users have resampled iid Exp(1) power fading.',
        meaning='Ideal virtual post-cancellation SrINR p/(gamma0+sum_{w!=x} h_w ell(r_w) 1{h_w ell(r_w)<p}); not successful decoding of the whole SIC prefix.',
        network='Infinite triangular lattice translated by (3,0); marks simulated inside the disk, omitted interference controlled analytically.',
        finite_radius_m=args.radius,finite_transmitters=len(radii),simulated_interferers=len(other_radii),
        trials=args.trials,seed=args.seed,batch_size=args.batch_size,sampling=sampling,
        outer_tail_control=tail,
        monte_carlo=dict(method='DKW with union bound over three target-power conditions; the same CDF sample handles both noise values.',
                         simultaneous_confidence=1-alpha,dkw_margin=dkw,tail_probability=1e-4),
        optimization=dict(variable='b=z*p',minimum_positive_b=float(b_grid[1]),maximum_b=float(b_grid[-1]),
                          grid_size=len(b_grid),zero_parameter_included=True,
                          note='A finite minimum of valid Chernoff bounds is still an upper bound. Refinement diagnostics compare nested grids; no continuous optimizer is claimed.'),
        spatial_exponent='Exact truncated log kernel, least non-increasing majorant, integer radial slots with target slot omitted. Analytic positive upper bound on the infinite series tail.',
        geometry_exponent='Exact truncated log transform inside the disk and exponential-mark tail outside, taking the minimum with the spatial bound.',
        tail_moments='For ell and ell squared, add the continuous term to the smaller boundary mass of A(r) and sigma+2*rho*r, weighted by the corresponding path loss power. The radial-slot remainder has no boundary term.',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__), Path(__file__).with_name('srinr_cdf_bounds.py'),
                        Path(__file__).with_name('check_exact_sic_bound.py'),
                        Path(__file__).with_name('check_gamma_bound.py')]},
        versions=dict(python=platform.python_version(),numpy=np.__version__,
                      plot_backend='PGFPlots via pdflatex and pdftocairo' if args.tex_plots
                      else 'Matplotlib '+matplotlib.__version__),
        exponent_diagnostics=exponent_diagnostics,panel_summaries=[p['summary'] for p in panels],
        checks=['Ball and ring counts for all intervals in the finite disk, including tied distances',
                'Exact strict received-power cutoff; target absent from interference',
                'Same-mark SIC interference never exceeds uncancelled interference',
                'Half-window interference never exceeds full-window interference',
                'Empirical CDF lies below both upper bounds within simultaneous DKW margin',
                'CDF bounds monotone and equal one at the noise-only ceiling',
                'Significant optimizer minima do not occur at the maximum b grid point'],
        numerical_scope='Reproducible floating-point evaluation and Monte Carlo validation, not interval-arithmetic certification or a physical receiver experiment.',
        figure_files=outputs)
    (args.output/'simulation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),tail_delta=tail['delta'],dkw_margin=dkw,
                          panels=report['panel_summaries']),indent=2),flush=True)


if __name__=='__main__':
    main()
