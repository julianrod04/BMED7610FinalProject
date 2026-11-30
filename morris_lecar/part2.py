"""Part 2: one Morris-Lecar family (betaw) from integrator to coincidence detector.

Hong et al. 2012 compared two endpoints. Here the same measurements are applied to the two
endpoints, to cells in between, and to a population that mixes them.
Each function returns cached results and runs the simulations first if they are missing;
`python part2.py` runs everything. Units: pA, pA^2, ms, Hz.
"""
import numpy as np

import ml_analysis as A
from ml_run import column, population, sweep, tune

SCALE = dict(n_cells=100, tstop=180100.0)  # as in the paper: 100 cells x 180 s per condition
RATE = 11.0  # Hz, the firing rate of the Linaro et al. 2019 recordings
SD = 250.0  # noise SD (pA) given to every cell when cells are compared or mixed
BETAS = [0.0, -10.0, -15.0, -18.0, -21.0, -23.0, -25.0]  # integrator ... detector
SDS = [20.0, 50.0, 100.0, 150.0, 250.0, 350.0]
RATES = [2.0, 4.0, 7.0, 11.0, 16.0, 24.0]
CS = [0.1, 0.2, 0.3, 0.4, 0.5]
CS_POP = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]  # as in the FT population experiment
NS = [2, 5, 10, 20]
WINDOWS = [5, 10, 20, 40, 80, 160, 200]  # counting windows (ms); 40 as in Linaro, 200 as in Hong

# ---------------------------------------------------------------- stage 1: the two endpoints
# cell: model parameters. s2: low and high input variance (Fig. 3). mu3: range of means for each.
# mu4: means for Fig. 4 (at the low variance, HH at 1000). s5: variances for Fig. 5.
ENDPOINTS = {
    "ML integrator": dict(cell=dict(betaw=0.0), s2=(100.0, 400.0), mu3=((350, 384), (330, 400)), s4=100.0,
                          mu4=np.linspace(345, 375, 12), s5=np.linspace(100, 400, 10),
                          fi=(np.arange(340, 401, 4), np.linspace(0, 400, 9))),
    "ML detector": dict(cell=dict(betaw=-25.0), s2=(250.0 ** 2, 350.0 ** 2), mu3=((0, 1300), (-200, 1400)),
                        s4=250.0 ** 2, mu4=np.linspace(200, 900, 8), s5=np.linspace(250, 350, 6) ** 2,
                        fi=(np.arange(-200, 1401, 100), np.arange(0, 351, 50) ** 2)),
    "HH (paper)": dict(cell=dict(model="hh"), s2=(520.0, 2000.0), mu3=((-100, 45), (-150, 160)), s4=1000.0,
                       mu4=np.linspace(-75, 200, 12), s5=np.linspace(520, 2000, 6),
                       fi=(np.arange(-150, 201, 25), np.linspace(0, 2000, 9))),
}


def fi(name):
    """Fig. 2A: firing rate for each (mean, variance); returns (means, variances, rates)."""
    e = ENDPOINTS[name]
    mus, s2s = e["fi"]
    r = sweep([dict(mu=m, sigma2=s, c=0.0) for m in mus for s in s2s], n_cells=20, tstop=20100.0, **e["cell"])
    return mus, s2s, column(r, "rate").reshape(len(mus), len(s2s))


def fig3(name, c=0.3):
    """Fig. 3: results along the input mean at low and high variance."""
    e = ENDPOINTS[name]
    return [sweep([dict(mu=m, sigma2=s, c=c) for m in np.linspace(*mu, 20)], **e["cell"], **SCALE)
            for s, mu in zip(e["s2"], e["mu3"])]


def fig4(name):
    """Fig. 4: results[i][j] for mean mu4[i] and input correlation CS[j]."""
    e = ENDPOINTS[name]
    r = sweep([dict(mu=m, sigma2=e["s4"], c=c) for m in e["mu4"] for c in CS], **e["cell"], **SCALE)
    return [r[i:i + len(CS)] for i in range(0, len(r), len(CS))]


def fig5(name, c=0.5):
    """Fig. 5: results over means and variances at c = 0.5."""
    e = ENDPOINTS[name]
    return sweep([dict(mu=m, sigma2=s, c=c) for m in e["mu4"] for s in e["s5"]], **e["cell"], **SCALE)


# ---------------------------------------------------------------- stage 2: cells in between
def at_rate(cells, c=0.3):
    """Paper-scale result for each cell = dict(betaw=, sigma2=, rate=), its mean set for that rate.

    None where the cell cannot fire at that rate.
    """
    mu = tune(cells)
    res = iter(sweep([dict(betaw=k["betaw"], sigma2=k["sigma2"], mu=m) for k, m in zip(cells, mu) if m == m],
                     c=c, **SCALE))
    return [next(res) if m == m else None for m in mu]


def grid():
    """Every betaw at every noise level, all at RATE: results[i][j] for BETAS[i], SDS[j]."""
    r = at_rate([dict(betaw=b, sigma2=s ** 2, rate=RATE) for b in BETAS for s in SDS])
    return [r[i:i + len(SDS)] for i in range(0, len(r), len(SDS))]


def rate_sweeps(cells):
    """Fig. 3B for each cell = (betaw, noise SD): its results at each of RATES it can reach."""
    r = at_rate([dict(betaw=b, sigma2=s ** 2, rate=rate) for b, s in cells for rate in RATES])
    return [[x for x in r[i:i + len(RATES)] if x] for i in range(0, len(r), len(RATES))]


# (betaw, noise SD): the input means (pA) between which the cell goes from about 2 Hz to 24 Hz, or to its ceiling
MEANS = {(0.0, SD): (-115, 160), (-18.0, SD): (-55, 240), (-21.0, SD): (15, 355), (-23.0, SD): (110, 545),
         (-25.0, SD): (200, 900),  # the detector of stage 1, same grid as its Fig. 4
         (-21.0, 100.0): (470, 760), (-21.0, 150.0): (280, 560), (-21.0, 350.0): (-200, 210)}


def mean_grid(betaw, sd=SD, n=8):
    """Fig. 4A for a cell in between: results[i][j] for the i-th of n input means and input correlation CS[j]."""
    r = sweep([dict(mu=m, sigma2=sd ** 2, c=c) for m in np.linspace(*MEANS[betaw, sd], n) for c in CS], betaw=betaw, **SCALE)
    return [r[i:i + len(CS)] for i in range(0, len(r), len(CS))]


def sensitivity(results, step=0.2):
    """Rate sensitivity to the input mean and to the input SD (Hz/pA) at each result's operating
    point, by central differences of +-step*SD on c = 0 runs. Their ratio places a cell between
    integrator (mean-driven) and detector (fluctuation-driven), as in the paper's Fig. 7.
    """
    jobs, d = [], []
    for r in results:
        sd = np.sqrt(r["sigma2"])
        d.append(step * sd)
        jobs += [dict(mu=r["mu"] + m, sigma2=(sd + s) ** 2, betaw=r["betaw"])
                 for m, s in ((d[-1], 0), (-d[-1], 0), (0, d[-1]), (0, -d[-1]))]
    nu = column(sweep(jobs, c=0.0, n_cells=40, tstop=60200.0), "rate").reshape(-1, 4)
    return (nu[:, 0] - nu[:, 1]) / (2 * np.array(d)), (nu[:, 2] - nu[:, 3]) / (2 * np.array(d))


# ---------------------------------------------------------------- populations (stages 1, 3, 4)
TYPES = [0.0, -18.0, -21.0, -23.0, -25.0]  # betaw of the cell types in the mixed population
PER_TYPE = 4
POPS = {  # label: (betaw of each cell, noise SD)
    "integrator": ([0.0] * 20, 10.0),
    "detector": ([-25.0] * 20, SD),
    "mixed": (np.repeat(TYPES, PER_TYPE), SD),
}


def pop(label, rate=RATE, seed=1, cs=CS_POP):
    """A 20-cell population at each input correlation in cs, every cell firing near `rate`."""
    betaw, sd = POPS[label]
    types = sorted(set(betaw), reverse=True)
    mu = dict(zip(types, tune([dict(betaw=b, sigma2=sd ** 2, rate=rate) for b in types])))
    return sweep([dict(c=c) for c in cs], fn=population, label=f"{label}{rate:g}", seed=seed,
                 mu=[mu[b] for b in betaw], sigma2=np.full(len(betaw), sd ** 2), betaw=betaw)


def trial_corr(p, n_trials=12, T=200):
    """Count-correlation matrix of each of n_trials equal pieces of a population run."""
    x = A.bin_spikes(p["spikes"], p["tstop"])
    return np.array([A.count_corr(A.pair_correlograms(piece), T) for piece in np.array_split(x, n_trials, axis=1)])


def by_type(M, betaw):
    """Average a cell-by-cell matrix (last two axes) over the pairs of each two cell types."""
    types = sorted(set(betaw), reverse=True)
    out = np.empty(M.shape[:-2] + (len(types), len(types)))
    off = ~np.eye(len(betaw), dtype=bool)
    for i, a in enumerate(types):
        for j, b in enumerate(types):
            pick = np.outer(np.equal(betaw, a), np.equal(betaw, b)) & off
            out[..., i, j] = M[..., pick].mean(axis=-1)
    return out


def subset_mean(M, n):
    """Mean pairwise value among the first n cells (last two axes of M)."""
    return M[..., :n, :n][..., ~np.eye(n, dtype=bool)].mean(axis=-1)


def decode(rho, cal_c, cal_rho):
    """Read the input correlation off a curve rho(c) (kept increasing): Fig. 4A used backwards."""
    return np.interp(rho, np.maximum.accumulate(cal_rho), cal_c)


if __name__ == "__main__":
    for name in ENDPOINTS:
        print(name, flush=True)
        fi(name), fig3(name), fig4(name)
        if name.startswith("ML"):
            fig5(name)
    print("in between", flush=True)
    g = grid()
    sensitivity([r for row in g for r in row if r])
    rate_sweeps([(b, SD) for b in BETAS] + [(-21.0, s) for s in SDS])
    for cell in MEANS:
        mean_grid(*cell)
    print("populations", flush=True)
    pop("integrator"), pop("detector")
    for rate in (4.0, 7.0, RATE):
        for seed in (1, 2):
            pop("mixed", rate, seed)
