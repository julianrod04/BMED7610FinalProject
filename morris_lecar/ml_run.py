"""Cached, parallel runs of (simulate + analyze) over stimulus conditions."""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import ml_analysis
import ml_sim

CACHE = os.path.join(ml_sim.HERE, "cache")
DEFAULTS = dict(c=0.3, tau=5.0, n_cells=100, tstop=180100.0, seed=1, dt=0.025, betaw=0.0, model="ml")
PILOT = dict(c=0.0, n_cells=16, tstop=20200.0)  # short runs used to find the mean for a target rate
BURN = 200.0  # ms dropped at the start: detector cells all fire one spike at onset


def _path(p):
    name = "_".join(f"{k}{p[k]:g}" for k in ("mu", "sigma2", "c", "tau", "n_cells", "tstop", "seed", "dt"))
    if p["model"] != "ml":
        name += "_" + p["model"]
    elif p["betaw"]:
        name += f"_betaw{p['betaw']:g}"
    return os.path.join(CACHE, name + ".npz")


def _load(path):
    with np.load(path) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}


def run(mu, sigma2, **kw):
    """Simulate one condition of identical cells and return its statistics (see ml_analysis.analyze).

    Results are cached in cache/ keyed by all parameters.
    """
    p = dict(DEFAULTS, mu=float(mu), sigma2=float(sigma2), **kw)
    path = _path(p)
    if os.path.exists(path):
        out = _load(path)  # the prediction is recomputed from the stored STA, so a fix to it needs no new simulation
        return {**p, **out, **ml_analysis.prediction(out["sta"], out["rate"], p["c"], out["A"])}
    spikes = [s[s >= BURN] for s in ml_sim.simulate(**p)]
    out = dict(p, **ml_analysis.analyze(spikes, p["c"], p["seed"], p["tstop"]))
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, **out)
    return out


def _pop_path(p):
    return os.path.join(CACHE, f"pop_{p['label']}_c{p['c']:g}_tstop{p['tstop']:g}_seed{p['seed']:g}.npz")


def population(label, mu, sigma2, betaw, c, tstop=1800200.0, seed=1):
    """Spike trains of a population whose cells may differ (one mu, sigma2, betaw per cell).

    Cached by label, c, tstop and seed. Returns dict(spikes=[...], rate and sta per cell,
    cg = correlogram of every pair (see ml_analysis.pair_correlograms), ...).
    """
    cells = dict(mu=np.asarray(mu, float), sigma2=np.asarray(sigma2, float), betaw=np.asarray(betaw, float))
    p = dict(label=label, c=float(c), tstop=float(tstop), seed=seed)
    path = _pop_path(p)
    if os.path.exists(path):
        out = _load(path)
        if all(np.array_equal(out[k], v) for k, v in cells.items()):
            out["spikes"] = np.split(out.pop("times"), np.cumsum(out.pop("counts"))[:-1])
            return out
    n = len(cells["mu"])
    spikes = [s[s >= BURN] for s in ml_sim.simulate(c=c, n_cells=n, tstop=tstop, seed=seed, **cells)]
    out = dict(p, **cells, rate=np.array([len(s) for s in spikes]) / tstop * 1e3,
               sta=ml_analysis.spike_triggered_average(spikes, c, seed, tstop, per_cell=True),
               cg=ml_analysis.pair_correlograms(ml_analysis.bin_spikes(spikes, tstop)))
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, **out, times=np.concatenate(spikes), counts=[len(s) for s in spikes])
    return dict(out, spikes=spikes)


run.path = lambda kw: _path(dict(DEFAULTS, **kw))
population.path = lambda kw: _pop_path(dict(dict(tstop=1800200.0, seed=1), **kw))


def _call(fn, kw):
    fn(**kw)


def sweep(conditions, workers=None, fn=run, **common):
    """Run a list of dicts (arguments of `fn`: run or population) in parallel; results in order.

    With the default fn=run each dict needs at least mu and sigma2.
    """
    jobs = [dict(common, **cond) for cond in conditions]
    todo = {fn.path(kw): kw for kw in jobs if not os.path.exists(fn.path(kw))}  # one job per missing file
    if todo:
        workers = min(len(todo), workers or max(1, (os.cpu_count() or 2) - 2))
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(_call, fn, kw) for kw in todo.values()]
            for done, fut in enumerate(as_completed(futures), 1):
                fut.result()
                print(f"\r{done}/{len(todo)} simulations done", end="", flush=True)
        print()
    return [fn(**kw) for kw in jobs]


def column(results, key):
    return np.array([r[key] for r in results])


def tune(specs, lo=-200.0, hi=900.0, workers=None):
    """Input mean (pA) at which each cell fires at its target rate.

    specs: list of dict(rate=Hz, sigma2=..., betaw=..., model=...). Found by bracketing on short
    c = 0 runs (PILOT, cached): a 50 pA grid, refined twice. nan where the rate is out of reach.
    """
    cell = [{k: v for k, v in s.items() if k != "rate"} for s in specs]
    target = np.array([s["rate"] for s in specs], float)
    a, b = np.full(len(specs), lo), np.full(len(specs), hi)
    for n in (int((hi - lo) / 50) + 1, 6, 6):
        mus = np.round(np.linspace(a, b, n, axis=1), 1)
        nu = column(sweep([dict(cl, mu=m) for cl, row in zip(cell, mus) for m in row], workers, **PILOT), "rate")
        nu = np.maximum.accumulate(nu.reshape(mus.shape), axis=1)
        k = np.clip([np.searchsorted(f, r) for f, r in zip(nu, target)], 1, n - 1)
        i = np.arange(len(specs))
        ok = (nu[:, 0] < target) & (target <= nu[:, -1]) if n > 6 else ok
        a, b, fa, fb = mus[i, k - 1], mus[i, k], nu[i, k - 1], nu[i, k]
    mu = a + (b - a) * np.clip((target - fa) / np.maximum(fb - fa, 1e-9), 0, 1)
    return np.where(ok, np.round(mu, 1), np.nan)
