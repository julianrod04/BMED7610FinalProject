"""Morris-Lecar cells (and the paper's low-sodium HH) driven by correlated OU noise, in NEURON.

Python 3 port of https://github.com/shhong/correlation (Hong et al. 2012, J Neurosci).
Units follow the paper: mu in pA, sigma2 in pA^2, times in ms.
"""
import os
import subprocess
import sys
from functools import lru_cache

import numpy as np

os.environ.setdefault("NEURON_MODULE_OPTIONS", "-nogui")

HERE = os.path.dirname(os.path.abspath(__file__))
FS = 5.0  # stimulus sampling rate (samples/ms) = 5 kHz, as in the paper
_h = None


def neuron_h():
    """Import NEURON, compiling/loading mods/*.mod on first use."""
    global _h
    if _h is None:
        import platform
        lib = os.path.join(HERE, platform.machine(), "libnrnmech.dylib")
        if not os.path.exists(lib) and not os.path.exists(lib.replace(".dylib", ".so")):
            nrnivmodl = os.path.join(os.path.dirname(sys.executable), "nrnivmodl")
            subprocess.run([nrnivmodl, "mods"], cwd=HERE, check=True, capture_output=True)
        import neuron
        from neuron import h
        if not hasattr(h, "CIClamp"):  # not auto-loaded from the cwd
            neuron.load_mechanisms(HERE)
        _h = h
    return _h


@lru_cache(maxsize=1)
def _common_noise(seed, n):
    return np.random.default_rng([seed, 0]).standard_normal(n)


def white_noise(seed, cell, c, n):
    """Unit-variance white noise for one cell: sqrt(c)*common + sqrt(1-c)*independent.

    The common part depends only on `seed`, so all cells (and all conditions run
    with the same seed) share it.
    """
    own = np.random.default_rng([seed, cell + 1]).standard_normal(n)
    return np.sqrt(c) * _common_noise(seed, n) + np.sqrt(1 - c) * own


def make_cell(h, name="soma", model="ml", betaw=0.0):
    """Single-compartment cell, area 1000 um^2 (templates L1ML / L1HHLS in the original repo).

    model "ml": Morris-Lecar; betaw = 0 is the integrator, lower values move it toward
    coincidence detection (Prescott et al. 2008). model "hh": the authors' low-sodium HH.
    """
    soma = h.Section(name=name)
    soma.diam = 25
    soma.L = 40 / np.pi
    if model == "hh":
        soma.insert("hh")
        soma(0.5).hh.gnabar = 0.079  # S/cm2, as in the authors' code
        soma(0.5).hh.gkbar = 0.041
    else:
        soma.cm = 2
        soma.insert("ml")
        soma.ek = -100
        soma.ena = 50
        soma(0.5).ml.betaw = betaw
    return soma


def simulate(mu, sigma2, c=0.3, tau=5.0, n_cells=100, tstop=180100.0, seed=1,
             dt=0.025, record=0, ml=None, betaw=0.0, model="ml"):
    """Run n_cells neurons sharing a fraction c of their noisy input.

    mu, sigma2 and betaw may be one value or one per cell (a mixed population).
    Returns a list of spike-time arrays (ms). If record > 0, also returns
    (t, v, i): voltage (mV) and injected current (pA) of the first `record` cells.
    `ml` is an optional dict of other ML mechanism parameters to override.
    """
    h = neuron_h()
    mu, sigma, betaw = (np.broadcast_to(np.asarray(x, float), n_cells)
                        for x in (mu, np.sqrt(sigma2), (ml or {}).get("betaw", betaw)))
    h.usetable_ml = 0 if ml or betaw.any() else 1  # the mod's rate table ignores parameter changes
    n = int(tstop * FS)
    cells, keep, spikes, vrec, irec = [], [], [], [], []
    for k in range(n_cells):
        soma = make_cell(h, f"soma{k}", model, betaw[k])
        for name, val in (ml or {}).items():
            setattr(soma(0.5).ml, name, val)
        stim = h.CIClamp(soma(0.5))  # OU filter: n' = -n/tcorr + gain*amp, i = n + mu
        stim.tcorr = tau
        stim.mu = mu[k] * 1e-3  # pA -> nA
        stim.gain = sigma[k] * 1e-3 * np.sqrt(2 * FS / tau)
        vec = h.Vector(white_noise(seed, k, c, n))
        vec.play(stim._ref_amp, 1 / FS)
        apc = h.APCount(soma(0.5))
        apc.thresh = -10
        ts = h.Vector()
        apc.record(ts)
        spikes.append(ts)
        if k < record:
            vrec.append(h.Vector().record(soma(0.5)._ref_v, 1 / FS))
            irec.append(h.Vector().record(stim._ref_i, 1 / FS))
        cells.append(soma)
        keep.append((stim, vec, apc))

    h.dt = dt
    pc = h.ParallelContext()
    pc.set_maxstep(10)
    h.finitialize(-65)
    pc.psolve(tstop)

    out = [np.array(s) for s in spikes]
    if record:
        v = np.array([np.array(x) for x in vrec])
        i = np.array([np.array(x) for x in irec]) * 1e3
        return out, (np.arange(v.shape[1]) / FS, v, i)
    return out
