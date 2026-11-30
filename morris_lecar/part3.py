"""Part 3: the measurements of Parts 1-2 applied to recordings.

Linaro, Ocker, Doiron & Giugliano 2019 (J Neurosci 39:7648; data: figshare 7241144, CC BY 4.0)
recorded layer-5 cells one at a time, 100 trials of 1 s per input correlation c. Trial k had the
same common noise in every cell, so trial k of cell A with trial k of cell B is a pair with input
correlation c ("virtual pair"). Pyramidal cells (PYR) got a noisy current, PV and SOM interneurons
a noisy conductance with other common noise, so PYR cannot be paired with interneurons.
The stimulus itself is not in the files: only measurements made on spikes alone apply.

A second experiment of the same study (`variable_f_cells`; `python fetch_linaro.py traces` puts it
in data/) gave each of 60 cells 1-7 input levels, hence firing rates, at one c: see load_rates.
For 12 of those cells every trial is there as a raw file with the injected noise: see sta.
Units: ms, Hz.
"""
import os

import numpy as np
import scipy.io as sio
from scipy.fft import irfft, next_fast_len, rfft

import ml_analysis as A

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "variable_c_cells")
DATA_RATE = os.path.join(HERE, "data", "variable_f_cells")
C_RATE = 0.5  # input correlation of the rate experiment (Linaro et al.)
TRIAL = 1000  # ms analysed per trial (the first 100 ms after onset are already removed)
GROUPS = {"PYR": ("PYR",), "INT": ("PV", "SOM")}  # cells that share common noise
WINDOWS = [5, 10, 20, 40, 80, 160, 200]  # counting windows (ms), as in part2


def _binary(trials):
    """Spike times (s) of each trial -> (trials, TRIAL) array of 0/1 in 1 ms bins."""
    b = np.zeros((len(trials), TRIAL))
    for k, s in enumerate(trials):
        idx = (np.atleast_1d(s) * 1e3).astype(int)
        b[k, idx[idx < TRIAL]] = 1
    return b


def _mat(f, name):
    return sio.loadmat(f, squeeze_me=True, spmatrix=False, variable_names=[name])[name]


def _cells(root):
    """(folder name, cell type, {condition folder: .mat path}) of every cell under root."""
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.exists(os.path.join(d, "CELL_TYPE")):
            continue
        with open(os.path.join(d, "CELL_TYPE")) as f:
            typ = f.read().strip()
        files = {cc: os.path.join(d, "correlations", cc, "correlations.mat") for cc in sorted(os.listdir(os.path.join(d, "correlations")))}
        yield name, typ, {cc: f for cc, f in files.items() if cc.isdigit() and os.path.exists(f)}


def load(root=DATA):
    """List of cells: dict(id=, type='PYR'|'PV'|'SOM', x={c: (trials, TRIAL) array of 0/1 in 1 ms bins},
    file={c: path of the authors' .mat file})."""
    cells = []
    for name, typ, files in _cells(root):  # "03_bis", a repeated block of one cell, is not a digit folder: not used
        cs = {int(cc) / 10 ** (len(cc) - 1): f for cc, f in files.items()}  # "015" -> 0.15, "10" -> 1.0
        cells.append(dict(id=name, type=typ, x={c: _binary(_mat(f, "spiketimes")) for c, f in cs.items()}, file=cs))
    return cells


def group(cells, name):
    """Cells of one group (see GROUPS), ordered by type, and the input correlations they all have."""
    g = [k for t in GROUPS[name] for k in cells if k["type"] == t]
    return g, sorted(set.intersection(*(set(k["x"]) for k in g)))


def trial_correlogram(xi, xj):
    """Mean of x_i(s) x_j(s + lag) over trials on A.LAGS, in (spikes/ms)^2.

    The same product taken between neighbouring trials (k with k+-1), which share no input, is
    subtracted: the trial version of the shift predictor of Hong et al., and the correction that
    Linaro et al. apply to their spike counts.
    """
    K = min(len(xi), len(xj))
    nfft = next_fast_len(TRIAL + A.L + 1, real=True)
    Fi, Fj = rfft(xi[:K], nfft), rfft(xj[:K], nfft)
    Fj = Fj - 0.5 * (np.roll(Fj, 1, axis=0) + np.roll(Fj, -1, axis=0))
    r = irfft((np.conj(Fi) * Fj).sum(axis=0), nfft)
    return r[A.LAGS % nfft] / (K * (TRIAL - np.abs(A.LAGS)))


def correlograms(cells, c):
    """out[i, j] = correlogram of cells i and j at input correlation c (auto-correlogram for i = j).

    Same layout as ml_analysis.pair_correlograms, so A.count_cov and A.count_corr apply unchanged.
    """
    n = len(cells)
    out = np.empty((n, n, len(A.LAGS)))
    for i in range(n):
        for j in range(i, n):
            out[i, j] = trial_correlogram(cells[i]["x"][c], cells[j]["x"][c])
            out[j, i] = out[i, j][::-1]
    return out


def rates(cells, c):
    """Firing rate (Hz) of each cell at input correlation c."""
    return np.array([k["x"][c].mean() * 1e3 for k in cells])


def isi_cv(x):
    """Coefficient of variation of the interspike intervals within trials (x: trials by bins)."""
    isi = np.concatenate([np.diff(np.nonzero(t)[0]) for t in x])
    return isi.std() / isi.mean()


def authors_corr(cells, c):
    """Count-correlation matrix as Linaro et al. computed it: their stored counts (40 ms windows
    sliding in 1.2 ms steps) and their formula, with the next trial as the shuffle."""
    n = []
    for k in cells:
        m = sio.loadmat(k["file"][c], squeeze_me=True, spmatrix=False, variable_names=["n"])["n"]
        n.append(np.asarray(m.todense() if hasattr(m, "todense") else m, float))

    def cov(a, b):
        K = min(len(a), len(b))
        return np.mean(a[:K] * b[:K] - a[:K] * np.roll(b[:K], -1, axis=0))

    C = np.array([[cov(a, b) for b in n] for a in n])
    return C / np.sqrt(np.outer(np.diag(C), np.diag(C)))


def pairs(cells, a, b):
    """Index arrays (i, j) of all pairs with one cell of type a and one of type b, i != j."""
    t = np.array([k["type"] for k in cells])
    pick = np.outer(t == a, t == b)
    return np.nonzero(np.triu(pick, 1) if a == b else pick)


PAIR_TYPES = {"PYR × PYR": ("PYR", "PYR", "PYR"), "PV × PV": ("INT", "PV", "PV"),  # label: (group, type, type)
              "SOM × SOM": ("INT", "SOM", "SOM"), "PV × SOM": ("INT", "PV", "SOM")}


def measure(cells):
    """Correlograms and rates of both groups at every input correlation:
    {group: dict(cells=, cs=, cg={c: correlograms}, rate={c: rates})}."""
    out = {}
    for name in GROUPS:
        g, cs = group(cells, name)
        out[name] = dict(cells=g, cs=cs, cg={c: correlograms(g, c) for c in cs}, rate={c: rates(g, c) for c in cs})
    return out


def per_pair(rec, label, f):
    """A statistic of every pair of one type at every c: (cs, values[c, pair]).

    f(correlograms, rates) -> cell-by-cell matrix, e.g. lambda cg, r: A.count_corr(cg, 40).
    """
    name, a, b = PAIR_TYPES[label]
    i, j = pairs(rec[name]["cells"], a, b)
    return np.array(rec[name]["cs"]), np.array([f(rec[name]["cg"][c], rec[name]["rate"][c])[i, j] for c in rec[name]["cs"]])


def share_within(cg, T=200):
    """Share of the count covariance in T ms windows that comes from lags within +-m ms, m = 0..T-1.

    At m = 2 this is the paper's Fig. 5C test: 1 - (covariance with +-2 ms left out) / (all of it).
    """
    w = np.maximum(T - np.abs(A.LAGS), 0) * cg
    return np.array([w[np.abs(A.LAGS) <= m].sum() for m in range(T)]) / w.sum()


def fano(cg, rate, T):
    """Fano factor (count variance / mean count) of each cell in T ms windows, from its auto-correlogram."""
    return np.diagonal(A.count_cov(cg, T)) / (rate * 1e-3 * T)


def take(cells, trials):
    """The same cells with only some trials (a slice), e.g. slice(0, None, 2) for every other one."""
    return [dict(k, x={c: v[trials] for c, v in k["x"].items()}) for k in cells]


# ---------------------------------------------------------------- the rate experiment
def load_rates(root=DATA_RATE, c=C_RATE):
    """The rate experiment: list of conditions (one cell at one input level), each a
    dict(cell=, type=, noise='2013-14'|'2015', c=, rate=Hz, x=[blocks of (trials, TRIAL) 0/1 arrays], file=).

    A condition holds 1-4 repeated blocks of 100 trials with the same common noise in trial k.
    Cells recorded in 2013-14 share one common noise (the noisy current of the PYR cells above) and
    cells of 2015 another (the noisy conductance of the interneurons above); between the two the
    correlation is 0 (checked), so pairs are formed within a `noise` group only. The six cells of
    April 2015 were recorded with c = 0.2, as their raw trial files show (see sta), and all others
    with 0.5. Only cells recorded with the given c are returned; c=None returns all.
    """
    conds = []
    for name, typ, files in _cells(root):
        cc = 0.2 if name.startswith("201504") else C_RATE
        for f in files.values() if c in (None, cc) else ():
            st = _mat(f, "spiketimes")
            x = [_binary(b) for b in (st if getattr(st[0], "dtype", None) == object else [st])]
            conds.append(dict(cell=name, type=typ, noise="2015" if name.startswith("2015") else "2013-14", c=cc, x=x,
                              rate=np.mean([b.mean() for b in x]) * 1e3, file=f))
    return conds


def rate_pairs(conds, ratio=1.25, min_rate=1.5):
    """Correlograms of every two conditions that can be paired: different cells, same noise group,
    both rates above min_rate and differing by at most `ratio` (the stricter criterion of Linaro et
    al.), so that the pair has one firing rate as in the paper's Fig. 3.

    Returns dict(i=, j= indices into conds, cg=[pair, lag], acg=[condition, lag], rate= geometric
    mean of the two). Every block of one condition is paired with every block of the other.
    """
    acg = np.array([trial_correlogram(s, s) for s in (np.concatenate(k["x"]) for k in conds)])
    i, j, cg = [], [], []
    for p, a in enumerate(conds):
        for q in range(p + 1, len(conds)):
            b = conds[q]
            if (a["cell"] == b["cell"] or a["noise"] != b["noise"] or min(a["rate"], b["rate"]) < min_rate
                    or max(a["rate"], b["rate"]) > ratio * min(a["rate"], b["rate"])):
                continue
            K = min(min(map(len, a["x"])), min(map(len, b["x"])))
            cg.append(trial_correlogram(np.concatenate([x[:K] for x in a["x"] for _ in b["x"]]),
                                        np.concatenate([y[:K] for _ in a["x"] for y in b["x"]])))
            i.append(p), j.append(q)
    i, j = np.array(i), np.array(j)
    rate = np.array([k["rate"] for k in conds])
    return dict(i=i, j=j, cg=np.array(cg), acg=acg, rate=np.sqrt(rate[i] * rate[j]))


def pair_corr(rp, T=40, cut=0):
    """Count correlation of every pair in rate_pairs' output; cut as in ml_analysis.count_cov."""
    v = A.count_cov(rp["acg"], T)
    return A.count_cov(rp["cg"], T, cut) / np.sqrt(v[rp["i"]] * v[rp["j"]])


def boot_weights(conds, rp, n=200, seed=0):
    """Pair weights for a bootstrap over cells: pairs share cells, so they are not independent.

    Row 0 is all ones (the data as they are); each other row redraws the cells with replacement
    and weights a pair by how often its two cells were drawn.
    """
    cell = np.unique([k["cell"] for k in conds], return_inverse=True)[1]
    m = cell.max() + 1
    w = np.vstack([np.ones(m, int), np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), n)])
    return w[:, cell[rp["i"]]] * w[:, cell[rp["j"]]]


# ---------------------------------------------------------------- raw trials: the injected noise is known
FS_REC = 20  # samples per ms in the raw trials
STA_MS = 100  # ms of noise before a spike that enter the STA (the noise starts 100 ms before the analysed second)
CHANNELS = ("excitatory", "inhibitory")


def _white(h, entity):
    """The unit white noise that generated one injected conductance waveform, and the waveform's SD and seed.

    The authors' generator steps x += (mean - x) dt/tau + sd sqrt(2 dt/tau) gauss, so gauss is recovered exactly.
    """
    m = h[f"Entities/{entity}/Metadata"][:]
    dt = h["Info"].attrs["dt"]
    x = h[f"Entities/{entity}/Data"][round(m[0, 0] / dt):round((m[0, 0] + m[1, 0]) / dt)]
    mean, sd, k = m[1, 2], m[1, 3], dt / (m[1, 4] * 1e-3)
    return (np.diff(x) - (mean - x[:-1]) * k) / (sd * np.sqrt(2 * k)), sd, m[1, 8]


def sta(cond):
    """Spike-triggered average of a condition that has raw trials (12 cells of 2015), else None. Cached.

    Each trial file holds four conductance waveforms: the cell's own excitatory and inhibitory noise
    and the common excitatory and inhibitory noise. For each of the two CHANNELS the white noise
    behind own + common is the cell's input, as xi(t) is in ml_analysis.spike_triggered_average.
    Returns dict(sta=[channel, sample] over the STA_MS before a spike, mix=[channel] the weight of the
    common noise in the input (its square is the input correlation c), seed=[trial, channel] of the
    common noise, n= spikes used).
    """
    import glob
    import h5py
    cache = os.path.join(HERE, "cache", "sta_" + "_".join(cond["file"].split(os.sep)[-4::2]) + ".npz")
    if os.path.exists(cache):  # the cached result needs no raw trials
        return dict(np.load(cache))
    files = sorted(glob.glob(os.path.join(os.path.dirname(cond["file"]), "*.h5")))
    if not files:
        return None
    spikes = _mat(cond["file"], "spiketimes")  # s, from 100 ms after the noise starts
    w = STA_MS * FS_REC
    acc, n, mix, seed, k = np.zeros((2, w + 1)), 0, [], [], 0
    for f in files:
        with h5py.File(f, "r") as h:
            ents = sorted(h["Entities"])
            if len(ents) != 5:  # a recording of the electrode kernel, not a trial
                continue
            own_e, own_i, com_e, com_i = (_white(h, e) for e in ents[1:])
            idx = np.round(np.atleast_1d(spikes[k]) * 1e3 * FS_REC).astype(int) + w - 1  # sample of the white noise
            idx = idx[(idx >= w) & (idx < len(own_e[0]))]
            row = []
            for ch, (own, com) in enumerate(((own_e, com_e), (own_i, com_i))):
                total = np.hypot(own[1], com[1])
                acc[ch] += ((own[1] * own[0] + com[1] * com[0]) / total)[idx[:, None] + np.arange(-w, 1)].sum(axis=0)
                row.append(com[1] / total)
            mix.append(row), seed.append([com_e[2], com_i[2]])
            n, k = n + len(idx), k + 1
    assert k == len(spikes), cond["file"]
    out = dict(sta=acc / max(n, 1), mix=np.mean(mix, axis=0), seed=np.array(seed), n=n)
    np.savez(cache, **out)
    return out


def input_corr(a, b):
    """Input correlation of two conditions with STAs, in each channel: mix_a * mix_b where the common seeds agree."""
    K = min(len(a["seed"]), len(b["seed"]))
    return (a["seed"][:K] == b["seed"][:K]).mean(axis=0) * a["mix"] * b["mix"]


def predicted_correlogram(a, b):
    """Eq. 29 for two conditions with STAs (a["sta"] = sta(a) etc.): the correlogram that rate comodulation
    alone would give, summed over the two noise channels. Lag = spike of b minus spike of a, as in
    trial_correlogram."""
    pad = lambda s: np.concatenate([np.zeros(A.L * FS_REC - len(s) + 1), s])  # predict_ccg wants A.L ms of STA
    c = input_corr(a, b)
    return sum(A.predict_ccg(pad(a["sta"][ch]), a["rate"], c[ch], pad(b["sta"][ch]), b["rate"]) for ch in range(2))


# ---------------------------------------------------------------- the model, for comparison
CS_MODEL = [0.15, 0.2, 0.3, 0.4, 0.45, 0.6, 0.8]  # the recordings' input correlations below 1


def model(seed=1):
    """Part 2's mixed population (4 cells of each betaw in part2.TYPES, about 11 Hz, 1800 s) at the
    recordings' input correlations. Cached; `python part3.py` runs it (about 10 min).
    """
    import part2
    return part2.pop("mixed", seed=seed, cs=CS_MODEL)


def model_same(M):
    """Mean of a cell-by-cell array of the model population (a matrix, or correlograms) over the
    same-type pairs: one row per betaw in part2.TYPES."""
    import part2
    betaw = np.asarray(part2.POPS["mixed"][0])
    out = []
    for b in part2.TYPES:
        i, j = np.nonzero(np.triu(np.outer(betaw == b, betaw == b), 1))
        out.append(M[i, j].mean(axis=0))
    return np.array(out)


if __name__ == "__main__":
    model(1), model(2)
