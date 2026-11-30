"""Spike-train statistics from Hong et al. 2012: correlograms, count covariance, STA,
and the first-order (Eq. 29) prediction of the cross-correlogram.

Port of data_model/ and tcurve_stats.py from https://github.com/shhong/correlation.
Correlograms are in (spikes/ms)^2 on 1 ms bins; multiply by 1e6 for Hz^2.
"""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import resample

from ml_sim import FS, white_noise

L = 200  # max correlogram lag (ms)
LAGS = np.arange(-L, L + 1)


def bin_spikes(spikes, tstop):
    """List of spike-time arrays -> (n_cells, tstop) array of 0/1 in 1 ms bins."""
    x = np.zeros((len(spikes), int(tstop)))
    for i, s in enumerate(spikes):
        idx = s.astype(int)
        x[i, idx[idx < x.shape[1]]] = 1
    return x


def correlograms(trains, shift=250, n_shift=2):
    """Pair-averaged cross-correlogram and cell-averaged auto-correlogram.

    Unbiased estimates with the shift predictor (same train displaced by
    multiples of `shift` ms) subtracted. Returns (ccg, acg) on LAGS.
    """
    n, N = trains.shape
    M = L + n_shift * shift
    nfft = next_fast_len(N + M + 1, real=True)
    S, P = 0, 0
    for x in trains:
        F = rfft(x, nfft)
        S = S + F
        P = P + np.abs(F) ** 2
    norm = N - np.arange(M + 1)
    auto = irfft(P, nfft)[: M + 1] / norm / n
    cross = irfft(np.abs(S) ** 2 - P, nfft)[: M + 1] / norm / max(n * (n - 1), 1)

    def corrected(r):
        pred = np.mean([r[np.abs(LAGS - (k + 1) * shift)] for k in range(n_shift)], axis=0)
        return r[np.abs(LAGS)] - pred

    return corrected(cross), corrected(auto)


def pair_correlograms(trains, shift=250, n_shift=2):
    """Correlogram of every pair: out[i, j] is the mean of x_i(s) x_j(s + lag) on LAGS, with the
    shift predictor subtracted. out[i, i] is the auto-correlogram of cell i.
    """
    n, N = trains.shape
    nfft = next_fast_len(N + L + n_shift * shift + 1, real=True)
    F = [rfft(x, nfft) for x in trains]
    out = np.empty((n, n, len(LAGS)))
    for i in range(n):
        for j in range(i, n):
            r = irfft(np.conj(F[i]) * F[j], nfft)
            at = lambda lags: r[lags % nfft] / (N - np.abs(lags))
            pred = np.mean([at(LAGS + s * k * shift) for k in range(1, n_shift + 1) for s in (-1, 1)], axis=0)
            out[i, j] = at(LAGS) - pred
            out[j, i] = out[i, j][::-1]
    return out


def count_cov(cg, T=200, cut=0):
    """Spike-count covariance in windows of T ms from a correlogram (Eq. 13).

    cut > 0 leaves out lags within +-cut ms, i.e. the synchrony peak (the paper's Fig. 5C).
    """
    return cg @ (np.maximum(T - np.abs(LAGS), 0) * (np.abs(LAGS) > cut if cut else 1))


def count_corr(cg, T=200, cut=0):
    """Matrix of spike-count correlations from pair_correlograms output."""
    C = count_cov(cg, T, cut)
    sd = np.sqrt(np.diag(count_cov(cg, T)))
    return C / np.outer(sd, sd)


def spike_triggered_average(spikes, c, seed, tstop, window=200.0, per_cell=False):
    """STA of the unit-variance white noise xi(t), `window` ms before each spike.

    Pooled over cells, or one row per cell if per_cell.
    """
    n, w = int(tstop * FS), int(window * FS)
    acc, count = np.zeros((len(spikes), w + 1)), np.zeros(len(spikes))
    offsets = np.arange(-w, 1)
    for k, s in enumerate(spikes):
        idx = (s * FS).astype(int)
        idx = idx[(idx > w) & (idx < n - 2)]
        if len(idx):
            acc[k] = white_noise(seed, k, c, n)[idx[:, None] + offsets].sum(axis=0)
            count[k] = len(idx)
    if per_cell:
        return acc / np.maximum(count, 1)[:, None]
    return acc.sum(axis=0) / max(count.sum(), 1)


def sta_time(sta):
    return -np.arange(len(sta))[::-1] / FS


def predict_ccg(sta, rate, c, sta2=None, rate2=None):
    """Eq. 29: CCG(t) = c * nu1 * nu2 * (STA overlap integral). Rates in Hz.

    Give sta2 and rate2 for a pair of unlike cells (lag = spike of cell 2 minus spike of cell 1).
    """
    full = np.convolve((sta if sta2 is None else sta2)[::-1], sta)  # lags -L..L ms at the STA's sampling, 0 in the middle
    overlap = np.append(resample(full[:-1], 2 * L), full[-1])       # 1 ms steps: -L..L-1 resampled, then lag L
    return c * rate * (rate if rate2 is None else rate2) * 1e-6 * overlap


def prediction(sta, rate, c, A, T=200):
    """The Eq. 29 correlogram and the count covariance and correlation it gives (A: measured count variance)."""
    ccg_pred = predict_ccg(sta, rate, c)
    C_pred = count_cov(ccg_pred, T)
    return dict(ccg_pred=ccg_pred, C_pred=C_pred, rho_pred=C_pred / A if A else np.nan)


def analyze(spikes, c, seed, tstop, T=200):
    """All statistics for one simulation, as a dict of arrays/floats."""
    ccg, acg = correlograms(bin_spikes(spikes, tstop))
    rate = sum(len(s) for s in spikes) / len(spikes) / tstop * 1e3
    sta = spike_triggered_average(spikes, c, seed, tstop)
    C, A = count_cov(ccg, T), count_cov(acg, T)
    return dict(rate=rate, ccg=ccg, acg=acg, sta=sta, C=C, A=A, rho=C / A if A else np.nan,
                **prediction(sta, rate, c, A, T))
