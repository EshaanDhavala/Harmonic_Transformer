"""Statistics with the song as the unit: chords in one song are not independent."""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000


def _by_song(values, songs):
    values, songs = np.asarray(values, float), np.asarray(songs)
    unique, inverse = np.unique(songs, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique)).astype(float)
    return unique, sums, counts


def bootstrap_means(values, songs, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Means over events after resampling whole songs with replacement."""
    _, sums, counts = _by_song(values, songs)
    weights = np.random.default_rng(seed).multinomial(len(sums), np.full(len(sums), 1 / len(sums)), n_boot)
    return (weights @ sums) / (weights @ counts)


def p_value(boot: np.ndarray) -> float:
    """Two-sided bootstrap p-value for "the mean is zero", never reported as exactly 0."""
    n = len(boot)
    return float(min(1.0, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (n + 1)))


def summarise(values, songs, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    values = np.asarray(values, float)
    boot = bootstrap_means(values, songs, n_boot, seed)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "p": p_value(boot),
            "events": int(len(values)), "songs": int(len(np.unique(songs)))}


def _aligned_boots(sets, n_boot, seed):
    """Bootstrap several event sets with the *same* resampled songs."""
    every = np.unique(np.concatenate([np.asarray(s) for _, s in sets]))
    weights = np.random.default_rng(seed).multinomial(len(every), np.full(len(every), 1 / len(every)), n_boot)
    out = []
    for values, songs in sets:
        index = np.searchsorted(every, np.asarray(songs))
        sums = np.bincount(index, weights=np.asarray(values, float), minlength=len(every))
        counts = np.bincount(index, minlength=len(every)).astype(float)
        out.append((weights @ sums, weights @ counts))
    return out


def compare(a, songs_a, b, songs_b, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """mean(a) - mean(b) for two sets of events that may share songs."""
    (sa, na), (sb, nb) = _aligned_boots([(a, songs_a), (b, songs_b)], n_boot, seed)
    ok = (na > 0) & (nb > 0)
    boot = sa[ok] / na[ok] - sb[ok] / nb[ok]
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(np.mean(a) - np.mean(b)), "low": float(low), "high": float(high), "p": p_value(boot)}


def ratio(top, bottom, songs, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """sum(top) / sum(bottom) over the same events, e.g. the share of an effect that a patch restores."""
    (st, _), (sb, _) = _aligned_boots([(top, songs), (bottom, songs)], n_boot, seed)
    boot = st / sb
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(np.sum(top) / np.sum(bottom)), "low": float(low), "high": float(high), "p": p_value(boot),
            "events": int(len(top)), "songs": int(len(np.unique(songs)))}


def holm(p_values) -> list[float]:
    """Holm-adjusted p-values, for testing many heads at once."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out.tolist()
