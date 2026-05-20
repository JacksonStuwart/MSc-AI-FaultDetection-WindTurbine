import numpy as np
from scipy import stats
from scipy.signal import hilbert, stft


BEARING_FREQS = {
    "IMS": {"BPFI": 290.86, "BPFO": 231.54, "BSF": 137.06},
    "PRONOSTIA": {"BPFI": 221.6, "BPFO": 168.3, "BSF": 107.7},
}


def spect_gen(y, fs):
    L = len(y)
    NFFT = 2 ** int(np.ceil(np.log2(L)))
    Y = np.fft.fft(y, NFFT) / L
    Y = 2 * np.abs(Y[:NFFT // 2 + 1])
    f = fs / 2 * np.linspace(0, 1, NFFT // 2 + 1)
    return Y, f


def extract_time_domain(signal):
    abs_signal = np.abs(signal)
    mean_abs = np.mean(abs_signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(abs_signal)
    mean_sqrt = np.mean(np.sqrt(abs_signal))

    return {
        "rms": float(rms),
        "peak": float(peak),
        "kurtosis": float(stats.kurtosis(signal)),
        "crest_factor": float(peak / rms) if rms > 0 else 0.0,
        "skewness": float(stats.skew(signal)),
        "std": float(np.std(signal)),
        "peak_to_peak": float(np.max(signal) - np.min(signal)),
        "shape_factor": float(rms / mean_abs) if mean_abs > 0 else 0.0,
        "impulse_factor": float(peak / mean_abs) if mean_abs > 0 else 0.0,
        "margin_factor": float(peak / (mean_sqrt ** 2)) if mean_sqrt > 0 else 0.0,
        "energy": float(np.sum(signal ** 2)),
    }


def extract_frequency_domain(signal, fs, dataset="IMS"):
    Y, f = spect_gen(signal, fs)
    power = Y ** 2
    total_power = np.sum(power)
    freqs = BEARING_FREQS.get(dataset, BEARING_FREQS["IMS"])
    bandwidth = 15.0

    features = {}

    if total_power > 0:
        features["spectral_centroid"] = float(np.sum(f * power) / total_power)
        features["spectral_spread"] = float(
            np.sqrt(np.sum(((f - features["spectral_centroid"]) ** 2) * power) / total_power)
        )
    else:
        features["spectral_centroid"] = 0.0
        features["spectral_spread"] = 0.0

    features["spectral_kurtosis"] = float(stats.kurtosis(Y))
    dom_idx = np.argmax(Y)
    features["dominant_frequency"] = float(f[dom_idx])
    features["dominant_amplitude"] = float(Y[dom_idx])

    for name, base_freq in freqs.items():
        for harmonic in range(1, 4):
            target = base_freq * harmonic
            mask = (f >= target - bandwidth) & (f <= target + bandwidth)
            energy = float(np.sum(power[mask])) if np.any(mask) else 0.0
            features[f"{name.lower()}_{harmonic}x_energy"] = energy

    bpfi_total = sum(features.get(f"bpfi_{h}x_energy", 0) for h in range(1, 4))
    bpfo_total = sum(features.get(f"bpfo_{h}x_energy", 0) for h in range(1, 4))
    bsf_total = sum(features.get(f"bsf_{h}x_energy", 0) for h in range(1, 4))
    char_total = bpfi_total + bpfo_total + bsf_total + 1e-10

    features["bpfi_ratio"] = float(bpfi_total / char_total)
    features["bpfo_ratio"] = float(bpfo_total / char_total)
    features["bsf_ratio"] = float(bsf_total / char_total)

    return features


def extract_envelope_features(signal, fs, dataset="IMS"):
    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    envelope = envelope - np.mean(envelope)

    Y_env, f_env = spect_gen(envelope, fs)
    power_env = Y_env ** 2
    freqs = BEARING_FREQS.get(dataset, BEARING_FREQS["IMS"])
    bandwidth = 15.0

    features = {}
    for name, base_freq in freqs.items():
        for harmonic in range(1, 3):
            target = base_freq * harmonic
            mask = (f_env >= target - bandwidth) & (f_env <= target + bandwidth)
            energy = float(np.sum(power_env[mask])) if np.any(mask) else 0.0
            features[f"env_{name.lower()}_{harmonic}x"] = energy

    return features


def extract_all_features(signal, fs, dataset="IMS"):
    features = {}
    features.update(extract_time_domain(signal))
    features.update(extract_frequency_domain(signal, fs, dataset))
    features.update(extract_envelope_features(signal, fs, dataset))
    return features


def extract_features_from_csv_row(row_features):
    return {
        "rms": float(row_features.get("RMS", row_features.get("rms", 0))),
        "peak": float(row_features.get("Peak", row_features.get("peak", 0))),
        "kurtosis": float(row_features.get("Kurtosis", row_features.get("kurtosis", 0))),
        "crest_factor": float(row_features.get("CrestFactor", row_features.get("crest_factor", 0))),
    }
