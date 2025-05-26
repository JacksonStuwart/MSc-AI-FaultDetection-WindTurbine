import numpy as np
import scipy.io
import scipy.stats
import pandas as pd


def spect_gen(y, Fs):
    """
    Generate the frequency spectrum of a signal using FFT (Fast Fourier Transform).

    Parameters:
    y  : input signal y(t) - this is the time-domain vibration signal we're analyzing.
    Fs : Sampling frequency of y(t) - how often the signal is sampled, crucial for frequency analysis.

    Returns:
    f  : output frequency vector - the corresponding frequencies for each component of the signal.
    Y  : output spectrum vector of the time signal - the amplitude of each frequency component.
    """
    L = len(y)  # Length of the input signal (how many points in the time series)
    NFFT = 2 ** int(
        np.ceil(np.log2(L)))  # Find the next power of 2 from the length of y. FFT works faster with powers of 2.
    Y = np.fft.fft(y, NFFT) / L  # Perform FFT and normalize by the signal length
    Y = 2 * np.abs(Y[:NFFT // 2 + 1])  # Take the magnitude of the FFT and consider only the positive frequencies
    f = Fs / 2 * np.linspace(0, 1, NFFT // 2 + 1)  # Create the corresponding frequency vector for the spectrum
    return Y, f  # Return the spectrum and the frequencies


# Load the data
# The data is stored in a MATLAB file, and we use scipy.io.loadmat to load it into Python
# 'PRONOSTIA/Ax 1_5.mat' contains the vibration signals we will analyze
mat_data = scipy.io.loadmat('PRONOSTIA/Ax 1_1.mat')

# The 'ACCx' key holds the vibration data. The first row represents the life cycle data (possibly the time axis or usage info),
# and the rest are the actual vibration signals (acceleration data) for different axes over time.
life = mat_data['ACCx'][0, :]  # Life cycle or time information (not used here)
Acc = mat_data['ACCx'][1:, :]  # The actual vibration data for analysis

# Sampling frequency
Fs = 25600  # 25.6 kHz - This tells us how many times per second the vibration data is sampled.

# Prepare a list to store the calculated features
# We will extract important features from each signal and store them in this list
feature_data_list = []

# Calculate features for each signal
# We loop through each column in the matrix 'Acc' (each vibration signal) to extract features
for i in range(Acc.shape[1]):
    signal = Acc[:, i]  # Select the i-th vibration signal

    # Feature 1: Root Mean Square (RMS) - this measures the overall power or energy in the signal
    rms = np.sqrt(np.mean(signal ** 2))

    # Feature 2: Peak - the maximum absolute value of the signal, indicating the highest vibration amplitude
    peak = np.max(np.abs(signal))

    # Feature 3: Kurtosis - measures how "peaked" the distribution of the signal is, often used to detect faults
    kurtosis = scipy.stats.kurtosis(signal)

    # Feature 4: Crest Factor - ratio of peak to RMS, gives an indication of how extreme the peak is compared to the average power
    crest_factor = peak / rms

    # Perform FFT to get the frequency spectrum of the signal
    Y, f = spect_gen(signal, Fs)  # Y: spectrum (amplitude of frequencies), f: corresponding frequencies

    # Store the features and FFT data in the list
    feature_data_list.append({
        'RMS': rms,
        'Peak': peak,
        'Kurtosis': kurtosis,
        'CrestFactor': crest_factor,
        'FFT_Y': Y.tolist(),  # Store the FFT amplitude spectrum as a list
        'FFT_f': f.tolist()  # Store the corresponding frequencies as a list
    })

# Convert the list to a DataFrame
# This allows us to organize the feature data in a table format, which is easy to save and analyze
feature_data = pd.DataFrame(feature_data_list)

# Save the DataFrame to a CSV file
# We save the extracted features and FFT data to a CSV file, which can be used for further analysis or model training
feature_data.to_csv('time_series_data.csv', index=False)

print("Features have been saved to 'time_series_data.csv'.")
