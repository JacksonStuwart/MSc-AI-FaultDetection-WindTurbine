import numpy as np
import scipy.io as sio
import pandas as pd
from scipy.fft import fft
from scipy.stats import kurtosis

# Initial Parameters
Fs = 20000
N = 20480
t = np.linspace(0, N / Fs, N)

# Load data
mat_data = sio.loadmat('IMS second test/2nd_test-4sensor.mat')
sensors = ['S1', 'S2', 'S3', 'S4']
features = {}

# Extract features for each sensor
for sensor in sensors:
    VibData = mat_data[sensor]
    Acc = VibData[1:, :]  # Skipping the life cycle row

    # Calculate features
    RMS = np.sqrt(np.mean(Acc ** 2, axis=0))
    Peak = np.max(np.abs(Acc), axis=0)
    K = kurtosis(Acc, axis=0)
    CF = Peak / RMS

    # Store features in a dictionary
    features[f'{sensor}_RMS'] = RMS
    features[f'{sensor}_Peak'] = Peak
    features[f'{sensor}_Kurtosis'] = K
    features[f'{sensor}_CrestFactor'] = CF

# Convert the dictionary to a DataFrame
features_df = pd.DataFrame(features)

# Save to CSV
features_df.to_csv('extracted_features.csv', index=False)

print("Features have been extracted and saved to 'extracted_features.csv'")
