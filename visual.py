import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pandas.plotting import parallel_coordinates

# Load the data
file_path = 'combined_data.csv'
data = pd.read_csv(file_path)

# Standardize the data for PCA, t-SNE, etc.
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data[['RMS', 'Peak', 'Kurtosis', 'CrestFactor']])

# Pair Plot
sns.pairplot(data[['RMS', 'Peak', 'Kurtosis', 'CrestFactor']])
plt.suptitle('Pair Plot of Vibration Features', y=1.02)
plt.show()

# Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(data[['RMS', 'Peak', 'Kurtosis', 'CrestFactor']].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()

# PCA Plot
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)
pca_df = pd.DataFrame(data=pca_result, columns=['PCA1', 'PCA2'])

plt.figure(figsize=(8, 6))
sns.scatterplot(x='PCA1', y='PCA2', data=pca_df)
plt.title('PCA of Vibration Features')
plt.show()

# Clustering Visualization (KMeans)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(pca_df)
pca_df['Cluster'] = clusters

plt.figure(figsize=(8, 6))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', palette='Set1', data=pca_df, s=100)
plt.title('PCA of Vibration Features with KMeans Clustering')
plt.show()

# Violin Plot
plt.figure(figsize=(10, 8))
sns.violinplot(x="variable", y="value", data=pd.melt(data[['RMS', 'Peak', 'Kurtosis', 'CrestFactor']]))
plt.title('Violin Plots of Vibration Features')
plt.show()

# Parallel Coordinates Plot
# Adding a categorical column for visualization (we'll use KMeans clusters for this)
parallel_df = data[['RMS', 'Peak', 'Kurtosis', 'CrestFactor']].copy()
parallel_df['Cluster'] = clusters.astype(str)  # Converting cluster labels to strings for categorical plotting

plt.figure(figsize=(12, 8))
parallel_coordinates(parallel_df, 'Cluster', color=['#556270', '#4ECDC4', '#C7F464'])
plt.title('Parallel Coordinates Plot of Vibration Features by Cluster')
plt.show()

# FFT Plot (Spectral Analysis)
# Assuming FFT_Y and FFT_f are in string format, we'll need to convert them to lists
fft_y = data['FFT_Y'].apply(lambda x: np.array(eval(x)))
fft_f = data['FFT_f'].apply(lambda x: np.array(eval(x)))

# Plotting the FFT of a few samples
plt.figure(figsize=(14, 8))
for i in range(3):
    plt.plot(fft_f.iloc[i], fft_y.iloc[i], label=f'Sample {i+1}')
plt.title('FFT of Vibration Signals')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude')
plt.legend()
plt.show()
