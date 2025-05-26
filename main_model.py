import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# Load the CSV file containing time-domain vibrational data
# This file contains the raw data from the sensors capturing vibration signals
file_path = 'time_series_data.csv'  # Update with your file path
data = pd.read_csv(file_path)

# Step 1: Handling Missing Data
# It's important to first check if any data points are missing, as missing data can cause errors in the model
# The summary below will show how many missing values exist for each feature
missing_data = data.isnull().sum()
print("Missing Data Summary:\n", missing_data)

# Step 2: Clean and Normalize the Data (Before adding noise)
# Next, we isolate only the numeric columns because we want to apply statistical analysis on the vibration features
numeric_data = data.select_dtypes(include=[np.number])

# We use the Interquartile Range (IQR) to detect and remove outliers
# This ensures that extreme values don't negatively impact model performance
Q1 = numeric_data.quantile(0.25)  # First quartile (25th percentile)
Q3 = numeric_data.quantile(0.75)  # Third quartile (75th percentile)
IQR = Q3 - Q1  # The interquartile range
# Remove data points that lie far outside the normal range
data_cleaned = data[~((numeric_data < (Q1 - 1.5 * IQR)) | (numeric_data > (Q3 + 1.5 * IQR))).any(axis=1)]

# After cleaning the data, we scale it using StandardScaler so that all features have a mean of 0 and standard
# deviation of 1 This is necessary for models like SVM which are sensitive to different feature scales
scaler = StandardScaler()
numeric_data_cleaned = data_cleaned.select_dtypes(include=[np.number])
data_normalized = pd.DataFrame(scaler.fit_transform(numeric_data_cleaned), columns=numeric_data_cleaned.columns)

# Time Series Plot of Vibrational Features
# We'll split the features into two sets to create more readable plots.
n_features = len(data_normalized.columns)
half_features = n_features // 2  # Split the features into two halves

# First set of features
plt.figure(figsize=(12, 6))
plt.suptitle('Time Series Plot of Vibrational Features', fontsize=16)

# Plot each feature from the first half to visualize how it changes over time
for i, column in enumerate(data_normalized.columns[:half_features], 1):
    plt.subplot(half_features, 1, i)
    plt.plot(data_normalized.index, data_normalized[column], label=column, color='dodgerblue')
    plt.title(f'{column} over Time', fontsize=12)
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.grid(True)
    plt.legend(loc='upper right')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Second set of features
plt.figure(figsize=(12, 6))
plt.suptitle('Time Series Plot of Vibrational Features', fontsize=16)

# Plot the remaining features to get an overview of the entire dataset
for i, column in enumerate(data_normalized.columns[half_features:], 1):
    plt.subplot(half_features, 1, i)
    plt.plot(data_normalized.index, data_normalized[column], label=column, color='dodgerblue')
    plt.title(f'{column} over Time', fontsize=12)
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.grid(True)
    plt.legend(loc='upper right')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Rolling Statistics (Mean and Standard Deviation) for each feature
# This step calculates the rolling mean and standard deviation over a fixed window (e.g., 50 points)
# to smooth out fluctuations and capture trends
window_size = 50

# First set of features
plt.figure(figsize=(12, 8))
plt.suptitle('Rolling Statistics (Mean & Std Dev) of Features', fontsize=16)

for i, column in enumerate(data_normalized.columns[:half_features], 1):
    plt.subplot(half_features, 1, i)

    # Compute the rolling mean and standard deviation for the window size
    rolling_mean = data_normalized[column].rolling(window=window_size).mean()
    rolling_std = data_normalized[column].rolling(window=window_size).std()

    # Plot original data, rolling mean (trend), and rolling standard deviation (volatility)
    plt.plot(data_normalized.index, data_normalized[column], label=f'Original {column}', color='dodgerblue', alpha=0.5)
    plt.plot(data_normalized.index, rolling_mean, label=f'Rolling Mean ({column})', color='red', linestyle='--',
             linewidth=2)
    plt.plot(data_normalized.index, rolling_std, label=f'Rolling Std Dev ({column})', color='green', linestyle=':',
             linewidth=2)

    plt.title(f'{column} Rolling Mean & Std Dev', fontsize=12)
    plt.grid(True)
    plt.legend(loc='upper right')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Second set of features
plt.figure(figsize=(12, 8))
plt.suptitle('Rolling Statistics (Mean & Std Dev) of Features', fontsize=16)

# Repeat the rolling statistics for the second set of features
for i, column in enumerate(data_normalized.columns[half_features:], 1):
    plt.subplot(half_features, 1, i)

    rolling_mean = data_normalized[column].rolling(window=window_size).mean()
    rolling_std = data_normalized[column].rolling(window=window_size).std()

    plt.plot(data_normalized.index, data_normalized[column], label=f'Original {column}', color='dodgerblue', alpha=0.5)
    plt.plot(data_normalized.index, rolling_mean, label=f'Rolling Mean ({column})', color='red', linestyle='--',
             linewidth=2)
    plt.plot(data_normalized.index, rolling_std, label=f'Rolling Std Dev ({column})', color='green', linestyle=':',
             linewidth=2)

    plt.title(f'{column} Rolling Mean & Std Dev', fontsize=12)
    plt.grid(True)
    plt.legend(loc='upper right')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Step 3: Add Gaussian noise to simulate sensor errors or environmental noise
# Adding some noise to the dataset can help simulate real-world scenarios where measurements aren't perfect
def add_gaussian_noise(data, mean=0, std=0.01):
    noise = np.random.normal(mean, std, data.shape)  # Gaussian noise with given mean and standard deviation
    return data + noise

# Adding noise with mean=0 and std=0.05 to the normalized data
# This creates a noisy version of our data that mimics sensor inaccuracy or environmental interference
data_noisy = add_gaussian_noise(data_normalized, mean=0, std=0.05)

# Step 4: Apply One-Class SVM for Anomaly Detection
# One-Class SVM is great for detecting outliers and anomalies in data where only one class is "normal."
# Anomalies are labeled as -1, and normal data points are labeled as 1
svm_model = OneClassSVM(degree=1, gamma='scale', kernel='poly', nu=0.04)
svm_predictions = svm_model.fit_predict(data_noisy)  # Apply SVM model for anomaly detection

# Assign the SVM predictions (anomalies) to the noisy data
data_noisy['svm_anomaly'] = svm_predictions

# Print the number of anomalies detected by SVM
print("Anomalies detected by One-Class SVM:", np.sum(data_noisy['svm_anomaly'] == -1))

# Step 5: Visualize the detected anomalies
# This creates a bar plot to show the number of normal and anomalous points detected
fig, ax = plt.subplots(figsize=(6, 6))
sns.countplot(data=data_noisy, x='svm_anomaly', ax=ax)
ax.set_title('Anomalies Detected by One-Class SVM (Bar Plot)')
ax.set_xlabel('Anomaly (0 = No, 1 = Yes)')
ax.set_ylabel('Count')
plt.tight_layout()
plt.show()

# Step 6: PCA for Dimensionality Reduction
# PCA reduces the data dimensions, making it easier to visualize on a 2D plot
pca = PCA(n_components=2)
pca_result = pca.fit_transform(data_noisy.drop(columns=['svm_anomaly']))

# Scatter plot of the reduced features colored by anomalies
plt.figure(figsize=(10, 8))
plt.scatter(pca_result[:, 0], pca_result[:, 1], c=data_noisy['svm_anomaly'], cmap='coolwarm', alpha=0.7)
plt.colorbar(label='SVM Anomalies')
plt.title('PCA 2D Visualization of Features')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.show()

# Step 7: Correlation Matrix Visualization
# A correlation matrix helps us understand how the features relate to each other
# High correlations might indicate redundancy or multicollinearity
plt.figure(figsize=(10, 8))
corr_matrix = data_normalized.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Matrix of Features')
plt.show()

# Step 8: Prepare the data for SMOTE and Random Forest
# SMOTE (Synthetic Minority Over-sampling Technique) handles class imbalance by creating synthetic samples
# We use it to balance the class labels (anomalies vs. non-anomalies)
X = data_noisy.drop(columns=['svm_anomaly']).values
y = data_noisy['svm_anomaly'].apply(lambda x: 1 if x == 1 else 0).values

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Step 9: Split the data into training and testing sets
# Here we divide the dataset into training and testing sets to evaluate the Random Forest model
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)

# Step 10: Build a Random Forest Classifier
# We now train a Random Forest classifier, which is a robust model that uses multiple decision trees
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Step 11: Evaluate the Random Forest Model
# Once trained, we evaluate its performance using a confusion matrix, classification report, and AUC score
y_pred_rf = rf_model.predict(X_test)

print("Random Forest Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Random Forest ROC AUC Score:", roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1]))
