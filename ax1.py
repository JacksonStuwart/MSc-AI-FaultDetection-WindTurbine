import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
file_path = 'combined_data.csv'  # Update with your file path
data = pd.read_csv(file_path)

# Handle missing values (example: fill with mean)
data.fillna(data.mean(), inplace=True)

# Feature selection (drop irrelevant columns, e.g., 'SignalNumber')
X = data.drop(columns=['SignalNumber'])  # Adjust based on your dataset

# Normalize the features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train an Isolation Forest model
model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
model.fit(X_scaled)

# Predict anomalies
data['anomaly'] = model.predict(X_scaled)
data['anomaly'] = data['anomaly'].apply(lambda x: 1 if x == -1 else 0)

# Count the number of anomalies
print(data['anomaly'].value_counts())

# Visualize the anomalies
plt.figure(figsize=(12, 8))
sns.scatterplot(x='RMS', y='Peak', hue='anomaly', data=data, palette=['blue', 'red'])
plt.title('Anomalies in Vibration Data')
plt.show()

# Save the results with anomalies
data.to_csv('vibration_features_with_anomalies.csv', index=False)

