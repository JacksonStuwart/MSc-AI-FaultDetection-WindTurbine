import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# Load the CSV file

file_path = 'extracted_features.csv'
data = pd.read_csv(file_path)

# Step 1: Handling Missing Data
missing_data = data.isnull().sum()

# Step 2: Clean the Data
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1
data_cleaned = data[~((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).any(axis=1)]

# Step 3: Normalize the Data
scaler = StandardScaler()
data_normalized = pd.DataFrame(scaler.fit_transform(data_cleaned), columns=data_cleaned.columns)

# Step 4: Apply Isolation Forest to Generate Anomalies (Assuming the anomaly column is the target)
from sklearn.ensemble import IsolationForest
model = IsolationForest(contamination=0.05, random_state=42)
data_normalized['anomaly'] = model.fit_predict(data_normalized)

# Prepare the data for SMOTE and CNN
X = data_normalized.drop(columns=['anomaly']).values  # Features
y = data_normalized['anomaly'].apply(lambda x: 1 if x == 1 else 0).values  # Convert -1 to 0 for binary classification

# Step 5: Apply SMOTE to balance the dataset
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Convert labels to categorical (one-hot encoding)
y_resampled = to_categorical(y_resampled)

# Reshape the data to be suitable for CNN (samples, timesteps, features)
X_resampled = X_resampled.reshape(X_resampled.shape[0], X_resampled.shape[1], 1)  # Reshape to (samples, features, 1)

# Step 6: Split the Resampled Data into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)

# Step 7: Build the CNN Model
model = Sequential()

model.add(Conv1D(64, kernel_size=2, activation='relu', input_shape=(X_train.shape[1], 1)))  # Reduced kernel size to 2
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.5))

model.add(Conv1D(128, kernel_size=2, activation='relu'))  # Reduced kernel size to 2
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.5))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(2, activation='softmax'))

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

# Step 8: Train the Model
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))

# Step 9: Evaluate the Model
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_test_classes = np.argmax(y_test, axis=1)

print("Confusion Matrix:\n", confusion_matrix(y_test_classes, y_pred_classes))
print("Classification Report:\n", classification_report(y_test_classes, y_pred_classes))
print("ROC AUC Score:", roc_auc_score(y_test_classes, y_pred[:, 1]))
