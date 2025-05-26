import pandas as pd

# Load the CSV files
extracted_features = pd.read_csv('extracted_features.csv')
sensor_data = pd.read_csv('sensor_data.csv')

# Get the number of records in each file
num_extracted_features = extracted_features.shape[0]
num_sensor_data = sensor_data.shape[0]

print(f"Number of records in extracted_features.csv: {num_extracted_features}")
print(f"Number of records in sensor_data.csv: {num_sensor_data}")

# Check if all the signals were processed
if num_extracted_features < num_sensor_data:
    print("There is a discrepancy in the number of records. Not all sensor data was processed into features.")
else:
    print("The number of records matches. All sensor data seems to have been processed.")
