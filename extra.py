import scipy.io
import pandas as pd

# Load the .mat file
mat = scipy.io.loadmat('IMS second test/2nd_test-4sensor.mat')

# Create a dictionary to hold data for each sensor
data_dict = {}
for variable_name in ['S1', 'S2', 'S3', 'S4']:
    specific_data = mat[variable_name].flatten()  # Flatten the array if it's multidimensional
    data_dict[variable_name] = specific_data

# Convert the dictionary to a DataFrame
df = pd.DataFrame(data_dict)

# Save the DataFrame to a CSV file
csv_filename = 'sensor_data.csv'
df.to_csv(csv_filename, index=False)

print(f"Data has been exported to {csv_filename}")
