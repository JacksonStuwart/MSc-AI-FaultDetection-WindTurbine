import pandas as pd

# Load the CSV file
df = pd.read_csv('combined_data.csv')

# Drop the last two columns
df = df.iloc[:, :-2]

# Save the modified DataFrame to a new CSV file (or overwrite the original)
df.to_csv('time_series_data.csv', index=False)

print("Last two columns dropped successfully!")
