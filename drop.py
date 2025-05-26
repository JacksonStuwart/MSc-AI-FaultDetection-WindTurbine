import os
import pandas as pd

# Folder containing the CSV files
folder_path = 's'  # Update with your folder path

# List to hold the dataframes
df_list = []

# Iterate through all the files in the folder
for filename in os.listdir(folder_path):
    if filename.endswith('.csv'):
        file_path = os.path.join(folder_path, filename)
        # Read each CSV file and append it to the list
        df = pd.read_csv(file_path)
        df_list.append(df)

# Combine all dataframes into one
combined_df = pd.concat(df_list, ignore_index=True)

# Save the combined dataframe to a new CSV file
output_file_path = 'combined_data.csv'  # Update with your desired output file name
combined_df.to_csv(output_file_path, index=False)

print(f"All files combined into {output_file_path}")
