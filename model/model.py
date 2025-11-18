import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Step 1: Load the CSV file into a DataFrame
try:
    df = pd.read_csv('train3.csv')
    print("DataFrame loaded successfully!")
except FileNotFoundError:
    print("Error: The file 'train3.csv' was not found.")
    exit() # Exit if the file is not found

# Step 2: Convert timestamp to datetime and select features
df['time'] = pd.to_datetime(df['time'])
df.set_index('time', inplace=True)
features = ['Clock_Error_ns', 'Orbit_Error_X_m', 'Orbit_Error_Y_m', 'Orbit_Error_Z_m']
data = df[features]

print("\nSelected features with time index:")
print(data.head())

# Step 3: Normalization and Scaling
data_values = data.values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data_values)

print("\nScaled data (first 5 rows):")
print(scaled_data[:5])

# Step 4: Sequence Generation
def create_sequences(data, look_back, predict_steps):
    X, y = [], []
    for i in range(len(data) - look_back - predict_steps):
        # Input sequence (look-back window)
        X.append(data[i:(i + look_back), :])
        
        # Output sequence (the future values to predict)
        y.append(data[(i + look_back):(i + look_back + predict_steps), :])
    return np.array(X), np.array(y)

# Set the window size and prediction horizon
look_back = 96 # 24 hours of 15-minute intervals
predict_steps = 1 # Predict the next 15-minute interval

# Create the sequences
X, y = create_sequences(scaled_data, look_back, predict_steps)

print("\nShape of X (input sequences):", X.shape)
print("Shape of y (output sequences):", y.shape)

# Your data is now ready to be split and used for model training.