import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping

# --- Data Preparation (assumes a file 'train3.csv' exists) ---

# Load the data
try:
    df = pd.read_csv('train3.csv')
    print("DataFrame loaded successfully!")
except FileNotFoundError:
    print("Error: The file 'train3.csv' was not found.")
    exit()

# Convert 'time' column to datetime and set as index
df['time'] = pd.to_datetime(df['time'])
df.set_index('time', inplace=True)

# Select the error columns
features = ['Clock_Error_ns', 'Orbit_Error_X_m', 'Orbit_Error_Y_m', 'Orbit_Error_Z_m']
data = df[features]
data_values = data.values

# Normalize the data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data_values)

# Create sequences for LSTM
def create_sequences(data, look_back, predict_steps):
    X, y = [], []
    for i in range(len(data) - look_back - predict_steps):
        X.append(data[i:(i + look_back), :])
        y.append(data[(i + look_back):(i + look_back + predict_steps), :])
    return np.array(X), np.array(y)

look_back = 96  # 24 hours of 15-minute intervals
predict_steps = 1 # Predict the next 15-minute interval

X, y = create_sequences(scaled_data, look_back, predict_steps)

# Reshape y to be 2D for splitting and training
y = y.reshape(y.shape[0], y.shape[1] * y.shape[2])

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# --- LSTM Model Building and Training ---

# Define the model architecture
model = Sequential()
# First LSTM layer with 100 units, returns sequences for the next LSTM layer
model.add(LSTM(units=100, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))

# Second LSTM layer
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))

# Output layer that predicts the 4 features
model.add(Dense(units=predict_steps * len(features)))

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Define early stopping to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train the model
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping],
    verbose=1
)

print("\nModel training complete.")
print(model.summary())

# The trained model is now stored in the 'model' variable
# You can save it for future use with model.save('lstm_model.h5')
