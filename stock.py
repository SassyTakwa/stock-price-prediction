import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import yfinance as yf 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

stock = yf.download(
    "AAPL", 
    start="2015-01-01", 
    end="2024-01-01", 
    auto_adjust=True
    )
print(stock.shape)
print(stock.head())

plt.figure(figsize=(10,5))
plt.plot(stock['Close'])
plt.title("Apple Stock Price")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.show()

data = stock[['Close']]
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)
X = []
Y = []

for i in range (60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])
    Y.append(scaled_data[i, 0])
X = np.array(X)
Y = np.array(Y)
X = X.reshape(X.shape[0], -1)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, shuffle=False)

model = LinearRegression()
model.fit(X_train, Y_train)
print("Model trained successfully!")

predictions = model.predict(X_test)
predictions= scaler.inverse_transform(predictions.reshape(-1,1))
Y_test_real = scaler.inverse_transform(Y_test.reshape(-1,1))

plt.figure(figsize=(10,5))
plt.plot(Y_test_real, label="Real Price")
plt.plot(predictions, label="Predicted Price ")
plt.legend()
plt.title("Stock Price Prediction")
plt.show(
    
)