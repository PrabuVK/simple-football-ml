import pandas as pd
from sklearn.linear_model import LogisticRegression

# Load data
data = pd.read_csv("data.csv")

# Separate input and output
X = data[["shots_on_target"]]
y = data["win"]

# Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Ask user for input
shots = int(input("Enter number of shots on target: "))

# Predict
prediction = model.predict([[shots]])

if prediction[0] == 1:
    print("The team will likely WIN ")
else:
    print("The team will likely LOSE ")