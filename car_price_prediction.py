import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

data = pd.read_csv("car data.csv")

label = LabelEncoder()

text_columns = ["Car_Name", "Fuel_Type", "Selling_type", "Transmission"]

for column in text_columns:
    data[column] = label.fit_transform(data[column])

X = data.drop("Selling_Price", axis=1)
y = data["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("R2 Score:", round(r2_score(y_test, predictions), 2))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 2))

sample = X.iloc[[0]]
predicted_price = model.predict(sample)

print("Predicted Car Price:", round(predicted_price[0], 2), "Lakhs")