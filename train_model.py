import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

df = pd.read_csv("data/bangalore.csv")

def convert_sqft(x):
    try:
        if "-" in str(x):
            a, b = map(float, str(x).split("-"))
            return (a + b) / 2
        return float(x)
    except:
        return np.nan

df["total_sqft"] = df["total_sqft"].apply(convert_sqft)
df["bhk"] = df["size"].apply(lambda x: int(str(x).split(" ")[0]) if pd.notnull(x) else np.nan)
df = df.dropna(subset=["total_sqft", "bath", "price", "bhk"])

df["price_per_sqft"] = df["price"] * 100000 / df["total_sqft"]
df = df[(df["price_per_sqft"] > 2000) & (df["price_per_sqft"] < 15000)]

loc_counts = df["location"].value_counts()
rare = loc_counts[loc_counts <= 10].index
df["location"] = df["location"].apply(lambda x: "other" if x in rare else x)

X = df[["area_type", "location", "bhk", "total_sqft", "bath"]]
y = df["price"]

cat = ["area_type", "location"]
num = ["bhk", "total_sqft", "bath"]

pre = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                  ("num", "passthrough", num)]
)

model = Pipeline(steps=[("preprocessor", pre),
                       ("regressor", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = float(np.sqrt(mse))
r2 = r2_score(y_test, y_pred)

cv = cross_val_score(model, X, y, cv=5, scoring="r2")

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/bangalore_model.pkl")
joblib.dump({"r2": float(r2), "rmse": rmse, "cv_r2": float(cv.mean())}, "model/metrics.pkl")

print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2: {r2:.2f}")
print(f"CV_R2: {cv.mean():.2f}")
