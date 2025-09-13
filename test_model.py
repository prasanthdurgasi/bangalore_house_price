import argparse
import pandas as pd
import joblib

parser = argparse.ArgumentParser()
parser.add_argument("--area_type", required=True)
parser.add_argument("--location", required=True)
parser.add_argument("--bhk", type=int, required=True)
parser.add_argument("--total_sqft", type=float, required=True)
parser.add_argument("--bath", type=int, required=True)
args = parser.parse_args()

model = joblib.load("model/bangalore_model.pkl")

row = pd.DataFrame([{
    "area_type": args.area_type,
    "location": args.location,
    "bhk": args.bhk,
    "total_sqft": args.total_sqft,
    "bath": args.bath
}])

pred = float(model.predict(row)[0])
print(f"{pred:.2f}")
