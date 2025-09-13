from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and dataset
model = joblib.load("model/bangalore_model.pkl")
df = pd.read_csv("data/bangalore.csv")

# 🛠️ Add bhk column from size (since CSV doesn’t have bhk directly)
df['bhk'] = df['size'].apply(lambda x: int(str(x).split(' ')[0]) if pd.notnull(x) else 0)

@app.route('/')
def welcome():
    return render_template("welcome.html")

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        area_type = request.form['area_type']
        location = request.form['location']
        bhk = int(request.form['bhk'])
        total_sqft = float(request.form['total_sqft'])
        bath = int(request.form['bath'])

        # Create input row
        row = pd.DataFrame([{
            "area_type": area_type,
            "location": location,
            "bhk": bhk,
            "total_sqft": total_sqft,
            "bath": bath
        }])

        # Predict price
        prediction = round(model.predict(row)[0], 2)

        # Model metrics (from training evaluation)
        r2 = 0.80
        rmse = 36.29

        # 📊 Sample dataset points for scatter plot
        sample_df = df.sample(100, random_state=42)[['total_sqft', 'price', 'bhk', 'bath']]
        scatter_x = sample_df['total_sqft'].tolist()
        scatter_y = sample_df['price'].tolist()
        scatter_bhk = sample_df['bhk'].tolist()
        scatter_bath = sample_df['bath'].tolist()

        # 📊 Avg price per location for bar chart
        location_avg = df.groupby("location")["price"].mean().sort_values(ascending=False).head(10)
        locations = location_avg.index.tolist()
        prices = location_avg.values.tolist()

        return render_template("result.html",
                               prediction=prediction,
                               r2=r2,
                               rmse=rmse,
                               input_data=row.iloc[0],
                               scatter_x=scatter_x,
                               scatter_y=scatter_y,
                               scatter_bhk=scatter_bhk,
                               scatter_bath=scatter_bath,
                               locations=locations,
                               prices=prices)

    # For GET request → show input form
    area_types = sorted(df['area_type'].dropna().unique())
    locations = sorted(df['location'].dropna().unique())
    return render_template("form.html", area_types=area_types, locations=locations)

if __name__ == '__main__':
    app.run(debug=True)
