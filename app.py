from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("flight_fare_model.pkl")

# Load feature columns
feature_columns = joblib.load("feature_columns.pkl")


# Preprocess user input
def preprocess_input(
    airline,
    source,
    destination,
    route,
    additional_info,
    journey_day,
    journey_month,
    departure_hour,
    departure_minute,
    arrival_hour,
    arrival_minute,
    duration_minutes,
    total_stops
):

    input_data = {
        "Airline": airline,
        "Source": source,
        "Destination": destination,
        "Route": route,
        "Additional_Info": additional_info,
        "Journey_Day": journey_day,
        "Journey_Month": journey_month,
        "Departure_Hour": departure_hour,
        "Departure_Minute": departure_minute,
        "Arrival_Hour": arrival_hour,
        "Arrival_Minute": arrival_minute,
        "Duration_Minutes": duration_minutes,
        "Total_Stops": total_stops
    }

    # Convert dictionary into DataFrame
    input_df = pd.DataFrame([input_data])

    # One-hot encoding
    input_df = pd.get_dummies(
        input_df,
        columns=[
            "Airline",
            "Source",
            "Destination",
            "Route",
            "Additional_Info"
        ],
        drop_first=False
    )

    # Match exactly with training columns
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return input_df


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get values from HTML form
    airline = request.form["airline"]
    source = request.form["source"]
    destination = request.form["destination"]
    route = request.form["route"]
    additional_info = request.form["additional_info"]

    journey_day = int(request.form["journey_day"])
    journey_month = int(request.form["journey_month"])

    departure_hour = int(request.form["departure_hour"])
    departure_minute = int(request.form["departure_minute"])

    arrival_hour = int(request.form["arrival_hour"])
    arrival_minute = int(request.form["arrival_minute"])

    duration_minutes = int(request.form["duration_minutes"])
    total_stops = int(request.form["total_stops"])


    # Preprocess input
    input_df = preprocess_input(
        airline,
        source,
        destination,
        route,
        additional_info,
        journey_day,
        journey_month,
        departure_hour,
        departure_minute,
        arrival_hour,
        arrival_minute,
        duration_minutes,
        total_stops
    )


    # Make prediction
    prediction = model.predict(input_df)

    predicted_price = round(prediction[0], 2)


    # Display prediction
    return render_template(
        "index.html",
        prediction=predicted_price
    )


if __name__ == "__main__":
    app.run(debug=True)