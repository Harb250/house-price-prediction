# ── app.py — Our FastAPI Backend ──

# FastAPI is the framework that handles HTTP requests and responses
from fastapi import FastAPI

# BaseModel is used to define the structure of incoming data
# It automatically validates that data is the correct type
from pydantic import BaseModel

from fastapi.middleware.cors import CORSMiddleware

# We need these for data manipulation and prediction
import pandas as pd
import numpy as np
import joblib

# ── Initialize the FastAPI application ──
# This creates our API with a name and description
# These appear automatically in the documentation
app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using ML — built by Charbel",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load the saved model and defaults ──
# joblib.load reads the saved pipeline from disk
# This happens ONCE when the server starts — not on every request
model    = joblib.load("models/ridge_model.pkl")
defaults = joblib.load("models/feature_defaults.pkl")

print("Model loaded successfully ✅")

# ── Define the input data structure ──
# This tells FastAPI exactly what fields to expect
# Optional fields have default values
# If user doesn't send them, we use our defaults
class HouseFeatures(BaseModel):
    # These are the fields the user actually knows
    gr_liv_area:     float = 1500   # above ground living area sq ft
    bedroom_abv_gr:  int   = 3      # number of bedrooms
    full_bath:       int   = 2      # number of full bathrooms
    garage_cars:     int   = 1      # garage capacity
    overall_qual:    int   = 5      # quality rating 1-10
    year_built:      int   = 1990   # year built
    neighborhood:    str   = "NAmes"# neighborhood name
    total_bsmt_sf:   float = 800    # basement area sq ft

# ── Health check endpoint ──
# This lets us verify the API is running
# Visit http://localhost:8000/health to check
@app.get("/health")
def health_check():
    return {"status": "running", "model": "Ridge Regression"}

# ── Main prediction endpoint ──
# This is where the magic happens
# @app.post means this endpoint accepts POST requests
# POST is used when sending data to a server
@app.post("/predict")
def predict_price(features: HouseFeatures):

    # Step 1: Start with default values for all 79 features
    # This fills in everything the user didn't provide
    input_data = defaults.copy()

    # Step 2: Override defaults with what the user actually provided
    input_data['GrLivArea']    = features.gr_liv_area
    input_data['BedroomAbvGr'] = features.bedroom_abv_gr
    input_data['FullBath']     = features.full_bath
    input_data['GarageCars']   = features.garage_cars
    input_data['OverallQual']  = features.overall_qual
    input_data['YearBuilt']    = features.year_built
    input_data['Neighborhood'] = features.neighborhood
    input_data['TotalBsmtSF']  = features.total_bsmt_sf

    # Step 3: Convert to DataFrame
    # Our pipeline expects a DataFrame, not a dictionary
    input_df = pd.DataFrame([input_data])

    # Step 4: Run the prediction
    # The pipeline automatically handles scaling and encoding
    log_prediction = model.predict(input_df)[0]

    # Step 5: Reverse the log transformation
    # We trained on log(price), so we reverse to get actual dollars
    predicted_price = np.expm1(log_prediction)

    # Step 6: Return the result as JSON
    return {
        "predicted_price":        round(predicted_price, 2),
        "predicted_price_formatted": f"${predicted_price:,.0f}",
        "model_used":             "Ridge Regression",
        "confidence_note":        "Prediction based on Ames, Iowa housing data"
    }

# ── Run the server ──
# This block runs only when you execute app.py directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)