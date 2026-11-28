import io
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


app = FastAPI(
    title="California House Price Prediction API",
    description="Machine Learning API for predicting California house prices",
    version="1.0.0"
)


# Load trained model and features
model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")


# Input schema
class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median Income of Neighbourhood")
    HouseAge: float = Field(gt=0, description="Average age of house in the block")
    AveRooms: float = Field(gt=0, description="Average number of rooms in the house")
    AveBedrms: float = Field(gt=0, description="Average number of bedrooms in the house")
    Population: float = Field(gt=0, description="Total Population of the block")
    AveOccup: float = Field(gt=0, description="Average number of household members in the block")
    Latitude: float = Field(ge=32, le=42, description="Latitude of California")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude of California")


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "California House Prediction API",
        "status": "running",
        "endpoint": "Send POST request to /predict"
    }


# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "features": features,
        "avg_error": "$39,000"
    }


# Single house prediction
@app.post("/predict")
def predict(house: HouseFeatures):

    try:
        input_data = pd.DataFrame([{
            "MedInc": house.MedInc,
            "HouseAge": house.HouseAge,
            "AveRooms": house.AveRooms,
            "AveBedrms": house.AveBedrms,
            "Population": house.Population,
            "AveOccup": house.AveOccup,
            "Latitude": house.Latitude,
            "Longitude": house.Longitude
        }])

        # Match training feature order
        input_data = input_data[features]

        # Prediction
        predicted = model.predict(input_data)[0]

        # Convert into dollars
        price_usd = predicted * 100000

        return {
            "predicted_price": f"${price_usd:,.0f}",
            "predicted_price_short": f"${predicted:.2f} hundred thousands",
            "estimated_error_range": (
                f"${max(0, price_usd - 39000):,.0f} "
                f"to ${price_usd + 39000:,.0f}"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# Multiple house prediction through CSV file
@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):

    # Check file extension
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file only"
        )

    try:
        # Read uploaded file
        contents = await file.read()

        # Convert CSV into DataFrame
        df = pd.read_csv(io.BytesIO(contents))

        # Required columns
        required_columns = [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]

        # Check missing columns
        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {', '.join(missing_columns)}"
            )

        # Check empty CSV
        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file has no data rows"
            )

        # Match training feature order
        input_data = df[features]

        # Make predictions
        predictions = model.predict(input_data)

        # Convert into dollars
        df["predicted_price_usd"] = predictions * 100000

        # Format predicted prices
        df["predicted_price_usd"] = df["predicted_price_usd"].apply(
            lambda x: f"${x:,.0f}"
        )

        # Convert DataFrame into CSV
        output = df.to_csv(index=False)

        # Return downloadable CSV
        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=predictions.csv"
            }
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )