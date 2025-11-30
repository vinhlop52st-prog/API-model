# main.py

import os
import traceback
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ValidationError

import config
from src import model
from src import processing

app = FastAPI(
    title="Air Pollution Prediction API",
    description="API for air pollution prediction using GAT-CNN-Transformer model."
)


class InputCSVSchema(BaseModel):
    """Schema for validating input CSV rows."""
    datetime: str
    location_id: str
    lat: float
    lon: float
    pm10_cams: float | None = None
    pm2_5_cams: float | None = None
    carbon_monoxide_cams: float | None = None
    nitrogen_dioxide_cams: float | None = None
    sulphur_dioxide_cams: float | None = None
    ozone_cams: float | None = None
    temperature_2m: float | None = None
    relative_humidity_2m: float | None = None
    precipitation: float | None = None
    rain: float | None = None
    wind_speed_10m: float | None = None
    wind_direction_10m: float | None = None
    pressure_msl: float | None = None


class PredictionResponse(BaseModel):
    status: str
    message: str
    predictions: Dict[str, Any] | None = None


# Global state to cache model and artifacts across requests
artifacts = {}


@app.on_event("startup")
def load_model_and_artifacts():
    """Load model once at startup to avoid reloading per request."""
    global artifacts
    try:
        loaded_data = model.load_artifacts()
        artifacts.update(loaded_data)

        # Build edge_index once since graph structure is fixed
        edge_index = processing.build_edge_index(
            coords_map=artifacts['coords_map'],
            label_encoder=artifacts['label_encoder'],
            max_dist_km=config.MAX_DISTANCE_KM,
            device=config.DEVICE
        )
        artifacts['edge_index'] = edge_index

        print("Server ready!")

    except Exception as e:
        print("ERROR: Failed to load model or artifacts.")
        print(traceback.format_exc())
        raise RuntimeError("Failed to initialize model.") from e


def perform_prediction(location_id: str | None = None):
    """Core prediction logic shared by both endpoints."""
    YOUR_CSV_FILE = "data1.csv"  # TODO: make configurable

    try:
        if not os.path.exists(YOUR_CSV_FILE):
            raise HTTPException(
                status_code=404,
                detail=f"File not found: {YOUR_CSV_FILE}"
            )

        try:
            # location_id must be string for consistent encoding
            df = pd.read_csv(YOUR_CSV_FILE, dtype={config.LOCATION_COL: str})
        except Exception as read_err:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot read CSV file. Error: {read_err}"
            )

        if df.empty:
            raise HTTPException(status_code=400, detail="Input CSV file is empty.")

        records = df.to_dict('records')

        # Validate each row against schema
        validated_data: List[InputCSVSchema] = []
        try:
            validated_data = [InputCSVSchema(**row) for row in records]
        except ValidationError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Data format error in CSV file: {e.errors()}"
            )

        df_clean = pd.DataFrame([row.dict() for row in validated_data])
        df_clean[config.DATETIME_COL] = pd.to_datetime(df_clean[config.DATETIME_COL])

        print(f"[INFO] Filtering {len(df_clean)} rows to get latest data...")
        df_clean = df_clean.sort_values(by=[config.LOCATION_COL, config.DATETIME_COL])

        # +24 because lag_24h feature will create NaN for first 24 rows
        ROWS_NEEDED_PER_LOCATION = config.HISTORY + 24

        df_latest = (
            df_clean.groupby(config.LOCATION_COL)
            .tail(ROWS_NEEDED_PER_LOCATION)
            .reset_index(drop=True)
        )
        print(f"[INFO] Filtered to {len(df_latest)} rows (latest data from stations).")

        df_features = processing.create_features(df_latest)

        # Drop rows with NaN after feature engineering
        df_final_input = df_features.dropna(subset=artifacts['all_feature_cols'])

        # Strict check: model expects exactly HISTORY timesteps for all nodes
        expected_count = config.HISTORY * artifacts['num_nodes']
        if len(df_final_input) != expected_count:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Insufficient data. After filtering {ROWS_NEEDED_PER_LOCATION} rows/station "
                    f"and dropna, expected {expected_count} records, "
                    f"but got {len(df_final_input)}. "
                    f"Ensure CSV has at least {ROWS_NEEDED_PER_LOCATION} valid rows per station."
                )
            )

        data_array = processing.transform_to_array(
            df=df_final_input,
            label_encoder=artifacts['label_encoder'],
            all_feature_cols=artifacts['all_feature_cols'],
            num_nodes=artifacts['num_nodes'],
            num_features=artifacts['num_features']
        )

        data_scaled = processing.scale_input_data(
            data_array=data_array,
            feature_scaler=artifacts['feature_scaler'],
            num_features=artifacts['num_features']
        )

        # unsqueeze(0) adds batch dimension: (T,N,F) -> (1,T,N,F)
        input_tensor = torch.from_numpy(data_scaled).float().unsqueeze(0)

        predictions_scaled = artifacts['predictor'].predict(
            input_tensor,
            artifacts['edge_index']
        )

        predictions_inversed = processing.inverse_transform_output(
            predictions_scaled,
            artifacts['pollutant_scaler']
        )

        output_json = format_prediction_to_json(
            predictions_inversed,
            artifacts['label_encoder'],
            config.POLLUTANT_COLS
        )

        final_predictions = output_json

        # Filter by specific location if requested
        if location_id:
            if location_id not in output_json:
                raise HTTPException(
                    status_code=404,
                    detail=f"Location ID not found: '{location_id}'. Valid IDs: {list(output_json.keys())}"
                )
            final_predictions = {location_id: output_json[location_id]}

        return PredictionResponse(
            status="success",
            message=f"Prediction completed (latest data) from file: {YOUR_CSV_FILE}",
            predictions=final_predictions
        )

    except HTTPException as http_err:
        # Re-raise HTTP errors as-is
        raise http_err
    except ValueError as ve:
        return PredictionResponse(
            status="error",
            message=f"Data processing error: {str(ve)}",
            predictions=None
        )
    except Exception as e:
        print("ERROR during prediction:")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/predict", response_model=PredictionResponse)
def predict_air_quality(
    location_id: str | None = Query(
        None,
        description="Specific station ID (e.g. '2539'). If empty, returns all 31 stations."
    )
):
    """Original endpoint for backward compatibility."""
    return perform_prediction(location_id)


@app.post("/api/forecast", response_model=PredictionResponse)
def forecast_air_quality(
    location_id: str | None = Query(
        None,
        description="Specific station ID (e.g. '2539'). If empty, returns all 31 stations."
    )
):
    """New endpoint to match Flask backend's ModelAPIClient."""
    return perform_prediction(location_id)


def format_prediction_to_json(pred_array, label_encoder, pollutant_cols):
    """
    Convert model output to hierarchical JSON format:
    {station_id: {T+1: {pollutant: value}}}
    """
    pred_array = pred_array.squeeze(0)  # remove batch dim
    output = {}
    station_names = label_encoder.classes_

    for n_idx, station_name in enumerate(station_names):
        output[station_name] = {}
        for h_idx in range(config.HORIZON):
            step_name = f"T+{h_idx + 1}"  # T+1, T+2, ..., T+8
            output[station_name][step_name] = {}
            for p_idx, poll_name in enumerate(pollutant_cols):
                value = pred_array[h_idx, n_idx, p_idx]
                output[station_name][step_name][poll_name] = round(float(value), 4)

    return output


if __name__ == "__main__":
    # reload=True only for development, disable in production
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)