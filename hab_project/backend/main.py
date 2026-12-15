from pathlib import Path
from datetime import datetime, timezone
from threading import Lock

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    Float,
    String
)
from sqlalchemy.orm import declarative_base, sessionmaker


# ==================================================
# FastAPI application
# ==================================================

app = FastAPI(title="HAB Fish Monitoring API")


# ==================================================
# Random Forest Model
# ==================================================

MODEL_PATH = Path(__file__).parent / "random_forest_hab_3sensor_model.pkl"

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Random Forest model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Random Forest model loaded successfully.")


# ==================================================
# SQLite Database
# ==================================================

DATABASE_PATH = Path(__file__).parent / "hab_data.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


# ==================================================
# Database Table
# ==================================================

class PredictionRecord(Base):

    __tablename__ = "prediction_records"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    timestamp = Column(
        String,
        nullable=False
    )

    temperature = Column(
        Float,
        nullable=False
    )

    ph = Column(
        Float,
        nullable=False
    )

    conductivity = Column(
        Float,
        nullable=False
    )

    hab_prediction = Column(
        Integer,
        nullable=False
    )

    risk_label = Column(
        String,
        nullable=False
    )

    hab_probability = Column(
        Float,
        nullable=False
    )


# Create database and table automatically
Base.metadata.create_all(bind=engine)

print("SQLite database ready.")


# ==================================================
# Latest Sensor Data
# ==================================================

latest_sensor_data = {
    "temperature": 0.0,
    "ph": 0.0,
    "conductivity": 0.0
}


# ==================================================
# Lock
# ==================================================

lock = Lock()


# ==================================================
# Request Model
# ==================================================

class SensorData(BaseModel):

    temperature: float
    ph: float
    conductivity: float


# ==================================================
# Home
# ==================================================

@app.get("/")
def home():

    return {
        "status": "HAB API is running",
        "model": "Random Forest",
        "database": "SQLite"
    }


# ==================================================
# Receive Sensor Data from NodeMCU
# ==================================================

@app.post("/sensor-data")
def receive_sensor_data(data: SensorData):

    global latest_sensor_data

    latest_sensor_data = {
        "temperature": data.temperature,
        "ph": data.ph,
        "conductivity": data.conductivity
    }

    return {
        "status": "Sensor data received",
        "data": latest_sensor_data
    }


# ==================================================
# Get Latest Sensor Data
# ==================================================

@app.get("/sensor-data")
def get_sensor_data():

    return latest_sensor_data


# ==================================================
# HAB Prediction
# ==================================================

@app.post("/predict")
def predict(data: SensorData):

    try:

        # --------------------------------------------------
        # Prepare model input
        # --------------------------------------------------

        features = pd.DataFrame([{

            "temp c":
                data.temperature,

            "ph":
                data.ph,

            "spcond (ms/cm)":
                data.conductivity

        }])


        # --------------------------------------------------
        # Prediction
        # --------------------------------------------------

        prediction = int(
            model.predict(features)[0]
        )


        # --------------------------------------------------
        # Probability
        # --------------------------------------------------

        probabilities = model.predict_proba(features)[0]

        classes = list(model.classes_)

        if 1 in classes:

            positive_index = classes.index(1)

            hab_probability = float(
                probabilities[positive_index]
            )

        else:

            hab_probability = 0.0


        # --------------------------------------------------
        # Risk Label
        # --------------------------------------------------

        risk_label = (

            "HAB detected"

            if prediction == 1

            else "HAB not detected"

        )


        # --------------------------------------------------
        # Timestamp
        # --------------------------------------------------

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()


        # --------------------------------------------------
        # Create Result
        # --------------------------------------------------

        result = {

            "timestamp":
                timestamp,

            "temperature":
                data.temperature,

            "ph":
                data.ph,

            "conductivity":
                data.conductivity,

            "hab_prediction":
                prediction,

            "risk_label":
                risk_label,

            "hab_probability":
                hab_probability

        }


        # ==================================================
        # Save Prediction to SQLite
        # ==================================================

        db = SessionLocal()

        try:

            record = PredictionRecord(

                timestamp=timestamp,

                temperature=data.temperature,

                ph=data.ph,

                conductivity=data.conductivity,

                hab_prediction=prediction,

                risk_label=risk_label,

                hab_probability=hab_probability

            )

            db.add(record)

            db.commit()

        finally:

            db.close()


        # ==================================================
        # Return Result
        # ==================================================

        return result


    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=f"Prediction failed: {str(e)}"

        )


# ==================================================
# Prediction History
# ==================================================

@app.get("/history")
def get_history():

    db = SessionLocal()

    try:

        records = (

            db.query(PredictionRecord)

            .order_by(
                PredictionRecord.id.desc()
            )

            .limit(100)

            .all()

        )


        history = []

        for record in records:

            history.append({

                "timestamp":
                    record.timestamp,

                "temperature":
                    record.temperature,

                "ph":
                    record.ph,

                "conductivity":
                    record.conductivity,

                "hab_prediction":
                    record.hab_prediction,

                "risk_label":
                    record.risk_label,

                "hab_probability":
                    record.hab_probability

            })


        return history


    finally:

        db.close()
