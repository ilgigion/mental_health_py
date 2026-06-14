from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import glob
import os

app = FastAPI(title="Social Media & Mental Health API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = 'data'

datasets = {}
csv_files = glob.glob(os.path.join(DATA_DIR, '*.csv'))
for file in csv_files:
    name = os.path.basename(file).replace('.csv', '')
    datasets[name] = pd.read_csv(file)

class RecordCreate(BaseModel):
    dataset: str
    record: Dict[str, Any]

@app.get("/")
def root():
    return {
        "message": "Social Media & Mental Health API",
        "datasets": list(datasets.keys()),
        "endpoints": {
            "GET /data": "Retrieve filtered dataset records with pagination",
            "POST /data": "Add a new record to a dataset"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "datasets_loaded": len(datasets)}

@app.get("/data")
def get_data(
    dataset: str = Query(..., description="Dataset name"),
    limit: int = Query(100, ge=1, le=1000, description="Number of records"),
    offset: int = Query(0, ge=0, description="Number of records to skip")
):
    if dataset not in datasets:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset}' not found")
    df = datasets[dataset]
    total = len(df)
    if offset >= total:
        raise HTTPException(status_code=400, detail="Offset exceeds dataset size")
    subset = df.iloc[offset:offset + limit]
    return {
        "dataset": dataset,
        "total_records": total,
        "returned": len(subset),
        "offset": offset,
        "limit": limit,
        "data": subset.to_dict(orient='records')
    }

@app.post("/data")
def create_record(record_create: RecordCreate):
    dataset = record_create.dataset
    record = record_create.record
    if dataset not in datasets:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset}' not found")
    df = datasets[dataset]
    for key in record.keys():
        if key not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{key}' not found in dataset '{dataset}'")
    new_row = pd.DataFrame([record])
    datasets[dataset] = pd.concat([df, new_row], ignore_index=True)
    return {
        "message": "Record added successfully",
        "dataset": dataset,
        "new_total": len(datasets[dataset])
    }

@app.get("/datasets")
def list_datasets():
    info = {}
    for name, df in datasets.items():
        info[name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns)
        }
    return info