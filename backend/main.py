from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import io
from ml_models import engine

app = FastAPI(title="ML Models API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictReq(BaseModel):
    features: List[float]

@app.post("/api/regression/train")
async def train_regression(
    dataset_type: str = Form(...),
    model_type: str = Form(...),
    target_col: str = Form(None),
    file: UploadFile = File(None)
):
    try:
        if dataset_type == "default":
            df = engine.load_default_dataset('regression')
            target_col = "target"
        elif dataset_type == "upload" and file:
            content = await file.read()
            df = pd.read_csv(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Invalid dataset configuration")
            
        res = engine.train_regression(df, target_col, model_type)
        return {"success": True, "message": f"{model_type} trained successfully.", "data": res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/regression/predict")
def predict_regression(req: PredictReq):
    try:
        res = engine.predict_regression(req.features)
        return {"success": True, "prediction": res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/classification/train")
async def train_classification(
    dataset_type: str = Form(...),
    model_type: str = Form(...),
    target_col: str = Form(None),
    file: UploadFile = File(None)
):
    try:
        if dataset_type == "default":
            df = engine.load_default_dataset('classification')
            target_col = "target"
        elif dataset_type == "upload" and file:
            content = await file.read()
            df = pd.read_csv(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Invalid dataset configuration")
            
        res = engine.train_classification(df, target_col, model_type)
        return {"success": True, "message": f"{model_type} trained successfully.", "data": res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/classification/predict")
def predict_classification(req: PredictReq):
    try:
        res = engine.predict_classification(req.features)
        return {"success": True, "prediction": res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
