"""
FastAPI Web Application for Autogen DS Toolkit
Provides a drag-and-drop interface for dataset management and ML pipeline execution.
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from project_manager import ProjectManagerAgent

app = FastAPI(title="Autogen DS Toolkit", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage for uploaded datasets
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# In-memory storage for dataset metadata
datasets: Dict[str, Dict[str, Any]] = {}

# Global pipeline results
pipeline_results: Dict[str, Any] = {}


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI."""
    html_path = Path("static/index.html")
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse(content="<h1>Autogen DS Toolkit</h1><p>UI not found. Please ensure static/index.html exists.</p>")


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a dataset file (CSV, Excel, JSON)."""
    # File size limit: 100MB
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB in bytes

    try:
        # Read file content
        contents = await file.read()

        # Validate file size
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size: {MAX_FILE_SIZE / (1024*1024):.0f}MB"
            )

        # Determine file type and parse
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension == ".csv":
            df = pd.read_csv(io.BytesIO(contents))
        elif file_extension in [".xlsx", ".xls"]:
            df = pd.read_excel(io.BytesIO(contents))
        elif file_extension == ".json":
            df = pd.read_json(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_extension}")
        
        # Generate unique ID
        dataset_id = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Save file
        file_path = UPLOAD_DIR / f"{dataset_id}{file_extension}"
        with open(file_path, "wb") as f:
            f.write(contents)
        
        # Store metadata
        datasets[dataset_id] = {
            "id": dataset_id,
            "filename": file.filename,
            "path": str(file_path),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "uploaded_at": datetime.now().isoformat(),
            "preview": df.head(10).to_dict(orient="records"),
        }
        
        return JSONResponse(content={
            "success": True,
            "dataset_id": dataset_id,
            "metadata": datasets[dataset_id],
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/datasets")
async def list_datasets():
    """List all uploaded datasets."""
    return JSONResponse(content={
        "success": True,
        "datasets": list(datasets.values()),
    })


@app.get("/api/datasets/{dataset_id}")
async def get_dataset(dataset_id: str):
    """Get details of a specific dataset."""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    return JSONResponse(content={
        "success": True,
        "dataset": datasets[dataset_id],
    })


@app.delete("/api/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """Delete a dataset."""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    # Delete file
    file_path = Path(datasets[dataset_id]["path"])
    if file_path.exists():
        file_path.unlink()
    
    # Remove from storage
    del datasets[dataset_id]
    
    return JSONResponse(content={
        "success": True,
        "message": "Dataset deleted successfully",
    })


@app.post("/api/pipeline/run")
async def run_pipeline(request: Dict[str, Any]):
    """Run the ML pipeline on a dataset."""
    try:
        dataset_id = request.get("dataset_id")
        target_column = request.get("target_column")
        model_configs = request.get("model_configs", [
            {"hidden_dims": [64, 32], "lr": 0.001, "epochs": 50},
        ])
        
        if not dataset_id or not target_column:
            raise HTTPException(status_code=400, detail="dataset_id and target_column are required")
        
        if dataset_id not in datasets:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        # Load dataset
        file_path = datasets[dataset_id]["path"]
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == ".csv":
            df = pd.read_csv(file_path)
        elif file_extension in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
        elif file_extension == ".json":
            df = pd.read_json(file_path)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        # Verify target column exists
        if target_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{target_column}' not found in dataset. Available columns: {list(df.columns)}"
            )
        
        # Run pipeline
        pm = ProjectManagerAgent()
        result = pm.execute(
            data_source=df,
            target_column=target_column,
            model_configs=model_configs,
        )
        
        # Store results
        pipeline_id = f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        pipeline_results[pipeline_id] = {
            "id": pipeline_id,
            "dataset_id": dataset_id,
            "target_column": target_column,
            "status": result.status.name,
            "message": result.message,
            "timestamp": result.timestamp,
            "analysis": None,
            "models": None,
        }
        
        # Extract detailed results if available
        if result.status.name == "COMPLETED" and hasattr(pm, 'project_results'):
            if 'analysis' in pm.project_results:
                pipeline_results[pipeline_id]["analysis"] = pm.project_results['analysis'].data.get('report', {})
            if 'models' in pm.project_results:
                pipeline_results[pipeline_id]["models"] = pm.project_results['models'].data
        
        return JSONResponse(content={
            "success": True,
            "pipeline_id": pipeline_id,
            "result": pipeline_results[pipeline_id],
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/pipeline/results")
async def get_pipeline_results():
    """Get all pipeline results."""
    return JSONResponse(content={
        "success": True,
        "results": list(pipeline_results.values()),
    })


@app.get("/api/pipeline/results/{pipeline_id}")
async def get_pipeline_result(pipeline_id: str):
    """Get a specific pipeline result."""
    if pipeline_id not in pipeline_results:
        raise HTTPException(status_code=404, detail="Pipeline result not found")
    
    return JSONResponse(content={
        "success": True,
        "result": pipeline_results[pipeline_id],
    })


if __name__ == "__main__":
    import uvicorn
    
    # Create static directory if it doesn't exist
    Path("static").mkdir(exist_ok=True)
    
    print("Starting Autogen DS Toolkit Web Server...")
    print("Visit http://localhost:8000 to access the UI")
    uvicorn.run(app, host="0.0.0.0", port=8000)


