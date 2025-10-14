# 🚀 Quick Start Guide - Autogen DS Toolkit Web UI

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Starting the Web UI

### Windows
Simply double-click `start_web_ui.bat` or run:
```bash
start_web_ui.bat
```

### Linux/Mac
```bash
python start_web_ui.py
```

The web interface will be available at: **http://localhost:8000**

## Using the Web Interface

### 1. Upload Your Dataset

**Drag & Drop:**
- Simply drag your CSV, Excel (.xlsx, .xls), or JSON file onto the upload zone
- The file will be automatically uploaded and parsed

**Click to Browse:**
- Click on the upload zone to open a file browser
- Select your dataset file

### 2. View Your Datasets

After uploading, you'll see your dataset card showing:
- 📄 **Filename**
- 📊 **Number of rows**
- 📋 **Number of columns**
- **Column names** (click to preview data)

### 3. Run ML Pipeline

**Steps:**
1. Click **"Run Pipeline"** button on any dataset card
2. Select the **target column** (the column you want to predict)
3. Adjust hyperparameters:
   - **Learning Rate**: Default 0.001
   - **Epochs**: Default 50
4. Click **"Run Pipeline"** to start

**What happens:**
- Data Engineer: Cleans and prepares your data
- Data Analyst: Performs exploratory data analysis
- ML Engineer: Trains PyTorch neural network models
- Project Manager: Orchestrates the entire workflow

### 4. View Results

The pipeline will show:
- ✅ **Status**: COMPLETED or FAILED
- 📝 **Message**: Execution details
- 📊 **Analysis Report**: Statistical insights
- 🎯 **Model Performance**: Training metrics

## Supported File Formats

| Format | Extensions | Notes |
|--------|-----------|-------|
| CSV | `.csv` | Comma-separated values |
| Excel | `.xlsx`, `.xls` | Microsoft Excel files |
| JSON | `.json` | JSON array of objects |

## Features

### Dataset Management
- ✅ Upload multiple datasets
- ✅ Preview dataset contents
- ✅ View column information and data types
- ✅ Delete datasets when no longer needed

### Pipeline Execution
- ✅ Automated data cleaning
- ✅ Exploratory data analysis
- ✅ Neural network training
- ✅ Multiple model configurations
- ✅ Real-time progress updates

### API Access
You can also interact with the backend programmatically:

```python
import requests

# Upload dataset
with open('data.csv', 'rb') as f:
    response = requests.post('http://localhost:8000/api/upload', 
                           files={'file': f})
    dataset_id = response.json()['dataset_id']

# Run pipeline
response = requests.post('http://localhost:8000/api/pipeline/run',
                        json={
                            'dataset_id': dataset_id,
                            'target_column': 'target',
                            'model_configs': [{
                                'hidden_dims': [64, 32],
                                'lr': 0.001,
                                'epochs': 50
                            }]
                        })
```

## Tips & Tricks

1. **Start Simple**: Begin with a small dataset to test the pipeline
2. **Check Data Quality**: Preview your dataset before running the pipeline
3. **Multiple Configurations**: You can run the pipeline multiple times with different hyperparameters
4. **Save Results**: Pipeline results are stored in memory during the session

## Troubleshooting

**Problem**: Upload fails
- **Solution**: Ensure your file is in CSV, Excel, or JSON format
- Check that the file is not corrupted

**Problem**: Pipeline fails
- **Solution**: Verify that the target column exists in your dataset
- Ensure the target column contains numeric values for regression
- Check that your dataset has enough data (at least 10 rows recommended)

**Problem**: Server won't start
- **Solution**: Ensure port 8000 is not already in use
- Check that all dependencies are installed: `pip install -r requirements.txt`

## Example Datasets

The toolkit works best with regression datasets. Here's a quick example:

```python
import pandas as pd
import numpy as np

# Create sample dataset
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'feature1': np.random.randn(n),
    'feature2': np.random.randn(n),
    'feature3': np.random.randn(n),
    'target': np.random.randn(n)
})

data.to_csv('sample_dataset.csv', index=False)
```

Then upload `sample_dataset.csv` through the web interface!

## Need Help?

- Check the main README.md for more details
- Review the example in `examples/run_pipeline.py`
- Inspect the API documentation at http://localhost:8000/docs (when server is running)

---

**Happy ML Pipeline Building! 🎉**


