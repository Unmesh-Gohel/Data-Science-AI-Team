## Autogen DS Toolkit

A lightweight, PyTorch-based multi-agent toolkit for data science workflows with optional Microsoft AutoGen integration.

### 🌟 Features

- **Web UI**: Modern drag-and-drop interface for dataset management
- **Multi-Agent System**: Automated data analysis and ML pipeline execution
- **Multiple Data Formats**: Support for CSV, Excel, and JSON files
- **Real-time Results**: Live pipeline execution and result visualization
- **AutoGen Integration**: Optional integration with Microsoft AutoGen

### 📦 Installation

```bash
pip install -r requirements.txt
```

### 🚀 Quick Start

#### Option 1: Web UI (Recommended)

Start the web interface:

**Windows:**
```bash
start_web_ui.bat
```

**Linux/Mac:**
```bash
python start_web_ui.py
```

Then open your browser to: **http://localhost:8000**

#### Option 2: Command Line

```bash
python examples/run_pipeline.py
```

### 🎯 Using the Web UI

1. **Upload Dataset**: Drag and drop your CSV, Excel, or JSON file
2. **Select Target Column**: Choose the column you want to predict
3. **Run Pipeline**: Click "Run Pipeline" to start the ML workflow
4. **View Results**: See analysis reports and model performance

### 💻 Use as a Library

```python
from autogen_ds_toolkit import ProjectManagerAgent

pm = ProjectManagerAgent()
result = pm.execute(data_source=df, target_column="target")
print(result.status)
```

### 🤖 AutoGen Integration

```python
from autogen_ds_toolkit.autogen_integration import build_autogen_team

team = build_autogen_team()
report = team["autogen"]["tools"]["run_pipeline"](df, "target")
print(report)
```

### 🔧 API Endpoints

The web application provides the following REST API:

- `POST /api/upload` - Upload a dataset
- `GET /api/datasets` - List all datasets
- `GET /api/datasets/{id}` - Get dataset details
- `DELETE /api/datasets/{id}` - Delete a dataset
- `POST /api/pipeline/run` - Run ML pipeline
- `GET /api/pipeline/results` - Get all pipeline results

### 📁 Project Structure

```
autogen_ds_toolkit/
├── app.py                  # FastAPI web application
├── start_web_ui.py         # Startup script (Python)
├── start_web_ui.bat        # Startup script (Windows)
├── static/
│   └── index.html         # Web UI
├── uploads/               # Uploaded datasets (created automatically)
├── base.py                # Base agent class
├── data_analyst.py        # Data analysis agent
├── data_engineer.py       # Data engineering agent
├── ml_engineer.py         # ML training agent
├── project_manager.py     # Orchestration agent
└── examples/
    └── run_pipeline.py    # CLI example
```


