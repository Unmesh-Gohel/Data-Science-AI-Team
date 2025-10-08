## Autogen DS Toolkit

A lightweight, PyTorch-based multi-agent toolkit for data science workflows with optional Microsoft AutoGen integration.

### Install

```bash
pip install -r requirements.txt
```

### Run the example

```bash
python examples/run_pipeline.py
```

### Use as a library

```python
from autogen_ds_toolkit import ProjectManagerAgent

pm = ProjectManagerAgent()
result = pm.execute(data_source=df, target_column="target")
print(result.status)
```

### AutoGen integration

```python
from autogen_ds_toolkit.autogen_integration import build_autogen_team

team = build_autogen_team()
report = team["autogen"]["tools"]["run_pipeline"](df, "target")
print(report)
```


