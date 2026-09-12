# Contributing

## Development environment

```powershell
python -m pip install -e ".[dev,vision,evaluation]"
pytest -q
ruff check src tests
```

Keep changes focused and add tests for new behavior. Do not commit model
weights, datasets, generated images, logs, local machine paths, or credentials.

## Pull requests

Describe the purpose of the change, affected files, validation commands, and
known limitations. Changes involving model behavior, datasets, or evaluation
metrics should also document licenses, data splits, and reproducibility notes.
