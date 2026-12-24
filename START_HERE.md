# Start VEYRA

## Linux / macOS

```bash
cd veyra
chmod +x install.sh
./install.sh
.venv/bin/veyra
```

## Windows

```powershell
cd veyra
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m veyra
```

Or double-click `run_ai.bat`. For the optional local web UI use
`run_web_ui.bat` or `python -m veyra.web_ui`.

## First checks

```bash
python -m veyra.cli.main status
python -m veyra.cli.main models list
python -m veyra.cli.main config validate
python -m pytest -q
```

Inside the assistant:

```text
/status
/help
teach CN is Computer Networks
/memory
```

## Key docs

- `README.md` — features, CLI, providers, training and environment limits.
- `docs/audit_report.md` — baseline audit of the original repository.
- `docs/development_roadmap.md` — implementation status by phase.
- `docs/training.md` — custom pretraining/SFT and LoRA/QLoRA instructions.
- `docs/kaggle_training.md` — Kaggle GPU workflow.

Do not put arbitrary data into training without checking its license/terms,
auditing it, cleaning/deduplicating, and creating train/validation/test splits.
Do not commit model weights or datasets to Git.
