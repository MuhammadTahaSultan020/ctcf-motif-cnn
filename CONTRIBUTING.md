# Contributing

Issues and pull requests are welcome. Please:

- Select seeds/models on the validation split only; never on the test set.
- Report new numbers with the exact script, seed and package versions
  (`requirements.txt` / `environment.yml`).
- Do not commit regenerable synthetic arrays or downloaded genome files
  (see `.gitignore`); scripts regenerate/download them.
- Run the smoke tests before opening a PR: `python -m pytest tests/ -q`.
