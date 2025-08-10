# Medical vs Non-Medical Text Classifier

A machine learning classifier to distinguish between medical and non-medical text content.

## Project Structure

```
├─ src/
│  ├─ extractors/         # Feature extraction modules
│  ├─ preprocessing/      # Text preprocessing utilities
│  ├─ model/             # ML model implementations
│  ├─ pipeline/          # Training and inference pipelines
│  └─ utils/             # General utility functions
├─ data/                 # Dataset storage
├─ notebooks/            # Jupyter notebooks for exploration
├─ tests/               # Unit and integration tests
├─ requirements.txt     # Python dependencies
└─ README.md           # This file
```

## Setup

1. Clone the repository:
```bash
git clone https://github.com/<username>/medical-vs-nonmedical-classifier.git
cd medical-vs-nonmedical-classifier
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install pre-commit hooks:
```bash
pre-commit install
```

## Development

This project uses several code quality tools:
- **black**: Code formatting
- **isort**: Import sorting
- **flake8**: Linting

These are automatically run via pre-commit hooks before each commit.

## Usage

[Add usage instructions here]

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

## License

[Add license information here]
