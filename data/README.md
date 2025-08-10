# Data Directory

This directory contains datasets used for training and testing the medical vs non-medical text classifier.

## Structure

```
data/
├── raw/           # Original, unprocessed datasets
├── processed/     # Cleaned and preprocessed data
└── external/      # External datasets and references
```

## Usage

- Place raw datasets in the `raw/` subdirectory
- Processed/cleaned data should go in `processed/`
- External datasets or reference materials in `external/`

**Note**: Data files are excluded from git tracking by default. See `.gitignore` for details.
