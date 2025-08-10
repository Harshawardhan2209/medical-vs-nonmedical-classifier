# Notebooks Directory

This directory contains Jupyter notebooks for data exploration, experimentation, and analysis.

## Naming Convention

Use descriptive names with prefixes:
- `01_data_exploration.ipynb`
- `02_preprocessing_analysis.ipynb` 
- `03_model_training.ipynb`
- `04_evaluation.ipynb`

## Usage

1. Start Jupyter from the project root:
   ```bash
   jupyter notebook
   ```

2. Navigate to this directory and open/create notebooks

3. Use relative imports to access the `src/` modules:
   ```python
   import sys
   sys.path.append('../src')
   from src.preprocessing import text_cleaner
   ```
