# Setup Guide

## Quick Start

### 1. Clone and Setup Environment

```bash
# Clone repository
git clone https://github.com/yourusername/adb-smart-for-safety.git
cd adb-smart-for-safety

# Create virtual environment
python -m venv safety_venv

# Activate virtual environment
# On Windows:
safety_venv\Scripts\activate
# On macOS/Linux:
source safety_venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download NLTK Data

```python
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('maxent_ne_chunker'); nltk.download('words'); nltk.download('vader_lexicon')"
```

Or run in Python interpreter:
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')
nltk.download('vader_lexicon')
```

### 3. Generate Sample Data

```bash
python data_generator.py --output data/sample_df.csv --num_records 1000
```

### 4. Verify Installation

```python
# Test imports
python -c "from models import LDA, BertModel, Kmeans; print('✓ Models imported successfully')"
python -c "from data_processing import DataLoader, Preprocessor; print('✓ Data processing imported successfully')"
python -c "from evaluators import Evaluator; print('✓ Evaluators imported successfully')"
```

## Configuration

### Using Your Own Data

If you have your own safety notification data:

1. Ensure your CSV has the required columns:
   - `incident_id`: Unique identifier
   - `creation_date`: Timestamp
   - `category_code`: Category identifier
   - `facility_code`: Facility/location code
   - `short_description`: Brief text
   - `detailed_description`: Full text details

2. Place your data file in the `data/` directory

3. Update `conf/config_paths.py` if using a different filename

### Environment Variables (Optional)

If using database connectors, create a `.env` file:

```bash
# Example .env file (for Snowflake integration)
SNOWFLAKE_USER=your_username
SNOWFLAKE_ROLE=your_role
SNOWFLAKE_AUTHENTICATOR=externalbrowser
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_WAREHOUSE=your_warehouse
SNOWFLAKE_DATABASE=your_database
SNOWFLAKE_SCHEMA=your_schema
SNOWFLAKE_PASSWORD=your_password
```

## Running Tests

```bash
# Run all tests
pytest tests.py -v

# Run with coverage
pytest tests.py --cov=. --cov-report=html
```

## MLflow Tracking

To use MLflow for experiment tracking:

```bash
# Start MLflow UI
mlflow ui --backend-store-uri file:///path/to/your/project/mlruns

# Open browser to http://localhost:5000
```

## Troubleshooting

### Common Issues

**1. Import errors**
```bash
# Ensure you're in the virtual environment
which python  # Should point to safety_venv/bin/python

# Reinstall requirements
pip install --upgrade -r requirements.txt
```

**2. NLTK data not found**
```python
# Download all required NLTK data at once
import nltk
nltk.download('all')  # This downloads everything (may take time)
```

**3. Memory issues with large datasets**
- Reduce `sample_size` in `GlobalConfigs`
- Use stratified sampling in `data_processing.py`
- Consider processing data in batches

**4. BERT model download issues**
- Ensure internet connection is stable
- The sentence-transformers library will auto-download models on first use
- Models are cached in `~/.cache/torch/sentence_transformers/`

## Development Setup

For development and contributions:

```bash
# Install development dependencies
pip install pytest flake8 black mypy

# Run code formatter
black .

# Run linter
flake8 .

# Run type checker
mypy .
```

## Next Steps

After setup, try:
1. Run the example in the main README
2. Experiment with different model parameters in `conf/config.py`
3. Visualize results using the plotting utilities
4. Explore MLflow for experiment tracking
