# 🚀 Quick Start Guide

Get the Safety Notification Classifier running in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (optional, for cloning)

## Installation (3 minutes)

### Option 1: Quick Setup (Recommended)

```bash
# 1. Clone or download the repository
git clone <repository-url>
cd adb-smart-for-safety

# 2. Run the automated setup script (Windows)
python -m venv safety_venv
safety_venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(d) for d in ['stopwords','punkt','averaged_perceptron_tagger','maxent_ne_chunker','words','vader_lexicon']]"

# For macOS/Linux, use:
# source safety_venv/bin/activate
```

### Option 2: Manual Setup

```bash
# 1. Create virtual environment
python -m venv safety_venv

# 2. Activate environment
# Windows:
safety_venv\Scripts\activate
# macOS/Linux:
source safety_venv/bin/activate

# 3. Install packages
pip install -r requirements.txt

# 4. Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('maxent_ne_chunker'); nltk.download('words'); nltk.download('vader_lexicon')"
```

## Generate Sample Data (30 seconds)

```bash
python data_generator.py --output data/sample_df.csv --num_records 1000
```

Expected output:
```
Generating 1000 safety notification records...
Saving to data/sample_df.csv...
✓ Successfully generated 1000 records
```

## Run Your First Model (1 minute)

```bash
python example_workflow.py
```

You should see:
```
================================================================================
🔒 AI-Powered Safety Notification Classifier - Example Workflow
================================================================================

[1/6] Setting up configuration...
   ✓ Configuration complete

[2/6] Loading data...
   ✓ Loaded 1000 records
   
[3/6] Preprocessing data...
   ✓ Preprocessed 950 records
   
[4/6] Training LDA model...
   ✓ LDA training complete
   ✓ Coherence Score: 0.4521
   
[5/6] Extracting topic keywords...
   ✓ Top topics discovered
   
[6/6] Generating classification results...
   ✓ Generated results for 950 notifications
```

## Quick Test

### Test 1: Data Loading
```python
from data_processing import DataLoader
from conf.config import GlobalConfigs

configs = GlobalConfigs(local_run=True)
loader = DataLoader(configs)
df = loader.read()
print(f"✓ Loaded {len(df)} records")
```

### Test 2: Preprocessing
```python
from data_processing import Preprocessor

preprocessor = Preprocessor(df)
preprocessed_df = preprocessor.execute_steps()
print(f"✓ Preprocessed {len(preprocessed_df)} records")
```

### Test 3: Model Training
```python
from models import LDA
from conf.config import BaseModelConfigs

base_configs = BaseModelConfigs()
lda_model = LDA(base_configs, preprocessed_df)
results = lda_model.execute_main_steps()
print(f"✓ Model trained, coherence: {results.coherence:.4f}")
```

## Common Issues & Solutions

### Issue: "ModuleNotFoundError: No module named 'sklearn'"
**Solution**: 
```bash
pip install scikit-learn
```

### Issue: "FileNotFoundError: data/sample_df.csv not found"
**Solution**: 
```bash
python data_generator.py --output data/sample_df.csv --num_records 1000
```

### Issue: "Resource stopwords not found"
**Solution**: 
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')
nltk.download('vader_lexicon')
```

### Issue: Slow BERT model download
**Solution**: This is normal on first run. The model (~90MB) is downloaded once and cached.

## Next Steps

Now that everything is working:

1. **Explore the code**: Start with [example_workflow.py](example_workflow.py)
2. **Try different models**: Experiment with K-means and BERTopic
3. **Customize**: Modify configurations in [conf/config.py](conf/config.py)
4. **Visualize**: Use the plotting utilities
5. **Track experiments**: Set up MLflow (see [SETUP.md](SETUP.md))

## Quick Reference

### Generate More Data
```bash
# More records
python data_generator.py --num_records 5000

# Different date range
python data_generator.py --start_date 2023-01-01 --end_date 2024-12-31

# Custom output
python data_generator.py --output my_data.csv --num_records 2000 --seed 123
```

### Train Specific Models
```python
# LDA
from models import LDA
lda = LDA(base_configs, df)
lda.train()

# K-means
from models import Kmeans
kmeans = Kmeans(base_configs, df)
kmeans.train()

# BERT
from models import BertModel
bert = BertModel(base_configs, df)
bert.train()
```

### Get Results
```python
# Topic keywords
keywords = lda.get_topic_keywords(n_words=20)

# Document classification
results = lda.generate_combined_dataframe()

# Visualizations
figures = lda.visualize_topic_keywords()
```

## Performance Tips

- **Start small**: Test with 500-1000 records first
- **Use LDA first**: Fastest to train, good baseline
- **BERT takes time**: First run downloads model (~5 min)
- **Cache data**: Preprocessed data is saved automatically

## Getting Help

- 📖 **Full Documentation**: See [README.md](README.md)
- 🔧 **Setup Issues**: Check [SETUP.md](SETUP.md)
- 💡 **Examples**: Review [example_workflow.py](example_workflow.py)
- 🐛 **Bugs**: Open an issue on GitHub

## Success Checklist

- [ ] Virtual environment activated
- [ ] Dependencies installed (`pip list` shows sklearn, nltk, etc.)
- [ ] NLTK data downloaded
- [ ] Sample data generated (data/sample_df.csv exists)
- [ ] Example workflow runs without errors
- [ ] Can import models successfully

If all checked, you're ready to go! 🎉

---

**Time to first model**: ~5 minutes  
**Next**: Try [example_workflow.py](example_workflow.py) or read [README.md](README.md)
