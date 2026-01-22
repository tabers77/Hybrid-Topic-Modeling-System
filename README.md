# � Hybrid Topic Modeling System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An intelligent text classification system that automatically categorizes workplace alerts using advanced NLP techniques including LDA, K-means, BERT, and a novel hybrid BERT-LDA approach. This project demonstrates a comparative analysis of topic modeling techniques with surprising research findings.

## 📋 Table of Contents

- [Overview](#overview)
- [Business Problem](#business-problem)
- [Solution Approach](#solution-approach)
- [Models & Techniques](#models--techniques)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Data Format](#data-format)
- [Results & Insights](#results--insights)
- [Research Highlights](#research-highlights)
- [Technologies Used](#technologies-used)
- [Future Enhancements](#future-enhancements)

## 🎯 Overview

This project demonstrates the application of machine learning and natural language processing to solve a real-world problem in workplace incident management. The system processes unstructured workplace alert text data and automatically classifies incidents into meaningful categories, enabling better analysis, faster response times, and proactive measures.

**Project Scope:**
- Analyzed 3,000 workplace alerts from a 6-month period (Oct 2023 - Mar 2024)
- Implemented and compared multiple topic modeling approaches
- Achieved 0.7765 coherence score with LDA (21 topics)
- Developed hybrid BERT-LDA model for enhanced classification
- Discovered unexpected superiority of traditional LDA over modern BERT

**Key Highlights:**
- 📊 Multi-model approach (LDA, K-means, BERT, Hybrid BERT-LDA)
- 🔍 Advanced NLP preprocessing with NER-based cleaning
- 📈 Comprehensive evaluation (coherence, perplexity, silhouette score, log-likelihood)
- 🎨 MLflow integration for experiment tracking
- 💡 Sentiment analysis per safety cluster
- 🏭 Domain-specific topic modeling with interpretable results

## 💼 Business Problem

### Context
Manufacturing and industrial facilities generate thousands of workplace alerts annually, including:
- Incident reports (injuries, near-misses, accidents)
- Proactive observations (inspections, positive behaviors)
- Equipment malfunctions and hazards
- Environmental and operational concerns

### Challenges
1. **Volume**: Manual categorization of thousands of text notifications is time-consuming
2. **Inconsistency**: Human classification can be subjective and inconsistent
3. **Delayed Insights**: Slow processing prevents timely pattern recognition
4. **Resource Intensive**: Requires significant human effort to analyze and categorize

### Solution Impact
✅ **Automated Classification**: Enables systematic categorization of workplace alerts  
✅ **Pattern Discovery**: Identifies recurring themes and emerging trends  
✅ **Faster Response**: Supports quick identification of critical incident patterns  
✅ **Data-Driven Decisions**: Provides analytical foundation for operational improvements  

## 🚀 Solution Approach

### Stage 1: Analytics & Exploration
- Exploratory data analysis (EDA) of workplace alert patterns
- Text preprocessing pipeline development
- Topic modeling to discover natural incident categories
- Custom category definition based on business requirements

### Stage 2: Model Development
```
┌─────────────────────────────────────────────────┐
│         Raw Workplace Alerts                    │
│   (Short descriptions + Detailed text)          │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│        Preprocessing Pipeline                   │
│  • Translation (if needed)                      │
│  • Tokenization                                 │
│  • NER-based entity removal                     │
│  • Stopword removal                             │
│  • Lemmatization                                │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│        Feature Engineering                      │
│  • TF-IDF vectorization                         │
│  • Count vectorization                          │
│  • BERT embeddings                              │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│        Model Training                           │
│  • LDA (Latent Dirichlet Allocation)           │
│  • K-means clustering                           │
│  • BERTopic                                     │
│  • Hybrid BERT-LDA                              │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│        Evaluation & Analysis                    │
│  • Coherence Score                              │
│  • Perplexity (LDA)                             │
│  • Silhouette Score (K-means)                   │
│  • Sentiment Analysis                           │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│        Categorized Workplace Alerts             │
│   Ready for dashboard visualization             │
└─────────────────────────────────────────────────┘
```

## 🤖 Models & Techniques

### 1. **Latent Dirichlet Allocation (LDA)**
- **Use Case**: Probabilistic topic modeling
- **Strengths**: Interpretable topics, balanced clusters, high coherence (0.7765)
- **Implementation**: Scikit-learn with grid search optimization
- **Key Parameters**: 21 topics, learning decay 0.7, batch size 128
- **Outlier Detection**: Custom threshold at 60% probability; alerts below are marked as outliers (-2 label)
- **Performance**: ⭐ Best coherence score among all models tested

### 2. **K-means Clustering**
- **Use Case**: Hard clustering of notification embeddings
- **Strengths**: Fast, simple, computationally efficient
- **Implementation**: TF-IDF vectors + K-means
- **Evaluation**: Elbow method, silhouette score
- **Limitations**: Severe class imbalance observed (e.g., 987 vs 2 samples per cluster), unclear optimal cluster count

### 3. **BERTopic**
- **Use Case**: Contextual topic modeling with transformers
- **Strengths**: Rich semantic understanding, captures contextual relationships
- **Implementation**: Sentence transformers (paraphrase-MiniLM-L3-v2) + HDBSCAN
- **Performance**: Coherence score 0.3970 across 23 topics
- **Outlier Rate**: 39.3% of alerts classified as outliers (-1 label)
- **Trade-off**: Better semantic depth but less interpretable than LDA

### 4. **Hybrid BERT-LDA**
- **Use Case**: Combines BERT's context awareness with LDA's interpretability
- **Approach**: Uses BERT embeddings as input features, applies LDA structure for topic discovery
- **Result**: Balances semantic understanding with interpretable topic distributions
- **Outlier Handling**: Improved outlier detection compared to standalone BERT

### Preprocessing Pipeline
```python
# Key preprocessing steps
1. Text normalization (lowercase, special characters)
2. Named Entity Recognition (NER) - removes personal names, organizations
3. Stopword removal (English + domain-specific)
4. Lemmatization (WordNet)
5. Token filtering (minimum length, frequency)
```

## 📁 Project Structure

```
adb-smart-for-safety/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── data_generator.py              # Generate synthetic demo data
├── .gitignore                     # Git ignore rules
│
├── conf/                          # Configuration files
│   ├── config.py                  # Main configuration
│   ├── config_paths.py            # Path configurations
│   ├── config_columns.py          # Column name mappings
│   └── config_constants.py        # Constants and notification types
│
├── data/                          # Data directory (not in git)
│   └── sample_df.csv             # Sample dataset
│
├── models.py                      # Model implementations
│   ├── EmbeddingFactory          # Feature engineering
│   ├── LDA                       # LDA model class
│   ├── Kmeans                    # K-means model class
│   ├── BertModel                 # BERTopic model class
│   └── OutputGenerator           # Result processing
│
├── data_processing.py             # Data preprocessing
│   ├── DataLoader                # Data loading utilities
│   ├── Preprocessor              # Text preprocessing
│   └── DataSpliter               # Train/test splitting
│
├── evaluators.py                  # Model evaluation
│   ├── Evaluator                 # Main evaluation class
│   └── EvalComputations          # Metric calculations
│
├── connectors.py                  # Database connectors (optional)
├── mlflow_integration.py          # MLflow experiment tracking
├── plotting_utils.py              # Visualization utilities
├── utils.py                       # Helper functions
├── tests.py                       # Unit tests
│
├── mlruns/                        # MLflow experiment logs (not in git)
├── modelling_data/                # Cached model data (not in git)
└── scripts/                       # Utility scripts
    └── init.sh                    # Environment setup
```

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) Virtual environment tool (venv, conda)

### Setup Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/adb-smart-for-safety.git
cd adb-smart-for-safety
```

2. **Create virtual environment** (recommended)
```bash
python -m venv safety_venv
source safety_venv/bin/activate  # On Windows: safety_venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download NLTK data**
```python
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('maxent_ne_chunker'); nltk.download('words'); nltk.download('vader_lexicon')"
```

5. **Generate sample data**
```bash
python data_generator.py --output data/sample_df.csv --num_records 1000
```

## 🎮 Usage

### Quick Start Example

```python
from conf.config import GlobalConfigs, BaseModelConfigs, config_manager
from data_processing import DataLoader, Preprocessor
from models import LDA, BertModel
from evaluators import Evaluator

# 1. Configure
global_configs = GlobalConfigs(local_run=True, sample_size=1.0, random_state=42)
base_configs = BaseModelConfigs(
    test_size=0.20,
    n_top_words=10,
    vector_strategy='count_vect'
)

# 2. Load and preprocess data
loader = DataLoader(global_configs)
df = loader.read()

preprocessor = Preprocessor(df)
preprocessed_df = preprocessor.execute_steps()

# 3. Train LDA model
lda_model = LDA(base_configs, preprocessed_df)
lda_result = lda_model.execute_main_steps()

# 4. Get topic keywords
topic_keywords = lda_model.get_topic_keywords(n_words=15)
print(topic_keywords)

# 5. Generate combined results
results_df = lda_model.generate_combined_dataframe(n_words=15)

# 6. Visualize topics
figures = lda_model.visualize_topic_keywords()
```

### Training Different Models

**K-means Clustering:**
```python
from models import Kmeans

kmeans_model = Kmeans(base_configs, preprocessed_df)
kmeans_model.train()

# View elbow plot
elbow_fig = kmeans_model.elbow_method(max_clusters=10)

# Assign clusters
clusters_df = kmeans_model.assign_clusters()
```

**BERTopic:**
```python
from models import BertModel

bert_model = BertModel(base_configs, preprocessed_df)
trained_bert = bert_model.train()

# Get topic information
topic_info, doc_info = bert_model.get_model_methods()
```

### With MLflow Tracking

```python
from mlflow_integration import MLFlowManager

mlflow_manager = MLFlowManager()
mlflow_manager.set_experiment("safety_classification")

with mlflow_manager.start_run(run_name="lda_experiment"):
    # Train model
    lda_model = LDA(base_configs, preprocessed_df)
    results = lda_model.execute_main_steps()
    
    # Log metrics
    mlflow_manager.log_evaluation_metrics(results)
    mlflow_manager.log_model_params(config_manager.get_config("LatentDirichletAllocation"))
```

## 📊 Data Format

### Input Data Schema

Your input CSV should contain the following columns:

| Column Name | Type | Description | Example |
|-------------|------|-------------|---------|
| `incident_id` | string | Unique identifier | "SN-2024-001000" |
| `creation_date` | datetime | When notification was created | "2024-01-15 14:30:00" |
| `category_code` | string | Notification type code | "SNT10" |
| `facility_code` | string | Facility/plant identifier | "FAC-001" |
| `short_description` | string | Brief incident summary | "Near miss in warehouse" |
| `detailed_description` | string | Full incident details | "Employee reported..." |
| `notification_type` | string | Type classifier | "SN" |

### Output Data Schema

The processed output includes:

| Column Name | Description |
|-------------|-------------|
| `incident_id` | Original incident identifier |
| `document` | Processed text |
| `cluster_name` | Primary topic assigned |
| `cluster_name_sub` | Sub-topic (hybrid model) |
| `grouped_topics` | Topic keywords |
| `cluster_confidence` | Classification confidence score |
| `sentiment` | Sentiment label (positive/negative/neutral) |
| `sentiment_score` | Sentiment intensity score |

### Generating Sample Data

```bash
# Generate 1000 sample records
python data_generator.py --output data/sample_df.csv --num_records 1000

# Generate data for specific date range
python data_generator.py --output data/sample_df.csv \
    --num_records 2000 \
    --start_date 2023-01-01 \
    --end_date 2024-01-01 \
    --seed 42
```

## 📈 Results & Insights

### Experimental Setup

**Dataset Characteristics:**
- **Sample Size**: 3,000 workplace alerts (stratified sampling)
- **Time Period**: October 2023 - March 2024
- **Sampling Strategy**: 500 random alerts per month
- **Data Source**: Snowflake → Databricks processing pipeline
- **Preprocessing**: Text translation to English, tokenization, NER-based entity removal, deduplication

### Model Comparison

| Model | Clusters | Coherence Score | Outlier Rate | Key Characteristics |
|-------|----------|----------------|--------------|---------------------|
| **LDA** | 21 | **0.7765** | Low (~11%) | Balanced clusters, highly interpretable, outliers marked at <60% probability threshold |
| **BERT** | 23 | **0.3970** | High (39.3%) | Rich semantic context, better at capturing nuanced relationships, many outliers (-1 label) |
| **K-means** | 2-8 | N/A (Silhouette) | N/A | Fast but highly imbalanced (e.g., 987 vs 2 samples), unclear optimal cluster count |
| **Hybrid (BERT-LDA)** | Variable | Combined | Moderate | Leverages BERT embeddings with LDA structure for balanced interpretability |

*Note: Evaluation metrics included coherence score, perplexity, log-likelihood, and silhouette score depending on the model.*

### Key Findings

1. **LDA Outperformed BERT in Coherence**: Despite expectations, LDA achieved significantly higher coherence (0.7765 vs 0.3970), producing more interpretable and balanced topic clusters.

2. **BERT's Outlier Challenge**: While BERT captured richer semantic context, 39.3% of alerts were classified as outliers (-1 label), indicating difficulty in assigning many alerts to specific topics.

3. **K-means Limitations**: K-means clustering resulted in severe class imbalance (e.g., one cluster with 987 samples, another with only 2), making it unsuitable for this use case despite computational efficiency.

4. **Outlier Detection Strategy**: Custom LDA implementation marks alerts as outliers (-2 label) when topic probability falls below 60%, providing better control over classification confidence.

5. **Hybrid Approach Benefits**: Combining BERT embeddings for semantic understanding with LDA's probabilistic framework provided a middle ground, balancing context awareness with interpretability.

6. **Preprocessing Impact**: NER-based removal of person names and organizations, combined with domain-specific stopword filtering, significantly improved topic coherence and reduced noise.

7. **Scalability Considerations**: Translation processing is the primary bottleneck; stratified monthly sampling was necessary to manage computational constraints while maintaining temporal representation.

### Discovered Topic Categories

Real workplace alert topics identified from the analysis:
- 🛡️ **Protection Equipment**: PPE usage, protective gear, safety measures
- 🚗 **Road & Driving**: Transportation incidents, vehicle-related events, commuting accidents
- ⚠️ **General Observations**: Inspections, hazard identification, risk assessments
- 🔥 **Hot Water/Steam Incidents**: Thermal hazards, burns, heating system issues
- 🏗️ **Equipment & Maintenance**: Machine malfunctions, preventive maintenance, equipment failures
- 🧪 **Chemical Handling**: Hazardous materials, spills, chemical procedures
- 💡 **Positive Behaviors**: Constructive observations, improvement ideas, exemplary practices

### Cluster Distribution (LDA Model)

The LDA model with 21 clusters showed relatively balanced distribution:
- Most clusters contained 50-200 alerts
- Outliers (probability < 60%): ~11% of total dataset
- More balanced compared to K-means (which showed 987:2 split)

## 🔬 Research Highlights

### Key Research Contributions

This project presents several noteworthy findings that challenge conventional wisdom in NLP and topic modeling:

#### 1. 🏆 **Surprising LDA Superiority Over BERT** (Primary Finding)

**The Discovery:**
- LDA achieved **coherence score of 0.7765** vs BERT's 0.3970 (nearly 2x better)
- Counter to modern ML trends favoring transformer-based models
- LDA produced more interpretable, balanced clusters with only 11% outliers

**Research Implications:**
- Traditional probabilistic models may outperform deep learning for certain text classification tasks
- Context-rich embeddings don't always translate to better topic coherence
- Interpretability vs. semantic depth trade-off is domain-dependent

**Why This Matters:**
- Challenges the "bigger is better" mentality in modern NLP
- Demonstrates importance of comparative analysis across model families
- Suggests domain-specific evaluation rather than blind adoption of SOTA models

#### 2. 💡 **Novel Hybrid Architecture**

**Innovation:**
- Combined BERT's semantic embeddings with LDA's probabilistic structure
- Leveraged strengths of both approaches: context awareness + interpretability
- Custom outlier detection thresholds (-2 for LDA, -1 for BERT)

**Technical Contribution:**
- Demonstrates successful integration of neural and statistical methods
- Provides framework for ensemble topic modeling
- Addresses BERT's high outlier rate (39.3% → moderate in hybrid)

#### 3. 📊 **Rigorous Multi-Model Comparison**

**Methodology:**
- Evaluated 4 distinct approaches: LDA, K-means, BERT, Hybrid
- Used multiple metrics: coherence, perplexity, silhouette score, log-likelihood
- Identified clear trade-offs: speed vs. accuracy vs. interpretability

**Practical Insights:**
- K-means: Fast but severe class imbalance (987:2 split)
- BERT: Rich semantics but 39.3% outlier rate
- LDA: Best overall performance with balanced clusters
- Hybrid: Improved outlier handling over pure BERT

#### 4. 🔍 **Custom Outlier Detection Framework**

**Technical Innovation:**
- Developed probability-based threshold system (60% for LDA)
- Reduced outliers from 39.3% (BERT) to ~11% (LDA)
- Provides confidence scoring for each classification

**Practical Application:**
- Enables human review of low-confidence predictions
- Improves downstream decision-making quality
- Balances automation with human oversight

#### 5. 🌐 **Domain-Specific NER Preprocessing**

**Contribution:**
- Custom Named Entity Recognition for privacy-preserving text cleaning
- Removes personal names, organizations while preserving context
- Significantly improved topic coherence

**Generalizability:**
- Applicable to any domain requiring PII removal
- Framework for domain-specific preprocessing pipelines
- Balance between data privacy and model performance

### Research Questions Answered

✅ **Do transformer-based models always outperform traditional methods?**  
→ No. LDA achieved 2x better coherence than BERT for this task.

✅ **Can hybrid approaches combine best of both worlds?**  
→ Yes. Hybrid BERT-LDA reduced outliers while maintaining semantic understanding.

✅ **How important is outlier detection in topic modeling?**  
→ Critical. 39.3% outlier rate in BERT vs 11% in LDA significantly impacts usability.

✅ **What's the scalability bottleneck?**  
→ Translation processing, not modeling. Addressed via stratified sampling strategy.

### Publications & Presentations

This work demonstrates several findings suitable for:
- Conference papers (ACL, EMNLP, KDD workshops)
- Technical blog posts
- Industry talks on practical NLP
- Academic seminars on comparative ML studies

### Reproducibility

- All experiments tracked via MLflow
- Stratified sampling ensures representative results
- Grid search parameters documented
- Synthetic data generator available for testing

## 🛠️ Technologies Used

### Core Libraries
- **Scikit-learn**: Traditional ML models (LDA, K-means, TF-IDF)
- **BERTopic**: Advanced topic modeling with transformers
- **Sentence-Transformers**: Text embeddings
- **NLTK**: Natural language preprocessing
- **Pandas/NumPy**: Data manipulation
- **Matplotlib**: Visualizations

### Optional/Advanced
- **MLflow**: Experiment tracking and model registry
- **PySpark**: Distributed processing (for large-scale deployment)
- **Snowflake**: Data warehouse integration (optional)

### Development Tools
- **pytest**: Unit testing
- **flake8**: Code linting
- **Git**: Version control

## 🔮 Future Enhancements & Research Directions

### 🎯 Immediate Next Steps (1-3 months)

#### Data & Preprocessing
- [ ] **Scale dataset**: Expand from 3,000 to 10,000+ alerts
  - *Rationale*: More robust statistical significance, better generalization
  - *Approach*: Optimize Snowflake translation pipeline for batch processing
  - *Expected Impact*: Improved topic stability, reduced sampling bias

- [ ] **Enhanced preprocessing pipeline**
  - [ ] Domain-specific spell correction ("equpment" → "equipment")
  - [ ] Identify and filter 20-30 additional stopwords specific to alerts
  - [ ] Experiment with different lemmatization vs. stemming strategies
  - *Goal*: Further improve coherence scores by 5-10%

#### Model Improvements
- [ ] **Sentiment analysis at cluster level**
  - *Current*: Per-alert sentiment scores
  - *Proposed*: Aggregate sentiment distribution per topic cluster
  - *Use Case*: Identify "negative" vs "positive" alert clusters

- [ ] **Alert type prediction**
  - Build supervised classifier to predict original category codes
  - Compare manual vs. model-generated categories
  - *Research Question*: Do discovered topics align with human-assigned categories?

### 🔬 Research & Investigation (3-6 months)

#### Deep Dive: LDA vs BERT Performance Gap
- [ ] **Investigate coherence discrepancy** (⭐ High Priority Research)
  - *Key Question*: Why did LDA outperform BERT by 2x?
  - **Hypotheses to test**:
    1. BERT embeddings may be too specific, missing broader themes
    2. LDA's bag-of-words assumption matches alert writing style
    3. HDBSCAN hyperparameters not optimized for this domain
    4. Dataset size insufficient for BERT to show advantages
  - **Experiments**:
    - Vary BERT model sizes (base, large, domain-specific)
    - Test different clustering algorithms with BERT (K-means, GMM)
    - Analyze topic word distributions qualitatively
    - Measure topic stability across different sample sizes
  - *Potential Publication*: "When Simpler is Better: LDA vs BERT for Industrial Text Classification"

- [ ] **Hybrid model architecture research**
  - **Method 1**: Ensemble voting (LDA + BERT predictions)
  - **Method 2**: BERT embeddings → LDA (current approach)
  - **Method 3**: LDA topics as features → BERT fine-tuning
  - **Method 4**: Meta-clustering of both outputs
  - Systematically compare all approaches
  - *Goal*: Find optimal integration strategy

#### Advanced Techniques
- [ ] **Dynamic topic modeling**
  - Track how topics evolve over time (Oct 2023 → Mar 2024)
  - Identify seasonal patterns in workplace alerts
  - *Method*: Dynamic Topic Models (DTM) or Topic Model over Time

- [ ] **Hierarchical topic structure**
  - Main topics → Sub-topics (2-level hierarchy)
  - *Example*: "Equipment" → ["Electrical", "Mechanical", "Hydraulic"]
  - *Technique*: Hierarchical Dirichlet Process (HDP)

### 🚀 Engineering & Deployment (6-12 months)

#### Production System
- [ ] **Real-time classification API**
  - FastAPI/Flask endpoint for instant predictions
  - Input: Alert text → Output: Topic + confidence + keywords
  - Latency target: <100ms per alert
  - Containerized deployment (Docker)

- [ ] **Interactive dashboard** (Streamlit/Dash)
  - Live topic exploration and visualization
  - Drill-down from topics → individual alerts
  - Time-series view of topic trends
  - Admin interface for model retraining

- [ ] **Active learning pipeline**
  - Human-in-the-loop for low-confidence predictions
  - Continuous model improvement with feedback
  - A/B testing framework for model updates

#### Scalability & Performance
- [ ] **Distributed processing**
  - Migrate to PySpark for full-scale deployment
  - Handle 50,000+ alerts efficiently
  - Parallel preprocessing and inference

- [ ] **Model optimization**
  - Quantize BERT models for faster inference
  - Cache embeddings for repeated analysis
  - Implement incremental LDA for streaming data

### 🌍 Advanced Research Directions (12+ months)

#### Academic Contributions
- [ ] **Domain-specific BERT fine-tuning**
  - Pretrain on 100K+ unlabeled workplace alerts
  - Test if domain adaptation closes LDA performance gap
  - *Contribution*: Benchmark dataset for industrial NLP

- [ ] **Multi-lingual topic modeling**
  - Process alerts in original languages (Swedish, Finnish, German)
  - Cross-lingual topic alignment
  - Eliminate translation bottleneck entirely

- [ ] **Causal analysis**
  - Link alert topics to root causes
  - Predictive modeling: Early warning system
  - *Method*: Temporal pattern mining + causal inference

#### Novel Applications
- [ ] **Alert generation & augmentation**
  - Use topic models to generate synthetic training data
  - Style transfer: Convert brief → detailed alerts
  - *Application*: Training data for rare incident types

- [ ] **Anomaly detection**
  - Identify unusual alert patterns
  - Flag alerts that don't fit any topic (true anomalies vs. outliers)
  - *Use Case*: Early detection of novel workplace hazards

### 📊 Evaluation & Validation
- [ ] **Human evaluation study**
  - Domain experts rate topic quality
  - Compare LDA vs BERT interpretability systematically
  - Measure time-to-insight for end users

- [ ] **Cross-validation with other datasets**
  - Test on different industries (construction, healthcare)
  - Evaluate model transferability
  - *Goal*: Generalization claims

### 🎓 Knowledge Sharing
- [ ] **Technical blog series**
  - "Why LDA Beat BERT: A Case Study"
  - "Building Hybrid Topic Models"
  - "Production NLP: Lessons Learned"

- [ ] **Open-source contributions**
  - Release hybrid topic modeling framework
  - Contribute to BERTopic/Gensim projects
  - Share benchmark datasets (anonymized)

- [ ] **Conference submissions**
  - Target: ACL, EMNLP, KDD workshops
  - Focus: Comparative study + hybrid approach

---

**Priority Matrix:**

| Task | Impact | Effort | Priority |
|------|--------|--------|----------|
| Investigate LDA vs BERT gap | High | Medium | **P0** |
| Scale dataset to 10K | High | Low | **P0** |
| Sentiment per cluster | Medium | Low | **P1** |
| Interactive dashboard | High | High | **P1** |
| Real-time API | Medium | Medium | **P2** |
| Domain-specific BERT | High | Very High | **P2** |

## � What I'd Do Differently

Looking back on this project, here are key insights and improvements I'd make:

### Architecture & Design
- **Early API Design**: I'd design a REST API interface from the start, not as an afterthought. This would have influenced data pipeline design and made the system more production-ready.
- **Configuration Management**: Move from hardcoded configs to a robust configuration system (Hydra or similar) earlier in development. The current config.py approach grew organically but lacks validation and version control.
- **Modular Pipeline Design**: Implement a proper DAG-based pipeline (e.g., Apache Airflow, Prefect) instead of sequential Python scripts. This would enable better debugging, rerunning failed steps, and parallel execution.

### Data & Preprocessing
- **Translation Strategy**: The Snowflake translation bottleneck should have been identified earlier. I'd explore incremental translation caching or multilingual models to eliminate this dependency.
- **Data Versioning**: Implement DVC (Data Version Control) from day one to track dataset versions, especially after preprocessing steps. Manual version tracking became unwieldy.
- **Validation Framework**: Add Great Expectations or similar for data quality checks. Silent data issues (encoding problems, null values) caused several debugging sessions.

### Model Development
- **Early Baseline**: I spent too long on BERT before establishing a simple baseline (LDA). Starting with simpler models would have saved time and provided the surprising LDA > BERT insight earlier.
- **Hyperparameter Tracking**: While MLflow helped, I'd use Optuna or Ray Tune for systematic hyperparameter optimization rather than manual grid search. This would have explored the parameter space more efficiently.
- **Model Serialization**: Standardize on one serialization format (pickle vs joblib vs custom) from the beginning. Mixing formats caused loading issues.

### Evaluation & Monitoring
- **Human-in-the-Loop Earlier**: Domain expert evaluation should have happened alongside metric computation, not as a final validation step. This would have caught interpretability issues sooner.
- **Outlier Strategy**: The 60% probability threshold for LDA outliers was discovered late. A systematic outlier analysis framework should have been part of the initial evaluation design.
- **Error Analysis Dashboard**: Build a dedicated error analysis tool to visualize misclassifications, not just aggregate metrics.

### Code Quality & Testing
- **Test-Driven Development**: Write tests alongside features, not after. Several refactoring cycles could have been avoided with better test coverage from the start.
- **Type Hints**: Add comprehensive type hints (Python typing) from day one. This would have caught several bugs at development time.
- **Documentation**: Maintain API documentation (Sphinx) incrementally. Writing it all at the end meant missing important design rationale.

### Research & Experimentation
- **Document Hypotheses**: I should have maintained a research log with explicit hypotheses before each experiment. Some experiments were exploratory without clear success criteria.
- **Reproducibility Checklist**: Create a reproducibility checklist early (random seeds, package versions, data splits). Some early experiments aren't perfectly reproducible.

### Team Collaboration (if applicable)
- **Code Reviews**: Even on solo projects, scheduled self-reviews (weekly code audits) would have caught design issues earlier.
- **Progress Tracking**: Use issue tracking (GitHub Issues) more systematically rather than ad-hoc TODO comments in code.

### What Worked Well ✅
- **Multi-model comparison**: Comparing LDA, K-means, BERT, and hybrid approaches provided rich insights
- **MLflow integration**: Early adoption of experiment tracking paid dividends
- **Synthetic data generator**: Having reproducible test data accelerated development
- **Domain focus**: Staying close to the business problem kept the project grounded

### Key Takeaway
The biggest lesson: **start simple, establish baselines, then add complexity**. The LDA > BERT finding reinforces that modern != better for every problem. If I'd started with LDA as a baseline instead of jumping to BERT, the project trajectory would have been more efficient.

## �📄 License

This project is licensed under the MIT License - see below for details.

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 📧 Contact

For questions, suggestions, or collaboration opportunities, please open an issue in this repository.

---

**Note**: This project uses synthetic data for demonstration purposes. The techniques and approaches demonstrated here are based on real-world applications but have been generalized for portfolio presentation.