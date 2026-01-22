"""
Example script demonstrating the safety notification classifier workflow.

This script shows how to:
1. Load and preprocess data
2. Train different models (LDA, BERT, K-means)
3. Evaluate model performance
4. Generate visualizations
"""

from conf.config import GlobalConfigs, BaseModelConfigs, config_manager
from data_processing import DataLoader, Preprocessor
from models import LDA, BertModel, Kmeans
from evaluators import Evaluator
import pandas as pd


def main():
    print("=" * 80)
    print("🔒 AI-Powered Safety Notification Classifier - Example Workflow")
    print("=" * 80)
    
    # Step 1: Configuration
    print("\n[1/6] Setting up configuration...")
    global_configs = GlobalConfigs(
        local_run=True,
        sample_size=1.0,
        random_state=42
    )
    
    base_configs = BaseModelConfigs(
        test_size=0.20,
        n_top_words=10,
        learning_decay=0.7,
        vector_strategy='count_vect',
        use_train_split=True
    )
    print("   ✓ Configuration complete")
    
    # Step 2: Load data
    print("\n[2/6] Loading data...")
    try:
        loader = DataLoader(global_configs)
        df = loader.read()
        print(f"   ✓ Loaded {len(df)} records")
        print(f"   ✓ Date range: {df['creation_date'].min()} to {df['creation_date'].max()}")
    except FileNotFoundError:
        print("   ⚠ Sample data not found!")
        print("   Please run: python data_generator.py --output data/sample_df.csv --num_records 1000")
        return
    
    # Step 3: Preprocess data
    print("\n[3/6] Preprocessing data...")
    preprocessor = Preprocessor(df)
    preprocessed_df = preprocessor.execute_steps()
    print(f"   ✓ Preprocessed {len(preprocessed_df)} records")
    print(f"   ✓ Categories found: {preprocessed_df['category_description'].nunique()}")
    
    # Step 4: Train LDA model
    print("\n[4/6] Training LDA model...")
    lda_model = LDA(base_configs, preprocessed_df)
    lda_results = lda_model.execute_main_steps()
    print(f"   ✓ LDA training complete")
    print(f"   ✓ Coherence Score: {lda_results.coherence:.4f}")
    print(f"   ✓ Perplexity: {lda_results.perplexity:.2f}")
    
    # Step 5: Get topic keywords
    print("\n[5/6] Extracting topic keywords...")
    topic_keywords = lda_model.get_topic_keywords(n_words=10)
    print("   ✓ Top topics discovered:")
    for idx, row in topic_keywords.head(5).iterrows():
        print(f"      Topic {row['Topic']}: {row['Top_n_words']}")
    
    # Step 6: Generate results dataframe
    print("\n[6/6] Generating classification results...")
    results_df = lda_model.generate_combined_dataframe(n_words=15)
    print(f"   ✓ Generated results for {len(results_df)} notifications")
    
    # Display sample results
    print("\n" + "=" * 80)
    print("📊 Sample Classification Results:")
    print("=" * 80)
    sample = results_df[['Document', 'Topic Name', 'Top_n_words']].head(3)
    for idx, row in sample.iterrows():
        print(f"\nNotification {idx + 1}:")
        print(f"   Text: {row['Document'][:100]}...")
        print(f"   Topic: {row['Topic Name']}")
        print(f"   Keywords: {row['Top_n_words']}")
    
    # Optional: Train K-means for comparison
    print("\n" + "=" * 80)
    print("🔄 Training K-means for comparison...")
    print("=" * 80)
    
    kmeans_configs = BaseModelConfigs(
        test_size=0.20,
        n_top_words=10,
        vector_strategy='tfidf_vect',
        use_train_split=False
    )
    
    kmeans_model = Kmeans(kmeans_configs, preprocessed_df)
    kmeans_model.train()
    
    kmeans_results = kmeans_model.evaluate(
        preprocessed_df,
        (kmeans_model.kmeans, kmeans_model.embeddings_container['embeddings']),
        kmeans_model.splits
    )
    
    print(f"   ✓ K-means Silhouette Score: {kmeans_results.silhouette_score:.4f}")
    
    # Summary
    print("\n" + "=" * 80)
    print("✅ Example workflow completed successfully!")
    print("=" * 80)
    print("\nNext steps:")
    print("   • Experiment with different model parameters in conf/config.py")
    print("   • Try BERTopic: BertModel(base_configs, preprocessed_df)")
    print("   • Visualize results: lda_model.visualize_topic_keywords()")
    print("   • Use MLflow for experiment tracking")
    print("\nFor more details, see README.md and SETUP.md")


if __name__ == '__main__':
    main()
