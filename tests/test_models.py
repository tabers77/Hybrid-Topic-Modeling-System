import pytest
import pandas as pd
from models import LDA, Kmeans
from data_processing import DataLoader
import conf.config as conf_
import data_processing as prep
from evaluators import Evaluator
from models import EmbeddingFactory

glob_configs = conf_.GlobalConfigs(local_run=True)


@pytest.fixture
def sample_data():
    # 1. LOAD DATA
    data_reader = DataLoader(configs=glob_configs)
    df = data_reader.read()

    # 2. PRE PROCESS DATA
    df = prep.Preprocessor(df).execute_steps()

    return df.sample(n=100)


@pytest.fixture(params=['count_vect', 'tfidf_vect'])
def base_model_configs(request):
    return conf_.BaseModelConfigs(test_size=0.20,
                                  pca_components=2,
                                  n_top_words=15,
                                  learning_decay=0.9,
                                  random_state=42,
                                  vector_strategy=request.param,
                                  use_train_split=False)


def test_lda_model(base_model_configs, sample_data):
    lda_model_object = LDA(base_model_configs=base_model_configs, df=sample_data)
    results = lda_model_object.execute_main_steps()

    assert isinstance(results.results_table, pd.DataFrame)
    assert isinstance(results.perplexity, float)


def test_kmeans_model(base_model_configs, sample_data):
    kmeans_model_object = Kmeans(base_model_configs, sample_data)
    results = kmeans_model_object.execute_main_steps()

    assert isinstance(results.results_table, pd.DataFrame)
    assert isinstance(results.silhouette_score, float)


def test_bert_score(sample_data):
    emb_fact = EmbeddingFactory(base_model_configs)
    evaluator = Evaluator()
    # Get BERT embeddings
    bert_embeddings = emb_fact.get_bert_embeddings(sample_data['CLEAN_TEXT'])

    # Evaluate silhouette score using BERT embeddings
    silhouette_score = evaluator.evaluate_embedding_silhouette_score(model_configs=base_model_configs,
                                                                     embeddings=bert_embeddings)
    assert isinstance(silhouette_score, float)  # Assert that the silhouette score is a float


def test_hierarchical_clustering(sample_data):
    emb_fact = EmbeddingFactory(base_model_configs)
    evaluator = Evaluator()

    # Get BERT embeddings
    bert_embeddings = emb_fact.get_bert_embeddings(sample_data['CLEAN_TEXT'])

    # Get hierarchical clustering labels
    hierarchical_clustering = emb_fact.get_hierarchical_cluster_labels(bert_embeddings, n_clusters=2)

    # Evaluate silhouette score using hierarchical clustering
    score = evaluator.evaluate_embedding_silhouette_score(model_configs=base_model_configs,
                                                          embeddings=bert_embeddings,
                                                          cluster_labels=hierarchical_clustering)
    assert isinstance(score, float)
