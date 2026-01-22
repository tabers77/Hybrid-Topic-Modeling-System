import os
import json
import pandas as pd
import numpy as np

import conf.config
import conf.config as cfg
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import silhouette_score
import sklearn.model_selection as md
from data_processing import DataSpliter
import matplotlib.pyplot as plt
from plotting_utils import plot_lda_top_words
import utils as ut
from evaluators import Evaluator
import logging
from sklearn.decomposition import PCA
import umap.umap_ as umap
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from typing import Any, Dict, List, Tuple

from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

nltk.download('vader_lexicon')

logging.basicConfig(level=logging.INFO)


def generate_fig_output(figure_name: str, figure: plt.Figure) -> Dict[str, plt.Figure]:
    return {figure_name: figure}


class EmbeddingFactory:

    @staticmethod
    def get_tfidf_embeddings(sentences: List[str]) -> Dict[str, Any]:
        """
        Get TF-IDF embeddings.

        :param sentences: List of sentences.
        :return: Dictionary containing embeddings and vectorizer.
        """
        vect = TfidfVectorizer(analyzer='word')

        tfidf_embeddings = vect.fit_transform(sentences)
        container = {'embeddings': tfidf_embeddings, 'vectorizer': vect}
        return container

    @staticmethod
    def get_count_vect_embeddings(sentences: List[str]) -> Dict[str, Any]:
        """
        Get count vectorizer embeddings.

        :param sentences: List of sentences.
        :return: Dictionary containing embeddings and vectorizer.
        """
        vect = CountVectorizer(analyzer='word')

        count_vect_embeddings = vect.fit_transform(sentences)

        container = {'embeddings': count_vect_embeddings, 'vectorizer': vect}
        return container

    @staticmethod
    def get_lda_embeddings(embeddings: Any, n_components: int = 7, learning_decay: float = 0.9) -> Dict[str, Any]:
        """
        Get LDA embeddings.

        :param embeddings: Embeddings.
        :param n_components: Number of components.
        :param learning_decay: Learning decay.
        :return: Dictionary containing embeddings and vectorizer.
        """
        lda = LatentDirichletAllocation(n_components=n_components,
                                        learning_decay=learning_decay)

        lda_embeddings = lda.fit_transform(embeddings)

        container = {'embeddings': lda_embeddings, 'vectorizer': lda}
        return container

    @staticmethod
    def get_bert_embeddings(sentences: List[str]) -> Dict[str, Any]:
        """
        Get BERT embeddings.

        :param sentences: List of sentences.
        :return: Dictionary containing embeddings and vectorizer.
        """
        model_bert = SentenceTransformer('bert-base-nli-max-tokens')
        bert_embeddings = np.array(model_bert.encode(sentences, show_progress_bar=True))
        container = {'embeddings': bert_embeddings, 'vectorizer': model_bert}
        return container

    @staticmethod
    def reduce_pca(embedding: np.ndarray, n_components: int = 2) -> np.ndarray:
        """
        Reduce dimensionality using PCA.

        :param embedding: Embeddings.
        :param n_components: Number of components.
        :return: Reduced embeddings.
        """
        pca = PCA(n_components=n_components)
        reduced = pca.fit_transform(embedding)
        logging.info(f"pca explained_variance_: {pca.explained_variance_}")
        logging.info(f"pca explained_variance_ratio_: {pca.explained_variance_ratio_}")

        return reduced

    @staticmethod
    def reduce_umap(embedding: np.ndarray) -> np.ndarray:
        """
        Reduce dimensionality using UMAP.

        :param embedding: Embeddings.
        :return: Reduced embeddings.
        """
        reducer = umap.UMAP()
        embedding_umap = reducer.fit_transform(embedding)
        return embedding_umap

    @staticmethod
    def get_hierarchical_cluster_labels(embeddings: np.ndarray, n_clusters: int = 2) -> AgglomerativeClustering:
        """
        Get hierarchical cluster labels.

        :param embeddings: Embeddings.
        :param n_clusters: Number of clusters.
        :return: Agglomerative clustering object.
        """
        hierarchical_clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        cluster_labels = hierarchical_clustering.fit_predict(embeddings)

        # Add labels for evaluation
        hierarchical_clustering.labels_ = cluster_labels
        return hierarchical_clustering


class BaseModel:
    def __init__(self, base_model_configs: Any, df: pd.DataFrame):
        self.embeddings_container = None
        self.df = df
        self.base_model_configs = base_model_configs
        self.training_outputs = None

    def execute_main_steps(self) -> Any:
        """Wrapper to run all steps until evaluation"""

        df = self.preprocess()

        splits_embeddings, self.embeddings_container = self.get_splits_embeddings_and_embeddings()

        self.training_outputs = self.train()

        return self.evaluate(df, self.training_outputs, splits_embeddings)

    def get_splits_embeddings_and_embeddings(self) -> Tuple[Any, Dict[str, Any]]:
        """
        Get splits, embeddings, and embeddings container.

        :return: Splits, embeddings, and embeddings container.
        """
        fact = EmbeddingFactory()

        if self.base_model_configs.vector_strategy == 'count_vect':
            embeddings_container = fact.get_count_vect_embeddings(self.df['CLEAN_TEXT'])

        elif self.base_model_configs.vector_strategy == 'tfidf_vect':
            embeddings_container = fact.get_tfidf_embeddings(self.df['CLEAN_TEXT'])

        else:
            raise ValueError('vector_strategy not recognized')

        splits_embeddings = DataSpliter(self.df, embeddings_container, self.base_model_configs).build_splits()

        return splits_embeddings, embeddings_container

    def initialize_model(self):
        raise NotImplementedError

    def preprocess(self):
        raise NotImplementedError

    def train(self):
        raise NotImplementedError

    @staticmethod
    def evaluate(df: pd.DataFrame, model: Any, splits: Any) -> Any:
        """
        Evaluate the model.

        :param df: DataFrame.
        :param model: Trained model.
        :param splits: Splits.
        :return: Evaluation results.
        """
        evaluator = Evaluator()
        return evaluator.general_evaluation(df, model, splits)


class LDA(BaseModel):
    def __init__(self, base_model_configs: Any, df: pd.DataFrame, model_configs: Dict[str, Any] = None):
        super().__init__(base_model_configs, df)
        self.lda = None
        self.x = None
        self.df = df
        self.splits, self.embeddings_container = self.get_splits_embeddings_and_embeddings()
        self.model_configs = model_configs
        self.trained = False

    def initialize_model(self) -> Any:
        """
        Initialize the LDA model.

        :return: Initialized LDA model.
        """
        configs = self.model_configs if self.model_configs is not None else \
            cfg.config_manager.get_config(model_name='LatentDirichletAllocation')
        return LatentDirichletAllocation().set_params(**configs)

    def preprocess(self):
        return self.df

    def train(self, train_with_outliers: bool = True) -> Any:
        """
        Train the LDA model.

        Args:
            train_with_outliers (bool): Flag indicating whether to train with outliers or not.
                Defaults to True.

        Returns:
            Any: Trained LDA model.
        """

        self.lda = self.initialize_model()
        if self.base_model_configs.use_train_split:
            self.lda.fit(self.splits.x_train)
        else:

            self.lda.fit(self.splits.x)
            if not train_with_outliers:
                self.splits.x = self.filter_outliers_from_matrix()

        self.trained = True

        return self.lda

    def model_gridsearch(self, splits: Any) -> Any:
        """
        Perform grid search for the best LDA model parameters.

        :param splits: Data splits.
        :return: Best LDA model.
        """
        # Define Search Param
        search_params = {'n_components': [2, 4, 6, 8, 10, 18, 20, 24], 'learning_decay': [.7, .9]}
        # Init the Model
        lda = self.initialize_model()

        # Init Grid Search Class
        gridsearch_model = md.GridSearchCV(lda, param_grid=search_params)
        # Do the Grid Search
        gridsearch_model.fit(splits.x)
        # Output the best parameters found
        logging.info(f"Best Parameters: {gridsearch_model.best_params_}")

        # Best Model
        best_lda_model = gridsearch_model.best_estimator_
        # Log Likelihood Score
        logging.info(f"Best Log Likelihood Score: {gridsearch_model.best_score_}")
        # Perplexity
        logging.info(f"Model Perplexity: {best_lda_model.perplexity(splits.x)}")

        return best_lda_model

    @staticmethod
    def determine_dominant_topic(dominant_topic: int, outlier_col_value: bool) -> int:
        """
        Determine the dominant topic based on whether it's an outlier.

        :param dominant_topic: Dominant topic.
        :param outlier_col_value: Outlier column value.
        :return: Dominant topic or -1 if it's an outlier.
        """
        if outlier_col_value:
            return -2
        else:
            return dominant_topic

    def add_outlier_flag_and_update_dominant_topic(self, df_document_topic: pd.DataFrame) -> pd.DataFrame:
        """
        Add an outlier flag and update the dominant topic in the DataFrame.

        :param df_document_topic: DataFrame with document topics.
        :return: Updated DataFrame.
        """

        # Get document-topic matrix
        numeric_cols = df_document_topic.select_dtypes(['int', 'float']).drop('dominant_topic', axis=1)
        # Identify outliers based on topic probabilities
        # TODO: MOVE  0.60T O CONSTANTS
        outliers = numeric_cols.apply(lambda x: x.max() <= 0.60, axis=1)
        df_document_topic['outliers'] = outliers
        df_document_topic['dominant_topic'] = df_document_topic.apply(lambda x:
                                                                      self.determine_dominant_topic(x.dominant_topic,
                                                                                                    x.outliers),
                                                                      axis=1)
        df_document_topic.drop('outliers', axis=1, inplace=True)

        return df_document_topic.reset_index()

    def get_document_topics(self) -> pd.DataFrame:
        """
        Get document topics.

        :return: DataFrame with document topics.
        """
        # Check if the model has been trained
        if not self.trained:
            raise RuntimeError("Model has not been trained. Please call train() method first.")

        # Create Document — Topic Matrix
        lda_output = self.lda.transform(self.splits.x)

        topicnames = ["Topic" + str(i) for i in range(self.lda.n_components)]

        # index names
        docnames = ["Doc" + str(i) for i in range(len(self.df))]
        # Make the pandas dataframe
        # Observe that n topics numbers come from n_clusters selected

        df_document_topic = pd.DataFrame(np.round(lda_output, 2), columns=topicnames, index=docnames)
        # Get dominant topic for each document
        dominant_topic = np.argmax(df_document_topic.values, axis=1)
        df_document_topic["dominant_topic"] = dominant_topic

        df_document_topic = self.add_outlier_flag_and_update_dominant_topic(df_document_topic)
        return df_document_topic.reset_index()

    def filter_outliers_from_matrix(self) -> np.ndarray:
        """
        Remove rows corresponding to outliers from the matrix.

        Outliers are identified based on the dominant topic being -1.

        Returns:
            np.ndarray: The updated matrix with outliers removed.
        """

        # TODO: ADD DBS PATHS
        if os.path.exists('modelling_data/outliers.json'):
            with open('modelling_data/outliers.json', 'r') as f:
                outlier_indices = json.load(f)
        else:
            df_document_topic = self.get_document_topics()
            outlier_indices = df_document_topic.index[df_document_topic['dominant_topic'] == -2].to_list()
            with open('modelling_data/outliers.json', 'w') as f:
                json.dump(outlier_indices, f)

        rows_to_keep = np.ones(self.splits.x.shape[0], dtype=bool)
        rows_to_keep[outlier_indices] = False

        # Use the boolean mask to select rows to keep
        self.splits.x = self.splits.x[rows_to_keep]

        return self.splits.x

    def get_topic_keywords(self, n_words: int = 15) -> pd.DataFrame:
        """
        Get top keywords for each topic.

        :param n_words: Number of top words to retrieve.
        :return: DataFrame with top keywords for each topic.
        """

        def combine_words(row):
            # Exclude the 'Topic_Number' column
            words = row.drop('Topic').tolist()
            # Filter out NaN values and concatenate all words into a single list
            # combined_words = [word for word in words if isinstance(word, str)]
            combined_words = ' '.join(word for word in words if isinstance(word, str))  # TEST

            return combined_words

        # Show top n keywords for each topic
        def show_topics(vectorizer, lda_model, n_words=20):
            keywords = np.array(vectorizer.get_feature_names_out())
            topic_keywords = []
            for topic_weights in lda_model.components_:
                top_keyword_locs = (-topic_weights).argsort()[:n_words]
                topic_keywords.append(keywords.take(top_keyword_locs))
            return topic_keywords

        topic_keywords = show_topics(vectorizer=self.splits.vectorizer, lda_model=self.lda, n_words=n_words)
        # Topic - Keywords Dataframe
        df_topic_keywords = pd.DataFrame(topic_keywords)
        df_topic_keywords.columns = ['word ' + str(i) for i in range(df_topic_keywords.shape[1])]
        df_topic_keywords['Topic'] = [i for i in range(df_topic_keywords.shape[0])]
        df_topic_keywords['Top_n_words'] = df_topic_keywords.apply(combine_words, axis=1)

        return df_topic_keywords

    def generate_combined_dataframe(self, n_words: int = 15) -> pd.DataFrame:
        """
        Generate a combined DataFrame with document topics and top keywords for each topic.

        :param n_words: Number of top words to retrieve.
        :return: Combined DataFrame.
        """

        # 1. Get document topics
        df_document_topic = self.get_document_topics()

        # 2. Get topic keywords
        df_topic_keywords = self.get_topic_keywords(n_words=n_words)

        # 3. Combine document topics and topic keywords
        combined_df = pd.DataFrame()
        combined_df["Document"] = self.df['clean_text']
        combined_df["Topic"] = df_document_topic["dominant_topic"]
        combined_df["Topic Name"] = ["Topic" + str(topic_num) for topic_num in combined_df["Topic"]]

        # 4. Merge topic keywords into combined DataFrame
        combined_df = pd.merge(combined_df, df_topic_keywords[['Topic', 'Top_n_words']],
                               on='Topic',
                               how='left')

        return combined_df.reset_index(drop=True)

    def visualize_topic_keywords(self) -> dict:
        """
        Visualize the top keywords for each topic.

        :return: Dictionary containing the generated figure.
        """

        figure = plot_lda_top_words(self.lda,
                                    self.embeddings_container['vectorizer'].get_feature_names_out(),
                                    self.base_model_configs.n_top_words,
                                    'SAFETY NOTIFICATIONS - TOPICS')
        return generate_fig_output(figure_name='topic_figure', figure=figure)

    def get_topic_keywords_as_list(self) -> None:
        """
        Print the top words for each topic.
        """
        terms = self.embeddings_container['vectorizer'].get_feature_names_out()
        for index, component in enumerate(self.lda.components_):
            zipped = zip(terms, component)
            top_terms_key = sorted(zipped, key=lambda t: t[1], reverse=True)[:15]
            top_terms_list = list(dict(top_terms_key).keys())
            print("Topic " + str(index) + ": ", top_terms_list)

    def calculate_lda_word_probabilities(self) -> pd.DataFrame:
        """
        Calculate word probabilities for each topic in the LDA model.

        :return: DataFrame containing word probabilities for each topic.
        """
        topic_word_probs = self.lda.components_ / self.lda.components_.sum(axis=1)[:, np.newaxis]
        data = list()

        for topic_idx, topic in enumerate(topic_word_probs):
            top_word_indices = topic.argsort()[:- self.base_model_configs.n_top_words - 1:-1]
            top_words = [self.embeddings_container[
                             'vectorizer'].get_feature_names_out()[i] for i in top_word_indices]
            top_word_probs = [topic[i] for i in top_word_indices]

            top_data = {'topic': topic_idx,
                        'top_words': top_words,
                        'word_probabilities': top_word_probs}
            data.append(top_data)

        return pd.DataFrame(data)


class Kmeans(BaseModel):
    def __init__(self, base_model_configs: conf.config.BaseModelConfigs, df: pd.DataFrame,
                 model_configs: dict = None) -> None:
        super().__init__(base_model_configs, df)
        self.kmeans = None
        self.df = df
        self.splits, self.embeddings_container = self.get_splits_embeddings_and_embeddings()
        self.model_configs = model_configs
        self.trained = False

    def initialize_model(self):
        """
        Initialize the KMeans model with provided configurations.

        Returns:
            Initialized KMeans model.
        """
        configs = self.model_configs if self.model_configs is not None else cfg.config_manager.get_config('KMeans')

        return KMeans().set_params(**configs)

    def preprocess(self) -> pd.DataFrame:

        return self.df

    def train(self) -> Tuple[KMeans, Any]:
        """
        Train the KMeans model.

        Returns:
            Tuple containing trained KMeans model and embeddings.
        """
        self.kmeans = self.initialize_model()
        self.kmeans.fit(self.embeddings_container['embeddings'])
        self.trained = True
        return self.kmeans, self.embeddings_container['embeddings']

    def assign_clusters(self) -> pd.DataFrame:
        """
        Assign clusters to the data.

        Returns:
            Dataframe with assigned clusters.
        """
        output_df = pd.DataFrame(self.df['clean_text'])

        output_df['cluster'] = self.kmeans.predict(self.embeddings_container['embeddings'])
        return output_df

    def generate_cluster_scatter_fig(self) -> Any:
        """
        Generate scatter plot of clusters.

        Returns:
            Figure object.
        """

        output_df = self.assign_clusters()

        pca = PCA(n_components=self.base_model_configs.pca_components)
        scatter_plot_points = pca.fit_transform(self.embeddings_container['embeddings'].toarray())

        kmean_indices = output_df['cluster'].values

        colors = ["r", "b", "c", "y", "m"]
        valid_indices = [idx % len(colors) for idx in kmean_indices]

        x_axis = [o[0] for o in scatter_plot_points]
        y_axis = [o[1] for o in scatter_plot_points]
        fig, ax = plt.subplots(figsize=(20, 10))

        ax.scatter(x_axis, y_axis, c=[colors[d] for d in valid_indices])

        plt.show()

        return generate_fig_output(figure_name='scatter_plot', figure=fig)

    def elbow_method(self, max_clusters: int = 10) -> Any:
        """
        Perform elbow method for determining optimal number of clusters.

        Args:
            max_clusters: Maximum number of clusters to consider.

        Returns:
            Figure object.
        """

        distortions = []
        silhouette_scores = list()
        kmeans = self.initialize_model()
        for i in range(1, max_clusters + 1):
            kmeans.set_params(n_clusters=i)
            kmeans.fit(self.embeddings_container['embeddings'])
            print('innertia', kmeans.inertia_)
            distortions.append(kmeans.inertia_)

            # Get the silhouette score
            if i > 1:
                silhouette_scores.append(silhouette_score(self.embeddings_container['embeddings'], kmeans.labels_))

            # Plot the elbow method
        fig, axs = plt.subplots(2, figsize=(8, 8))

        axs[0].plot(range(1, max_clusters + 1), distortions, marker='o')
        axs[0].set_title('Elbow Method')
        axs[0].set_xlabel('Number of clusters')
        axs[0].set_ylabel('Distortion')

        # Silhouette score
        axs[1].plot(range(1, max_clusters), silhouette_scores, marker='o')
        axs[1].set_title('Silhouette score')
        axs[1].set_xlabel('Number of clusters')
        axs[1].set_ylabel('Score')

        plt.tight_layout()
        plt.show()

        return generate_fig_output(figure_name='elbow_method_silhouette_score', figure=fig)


class MyBERTopic(BERTopic):
    """
    Custom class for BERTopic.

    Args:
        **kwargs: Keyword arguments for BERTopic.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def set_params(cls, **kwargs: Any) -> Any:
        """
        Set parameters for BERTopic.

        Args:
            **kwargs: Keyword arguments for parameters to be set.

        Returns:
            Instance of the class with set parameters.
        """
        instance = cls()  # Create an instance of the class
        for key, value in kwargs.items():
            setattr(instance, key, value)
        return instance


class BertModel(BaseModel):
    """
    BertModel class for training and using BERTopic model.

    Args:
        base_model_configs: Base model configurations.
        df: Dataframe containing the text data.
        model_configs: Model-specific configurations.

    Attributes:
        bert_model: BERTopic model instance.
        probs: Probability scores.
        topics: Topics.
        df: Dataframe containing the text data.
        splits: Splits object containing embeddings.
        model_configs: Model-specific configurations.
        trained: Boolean indicating whether the model is trained.
    """

    def __init__(self, base_model_configs: cfg.BaseModelConfigs, df: pd.DataFrame, model_configs: dict = None) -> None:

        super().__init__(base_model_configs, df)
        self.bert_model = None
        self.probs = None
        self.topics = None
        self.df = df
        self.splits, _ = self.get_splits_embeddings_and_embeddings()
        self.model_configs = model_configs
        self.trained = False

    def initialize_model(self) -> MyBERTopic:
        configs = self.model_configs if self.model_configs is not None else cfg.config_manager.get_config('Bert')

        return MyBERTopic.set_params(**configs)

    def preprocess(self) -> pd.DataFrame:

        return self.df

    @staticmethod
    def get_top_words(trained_model) -> List[List[str]]:
        words_container = list()
        logging.info('Observe that cluster -1 is excluded from coherence score evaluation...')
        for i in range(-1, trained_model.n_topics - 1):
            # Topic -1 are outliers
            if i != -1:
                topic = trained_model.get_topic(i)
                sorted_topic = sorted(topic, key=lambda x: (x[1], x[0]), reverse=True)
                top_words = [word for word, _ in sorted_topic]
                words_container.append(top_words)

        return words_container

    def train(self) -> MyBERTopic:
        """
        Train the BERTopic model.

        Returns:
            Trained BERTopic model.
        """
        self.bert_model = self.initialize_model()
        self.topics, self.probs = self.bert_model.fit_transform(self.df['clean_text'])
        self.trained = True
        self.bert_model.n_topics = len(self.bert_model.get_topic_info())
        self.bert_model.n_components = len(self.bert_model.get_topic_info())
        self.bert_model.__name__ = 'Bert'
        self.bert_model.words_container = self.get_top_words(self.bert_model)

        return self.bert_model

    def get_model_methods(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Get model methods.

        Returns:
            Tuple containing topic info table and summary table.
        """

        topic_info_table = self.bert_model.get_topic_info()

        summary_table = self.bert_model.get_document_info(self.df['clean_text'])

        # Exclude -1
        # summary_table = summary_table[summary_table.Topic != -1]
        return topic_info_table, summary_table.reset_index(drop=True)


class OutputGenerator:

    @staticmethod
    def merge_and_group_clusters(bert_df: pd.DataFrame, lda_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge and group clusters from two DataFrames containing 'Document' and 'Topic' columns using ensemble clustering.

        Parameters:
            bert_df (pd.DataFrame): DataFrame containing 'Document' and 'Topic' columns obtained from BERT.
            lda_df (pd.DataFrame): DataFrame containing 'Document' and 'Topic' columns obtained from LDA.

        Returns:
            pd.DataFrame: Merged DataFrame with grouped clusters, final cluster, cluster confidence, and additional columns.
        """

        def get_final_cluster(clusters: str, new_clusters: str, totals: int, topic_name=None) -> str:
            """
            Determine the final cluster based on the number of clusters.

            Parameters:
                clusters (str): Current clusters.
                new_clusters (str): New clusters.
                totals (int): Total number of clusters.

            Returns:
                str: Final cluster.
            """
            if totals > 1:
                if topic_name is not None:
                    return topic_name
                return new_clusters
            else:
                if topic_name is not None:
                    return 'outlier_cluster'
                b = clusters.split(',')[0]
                return b

        bert_df = bert_df.copy()
        lda_df = lda_df.copy()

        bert_df['Topic'] = bert_df['Topic'].astype(str)
        lda_df['Topic'] = lda_df['Topic'].astype(str)

        assert len(bert_df) == len(lda_df)

        # Merge DataFrames
        merged_df = pd.concat([bert_df, lda_df])

        # Group by sentence and collect clusters
        grouped = merged_df.groupby('Document')['Topic'].apply(lambda x: ', '.join(sorted(x)))

        # Create DataFrame for grouped clusters
        result_df = pd.DataFrame(grouped).reset_index()

        result_df.rename(columns={'Topic': 'GROUPED_TOPICS'}, inplace=True)

        # Create new_clusters column
        result_df['new_clusters'] = result_df['GROUPED_TOPICS']

        value_counts_df = result_df.groupby('GROUPED_TOPICS').nunique().reset_index().rename(
            columns={'Document': 'count'})
        value_counts_df = value_counts_df[['GROUPED_TOPICS', 'count']]
        result_df = pd.merge(result_df, value_counts_df, how='left', on='GROUPED_TOPICS')

        result_df.rename(columns={'count': 'totals'}, inplace=True)

        result_df['FINAL_CLUSTER'] = result_df.apply(
            lambda x: get_final_cluster(x.GROUPED_TOPICS, x.new_clusters, x.totals), axis=1)

        # Get final cluster names
        # top_n_words_dict = dict(zip(lda_df['Document'], lda_df['Top_n_words']))
        # result_df['CLUSTER_NAME'] = result_df['Document'].map(top_n_words_dict)

        topic_name_dict = dict(zip(bert_df['Document'], bert_df['Name']))
        result_df['CLUSTER_NAME_SUB'] = result_df['Document'].map(topic_name_dict)
        result_df['CLUSTER_NAME_SUB'] = result_df.apply(
            lambda x: get_final_cluster(x.GROUPED_TOPICS, x.new_clusters, x.totals, x.CLUSTER_NAME_SUB), axis=1)
        result_df['CLUSTER_CONFIDENCE'] = result_df['FINAL_CLUSTER'].apply(
            lambda x: 'high_confidence_cluster' if len(x.split(',')) > 1 else 'medium_confidence_cluster')

        return result_df

    @staticmethod
    def add_additional_columns_for_output(preprocessed_df: pd.DataFrame,
                                          result_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add additional columns to the output DataFrame.

        Parameters:
            preprocessed_df (pd.DataFrame): DataFrame containing 'CLEAN_TEXT', 'CODE_CODING_CODEGROUP_DESC',
            'NOTIFICATION_NUMBER', 'CREATION_DATE', and 'FULL_TEXT' columns.
            result_df (pd.DataFrame): DataFrame to which additional columns are added.

        Returns:
            pd.DataFrame: DataFrame with additional columns.
        """

        preprocessed_df = preprocessed_df[cfg.Cfg.columns.preprocessed_df_columns]

        merged_result_df = pd.merge(result_df, preprocessed_df, how='left', left_on='Document', right_on='CLEAN_TEXT')

        merged_result_df.rename(columns={'Document': 'DOCUMENT'}, inplace=True)

        return merged_result_df

    @staticmethod
    def apply_sentiment(result_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply sentiment analysis to the 'FULL_TEXT' column of the DataFrame.

        Parameters:
            result_df (pd.DataFrame): DataFrame containing the 'FULL_TEXT' column.

        Returns:
            pd.DataFrame: DataFrame with additional columns 'Sentiment' and 'Sentiment_Score'.
        """
        sia = SentimentIntensityAnalyzer()

        def analyze_sentiment(sentence: str) -> str:
            sentiment_score = sia.polarity_scores(sentence)['compound']
            if sentiment_score > 0.05:
                return 'Positive'
            elif sentiment_score < -0.05:
                return 'Negative'
            else:
                return 'Neutral'

        result_df['SENTIMENT'] = result_df['FULL_TEXT'].apply(lambda x: analyze_sentiment(x))

        result_df['SENTIMENT_SCORE'] = result_df['FULL_TEXT'].apply(lambda x: sia.polarity_scores(x)['compound'])

        return result_df

    @staticmethod
    def add_main_cluster_name(result_df, preprocessed_df):
        # ------------------
        # 1 Create cluster group index
        # ------------------
        cluster_map = dict(zip(result_df.index, result_df['CLUSTER_NAME_SUB']))

        # ------------------
        # 2. Convert embeddings to array
        # ------------------
        fact = EmbeddingFactory()
        embeddings_container = fact.get_tfidf_embeddings(preprocessed_df['CLEAN_TEXT'])
        embeddings = embeddings_container['embeddings']
        arr_embeddings = embeddings.toarray()

        # ------------------
        # 4. Add a unique index to array
        # ------------------
        embeddings_holder = dict()
        for k, v in cluster_map.items():
            embeddings_holder.setdefault(v, []).append(arr_embeddings[k])

        # ------------------
        # 5. Concatenate arrays from same group
        # ------------------
        concat_arrays = dict()
        for group_number in embeddings_holder.keys():
            concat_arrays[group_number] = np.concatenate(embeddings_holder[group_number], axis=0)

        sorted_similarities = ut.calculate_group_cosine_similarities(concat_arrays)

        final_groups = ut.process_combinations(sorted_similarities, n_clusters_per_group=5)

        result_df['CLUSTER_NAME'] = result_df['CLUSTER_NAME_SUB'].map(final_groups)

        return result_df

    def execute_steps(self, preprocessed_df: pd.DataFrame,
                      bert_df: pd.DataFrame,
                      lda_df1: pd.DataFrame
                      ) -> pd.DataFrame:
        """
        Execute processing steps to generate output.

        Parameters:
            preprocessed_df (pd.DataFrame): DataFrame containing preprocessed data.
            bert_df (pd.DataFrame): DataFrame containing BERT data.
            lda_df1 (pd.DataFrame): DataFrame containing the first LDA data.

        Returns:
            pd.DataFrame: Processed output DataFrame.
        """

        # 1. Merge & Group
        result_df = self.merge_and_group_clusters(bert_df, lda_df1)

        # 2. Implement additional columns
        result_df = self.add_additional_columns_for_output(preprocessed_df, result_df)

        # 3. Implement sentiment columns
        result_df = self.apply_sentiment(result_df)

        assert result_df.index[0] == 0

        # # 4. Add cluster name
        result_df = self.add_main_cluster_name(result_df, preprocessed_df)

        return result_df[cfg.Cfg.columns.output_columns]
