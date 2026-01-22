import pandas as pd
from gensim import corpora as corpora
from gensim.models import CoherenceModel
from sklearn.decomposition import LatentDirichletAllocation
from typing import List, Union, Optional, Dict, Any
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans


class Evaluator:
    def __init__(self):
        self.eval_container = None

    @staticmethod
    def evaluate_topic_model(df, model, splits):
        perplexity, log_likelihood = None, None
        if model.__class__.__name__ == 'LatentDirichletAllocation':
            perplexity = EvalComputations.calculate_perplexity_for_lda(model, splits.x_test)
            log_likelihood = EvalComputations.calculate_log_likelihood_for_lda(model, splits.x_test)

        # Calculate coherence on the test set
        coherence = EvalComputations.calculate_coherence(model=model,
                                                         df_col=df['clean_text'],
                                                         # TODO: ADD THIS TO CONFIGS
                                                         n_topics_for_coherence=20)

        if model.__class__.__name__ == 'LatentDirichletAllocation':
            return {'perplexity': perplexity, 'coherence': coherence, 'log_likelihood': log_likelihood}
        elif model.__name__ == 'Bert':
            return {'coherence': coherence}

    # TODO: CHANGE THE ORDER OF model, corpus
    @staticmethod
    def get_silhouette_score(corpus, model):

        score = silhouette_score(corpus, model.labels_)

        # Calculate coherence on the test set
        eval_container = {'silhouette_score': score}

        return eval_container

    # TODO: EVALUATE & FIX
    def evaluate_embedding_silhouette_score(self, model_configs, embeddings, cluster_labels=None):
        if cluster_labels is not None:
            return self.get_silhouette_score(corpus=embeddings, model=cluster_labels)

        else:
            model = KMeans(n_clusters=model_configs.n_components)
            model.fit_predict(embeddings)

        score = self.get_silhouette_score(corpus=embeddings, model=model)
        return score

    def general_evaluation(self, df, model, splits):
        corpus = None
        if isinstance(model, tuple):
            model, corpus = model[0], model[1]

        if model.__class__.__name__ == 'LatentDirichletAllocation':
            self.eval_container = self.evaluate_topic_model(df, model, splits)
        elif model.__class__.__name__ == 'KMeans':
            self.eval_container = self.get_silhouette_score(corpus=corpus, model=model)
        elif model.__name__ == 'Bert':
            self.eval_container = self.evaluate_topic_model(df, model, splits)
        else:
            raise ValueError(f'{model.__class__.__name__} not recognized')

        results_table = pd.DataFrame(self.eval_container, index=[0])
        self.eval_container['results_table'] = results_table

        return EvalResults(results=self.eval_container)


class EvalResults:
    """
    Class for holding regression evaluation results.
    """

    def __init__(self, results: Dict[str, Any]):
        """
        Initialize the RegressionResults with a dictionary of evaluation results.

        Parameters:
        - results: A dictionary containing evaluation results.
        """
        self.results = results

        for eval_metric, result in self.results.items():
            setattr(self, eval_metric, result)


class EvalComputations:

    @staticmethod
    def calculate_perplexity_for_lda(lda_model, x):
        return lda_model.perplexity(x)

    @staticmethod
    def calculate_log_likelihood_for_lda(lda_model, x):
        return lda_model.score(x)

    @staticmethod
    def calculate_coherence(model: Optional[Union[LatentDirichletAllocation, Any]],
                            df_col: List[str],
                            n_topics_for_coherence: int) \
            -> float:
        """
        Calculate the coherence score for the given LDA model.

        Coherence measures the degree of semantic similarity between high-scoring words within a topic.
        A coherence score close to 1 suggests that the topics are coherent and well-defined.

        :param model: The trained LDA model.
        :param df_col: The column containing text data.
        :param n_topics_for_coherence: The number of components (topics) in the LDA model.
        :return: The coherence score.
        """
        texts = [[word for word in doc.split()] for doc in df_col]
        # Create the dictionary
        dictionary = corpora.Dictionary(texts)

        if model.__class__.__name__ == 'LatentDirichletAllocation':
            topics = model.components_
            # Get the top words for each topic from the components_ attribute
            feature_names = [dictionary[i] for i in range(len(dictionary))]
            top_words = []
            for topic in topics:
                topic_dict = {idx: val for idx, val in enumerate(topic)}
                sorted_topic = sorted(topic_dict.items(), key=lambda x: [x[1], x[0]], reverse=True)[
                               :n_topics_for_coherence]
                top_indices = [i[0] for i in sorted_topic]
                top_words.append([feature_names[i] for i in top_indices])

        elif model.__name__ == 'Bert':
            top_words = model.words_container

            top_words = [topic[:n_topics_for_coherence] for topic in top_words]

        else:
            raise ValueError('Model is not recognized')

        coherence_model = CoherenceModel(topics=top_words, texts=texts, dictionary=dictionary, coherence='c_v')
        coherence = coherence_model.get_coherence()

        return coherence
