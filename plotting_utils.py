from matplotlib import pyplot as plt
from sklearn.decomposition import LatentDirichletAllocation


# from wordcloud import WordCloud
# from typing import Union
# import pandas as pd

def plot_lda_top_words(model: LatentDirichletAllocation, feature_names: list, n_top_words: int, title: str) \
        -> plt.Figure:
    """
    Plots the top words for each topic in the Latent Dirichlet Allocation (LDA) model.

    Parameters:
    - model (LatentDirichletAllocation): The trained LDA model.
    - feature_names (list): List of feature names.
    - n_top_words (int): Number of top words to display for each topic.
    - title (str): Title for the plot.

    Returns:
    - plt.Figure: The figure object.
    """
    fig, axes = plt.subplots(6, 5, figsize=(30, 30), sharex=True)
    axes = axes.flatten()

    for topic_idx, topic in enumerate(model.components_):
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        weights = topic[top_features_ind]
        # print('top_features', top_features)

        ax = axes[topic_idx]
        ax.barh(top_features, weights, height=0.7)
        ax.set_title(f'Topic {topic_idx + 1}',
                     fontdict={'fontsize': 30})
        ax.invert_yaxis()
        ax.tick_params(axis='both', which='major', labelsize=20)
        for i in 'top right left'.split():
            ax.spines[i].set_visible(False)
        fig.suptitle(title, fontsize=40)
    plt.subplots_adjust(top=0.90, bottom=0.05, wspace=0.90, hspace=0.3)
    plt.show()

    return fig

# def generate_word_cloud(text: Union[pd.Series, pd.DataFrame], max_words: int = 5000) -> None:
#     """
#     Generates a word cloud from input text and saves it as 'wordcloud.png'.
#
#     Args:
#         text (Union[pd.Series, pd.DataFrame]): Input text data. If a DataFrame is provided,
#             the function assumes that the text is contained in a column of the DataFrame.
#         max_words (int, optional): Maximum number of words to include in the word cloud.
#             Defaults to 5000.
#     """
#     long_string = ','.join(list(text.values))
#     # Create a WordCloud object
#     wordcloud = WordCloud(background_color="white", max_words=max_words, contour_width=3, contour_color='steelblue')
#     # Generate a word cloud
#     wordcloud.generate(long_string)
#     wordcloud.to_file("wordcloud.png")
