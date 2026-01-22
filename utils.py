import pandas as pd
from nltk import ngrams
import numpy as np


def translate_text(text, dest='en'):
    """
    Observe that only version 3.1.0a0 is accepted.
    Important!!! The Library import is stored in function in order to avoid dependency errors
    """
    from googletrans import Translator

    translator = Translator()

    output = translator.translate(text, dest=dest)

    return output.text


def extract_ngrams_counts(sentences: pd.Series, n: int) -> pd.DataFrame:
    """
    Extract n-gram counts from a series of sentences.

    Parameters:
    - sentences (pd.Series): A series of sentences.
    - n (int): The order of n-grams (e.g., 1 for uni grams, 2 for bigrams).

    Returns:
    - pd.DataFrame: A DataFrame containing n-grams and their corresponding counts.
    """

    # Create uni grams, bigrams, or trigrams based on 'n'
    ngram_counts = {}
    for tokens in sentences:
        n_grams_gen = ngrams(tokens, n)

        # Count the occurrences of each n-gram
        for gram in n_grams_gen:
            if gram in ngram_counts:
                ngram_counts[gram] += 1
            else:
                ngram_counts[gram] = 1

        # Sort n-grams by frequency
    sorted_ngrams = sorted(ngram_counts.items(), key=lambda x: x[1], reverse=True)
    output_df = pd.DataFrame(sorted_ngrams)
    output_df.rename(columns={0: f'{n}_gram', 1: f'frequency_{n}'}, inplace=True)

    return output_df


def extract_ngrams_summary(sentences: pd.Series):
    """
    Extract unigrams, bigrams, and trigrams along with their counts from a series of sentences.

    Parameters:
    - sentences: A series of sentences.

    Returns:
    - pd.DataFrame: DataFrame containing counts of uni grams, bigrams, and trigrams.
    """
    uni_gram = extract_ngrams_counts(sentences=sentences, n=1)
    bi_gram = extract_ngrams_counts(sentences=sentences, n=2)
    trigram = extract_ngrams_counts(sentences=sentences, n=3)
    return pd.concat([uni_gram, bi_gram, trigram], axis=1)


def process_combinations(sorted_similarities,
                         n_clusters_per_group: int = 2):
    """
    Process combinations of sorted similarities and return a hash map
    indicating the group for each cluster.

    Args:
        sorted_similarities (List[Tuple[List[str], Any]]): A list of tuples where
            each tuple contains a list of strings representing combinations
            and any additional information related to the combination.
        n_clusters_per_group (int, optional): Number of clusters per group. Defaults to 2.

    Returns:
        Dict[str, str]: A dictionary where keys represent clusters and values
            represent their corresponding group.
    """
    n_clusters_per_group = n_clusters_per_group - 1

    def generate_unique_indexes(combs):
        indexes = [0]  # Start with the index 0

        for i in range(1, len(combs)):
            if combs[i][0] != combs[i - 1][0]:
                indexes.append(i)

        return indexes

    def handle_cluster_completion(outliers, results, cluster_count, group, element_1, i):

        if len(outliers) != 0:
            results.setdefault(f'group_outlier', []).extend(outliers)
            outliers = set()
            elements_completed.add(element_1)
            # elements_completed.add(element_2)

        if cluster_count > 0:
            group.append(element_1)
            elements_completed.add(element_1)
            # elements_completed.add(element_2)
            # # ---------------------------
            # # TEST
            # test_var = elements_completed - set(group)
            # if len(test_var) > 0:
            #     print(f'Outlier found: {test_var}')
            # # ---------------------------

            results.setdefault(f'group_{i}', []).extend(group)
            group = list()

        return outliers, results, cluster_count, group, element_1

    # Initialize containers
    cluster_count = 0  # clusters added per group
    group = list()
    elements_completed = set()
    results = dict()
    outliers = set()
    current_group_index = 0
    all_elements = set()
    combs = [combs for combs, sims in sorted_similarities]

    unique_indexes = generate_unique_indexes(combs)
    # Loop through combinations
    i = 0

    while i < len(combs):

        # Define variables
        combs_tuple = combs[i]
        element_1, element_2 = combs_tuple[0], combs_tuple[1]

        sim = sorted_similarities[i][1]

        all_elements.add(element_1)
        all_elements.add(element_2)

        # CHECK 2 - WE HAVE ACHIEVED MAX CLUSTERS

        if cluster_count == n_clusters_per_group:
            outliers, results, cluster_count, group, element_1 = handle_cluster_completion(outliers, results,
                                                                                           cluster_count, group,
                                                                                           element_1, i)

            # ADVANCE TO NEXT COMBINATION
            current_group_index += 1
            i = unique_indexes[current_group_index]
            cluster_count = 0
            continue

        # CHECK 1
        # if element_1 in elements_completed or element_2 in elements_completed:  # first_element_completed:
        # if element_2 in elements_completed:
        #     i += 1
        #     continue
        if element_1 in elements_completed or element_2 in elements_completed:

            if element_1 in elements_completed:
                cluster_count = 0
                if i + 1 < len(combs):
                    current_group_index += 1
                    if current_group_index < len(unique_indexes):

                        i = unique_indexes[current_group_index]

                        group = list()
                    else:
                        i += 1
                        continue
                else:
                    i += 1
            elif element_2 in elements_completed:

                if i + 1 < len(combs):
                    next_comb = combs[i + 1][0]
                    if next_comb != element_1:
                        outliers, results, cluster_count, group, element_1 = handle_cluster_completion(outliers,
                                                                                                       results,
                                                                                                       cluster_count,
                                                                                                       group,
                                                                                                       element_1, i)
                i += 1
            else:
                raise ValueError('This should not be executed')

            continue

        if sim == 0:

            i += 1

        else:

            group.append(element_2)
            elements_completed.add(element_2)  # TEST
            cluster_count += 1
            i += 1

        # ALMOST LAST TUPLE
        if i + 1 < len(combs):
            next_comb = combs[i + 1][0]
            if element_1 != next_comb:
                # MOVE TO NEXT GROUP
                outliers, results, cluster_count, group, element_1 = handle_cluster_completion(outliers, results,
                                                                                               cluster_count, group,
                                                                                               element_1, i)
                current_group_index += 1
                i = unique_indexes[current_group_index]
                cluster_count = 0

        else:
            # THE END OF THE LOOP
            outliers, results, cluster_count, group, element_1 = handle_cluster_completion(outliers, results,
                                                                                           cluster_count, group,
                                                                                           element_1, i)

    excluded = list(all_elements - elements_completed)

    results['ungrouped'] = excluded

    hash_map = dict()
    for group_name, clusters in results.items():
        for cluster in clusters:
            hash_map[cluster] = group_name

    return hash_map


def custom_cosine_similarity(u, v):
    """
        Returns the cosine similarity between vectors u and v.
        """
    dot_product = np.dot(u, v)
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    similarity = dot_product / (norm_u * norm_v)
    return similarity


def pad_vector(vector, length):
    """
        Pads the vector with zeros to match the specified length.
        """
    padded_vector = np.pad(vector, (0, length - len(vector)), mode='constant')
    return padded_vector


def calculate_cosine_similarity(g1, g2):
    """
    Calculate the cosine similarity between two vectors.

    Parameters:
        g1 (np.ndarray): The first vector.
        g2 (np.ndarray): The second vector.

    Returns:
        float: The cosine similarity between the two vectors.
    """

    # Pad the shorter vector with zeros
    max_length = max(len(g1), len(g2))
    doc1_padded = pad_vector(g1, max_length)
    doc2_padded = pad_vector(g2, max_length)

    # Compute cosine similarity
    similarity_ = custom_cosine_similarity(doc1_padded, doc2_padded)
    return similarity_


def calculate_group_cosine_similarities(concat_arrays):
    """
    Calculate the cosine similarities between combinations of arrays.

    Parameters:
        concat_arrays (Dict[str, np.ndarray]): A dictionary containing arrays to compute similarities.

    """
    from itertools import combinations
    holder = dict()
    combs = list(combinations(concat_arrays.keys(), 2))

    for i in range(len(combs)):
        comb_tup = combs[i]
        comb1, comb2 = comb_tup[0], comb_tup[1]

        sim = calculate_cosine_similarity(g1=concat_arrays[comb1], g2=concat_arrays[comb2])
        holder[comb_tup] = sim

    sorted_items = sorted(holder.items(), key=lambda x: (x[0][0], -x[1]))

    return sorted_items
