import pandas as pd
from nltk.corpus import stopwords
import nltk
from nltk import word_tokenize, pos_tag, ne_chunk
from nltk.tree import Tree
from nltk.stem import WordNetLemmatizer

from typing import Dict, Any

import re
from typing import List
from conf.config import Cfg
from sklearn.model_selection import train_test_split

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

nltk.download('maxent_ne_chunker')
nltk.download('words')


class DataLoader:
    def __init__(self, configs, path=None):
        self.configs = configs
        self.path = path

    def read(self) -> pd.DataFrame:
        """
        Reads data from a CSV file.

        Returns:
            pd.DataFrame: Loaded dataframe.
        """
        if self.configs.local_run:
            if self.path is not None:
                return pd.read_csv(self.path, index_col=0)
            else:
                return pd.read_csv(Cfg.paths.input_data_local, index_col=0)
        else:
            if self.path is not None:
                return pd.read_csv(self.path, index_col=0)
            else:
                return pd.read_csv(Cfg.paths.input_data_dbs, index_col=0)

    def validate_data(self):
        """ Basic assertions on the dataset"""
        pass


class DataSpliter:
    def __init__(self, df, embeddings_container, model_configs):
        self.df = df
        self.embeddings_container = embeddings_container
        self.model_configs = model_configs

    def build_splits(self):
        # Split the data into training and testing sets
        x_train, x_test = train_test_split(self.embeddings_container['embeddings'],
                                           test_size=self.model_configs.test_size,
                                           random_state=self.model_configs.random_state)

        split_container = {'x': self.embeddings_container['embeddings'],
                           'x_train': x_train,
                           'x_test': x_test,
                           'vectorizer': self.embeddings_container['vectorizer']}

        return SplitResults(splits=split_container)


class SplitResults:
    """
    Class for holding split results.
    """

    def __init__(self, splits: Dict[str, Any]):
        """
        Initialize the SplitResults with a dictionary of split results.

        Parameters:
        - splits: A dictionary containing split results.
        """
        for split_name, split_value in splits.items():
            setattr(self, split_name, split_value)


class Conditions:
    stopwords_english = set(stopwords.words('english'))
    REPLACE_BY_SPACE_RE = re.compile("[/*+:(){}\\[\\]\\|,;&-]")

    SPECIAL_PREFIXES = re.compile("Tel|CET|tel|cet|safetyfirst|manufacturing|com|safety")
    BAD_SYMBOLS_RE = re.compile('[.]')
    # measurements = ['kg', 'g', 'l', 'cl', 'ml', '%']
    pattern = r'[0-9]'
    words_to_exclude = ['pm', 'am', 'str', 'se', 'zvatt', 'zwatt', 'gmbh', 'week', 'also', 'sro', 's', 'kw', 'attachment', 'unknown', 'discussion']


class Preprocessor:
    def __init__(self, df: pd.DataFrame):
        """
        Initializes the Preprocessor.

        Args:
            df (pd.DataFrame): Input dataframe.
        """
        self.ner_list = None
        self.df = df

    def sanity_checks(self):
        assert self.df.incident_id.nunique() == len(self.df)

    def get_map_notification_types(self):
        self.df['category_description'] = self.df['category_code']. \
            map(Cfg.constants.notification_type_map)

    @staticmethod
    def base_preprocessing_remove_duplicates(df):
        return df[~df.duplicated(subset=['CLEAN_TEXT'])]

    def base_text_preprocessing(self, text: str) -> str:
        """
        Performs basic text preprocessing.

        Args:
            text (str): Input text.

        Returns:
            str: Processed text.
        """

        ner_items_identified = ner_wrapper(text)

        self.ner_list = [i.lower() for i in set(ner_items_identified)]

        # 1. Lower case
        text = text.lower()

        text = Conditions.REPLACE_BY_SPACE_RE.sub(' ', text)
        text = Conditions.BAD_SYMBOLS_RE.sub('', text)

        # 2. Remove digits
        text = re.sub(Conditions.pattern, '', text)

        # 4. Remove stopwords
        words = text.split()
        words = [word for word in words if '@' not in word]
        words = [word for word in words if word not in Conditions.stopwords_english]
        t2 = [word for word in words if word not in Conditions.words_to_exclude]

        t3 = [word for word in t2 if word not in self.ner_list]

        if len(t3) < 5:
            return 'EMPTY_STRING'

        # 5. Lemmatization
        lemmatizer = WordNetLemmatizer()

        t4 = [lemmatizer.lemmatize(word) for word in t3]

        text = Conditions.SPECIAL_PREFIXES.sub('', ' '.join(t4))

        return text

    @staticmethod
    def get_tokenized_sentence_list(text: str) -> List[str]:
        """
        Tokenizes the input text.

        Args:
            text (str): Input text.

        Returns:
            List[str]: List of tokens.
        """

        tokenized_sentence = text.split()

        return tokenized_sentence

    def process_long_text(self):
        # TODO: ADD A TEST AND DOCSTRING
        self.df['detailed_description'] = self.df['detailed_description'].apply(lambda x: ' '.join(x.split('*')[2:]))

    def process_full_text(self):
        self.df['full_text'] = self.df['short_description'] + '-' + self.df['detailed_description']

    def add_cols_wrapper(self) -> pd.DataFrame:
        """
        Adds columns to the dataframe.

        Returns:
            pd.DataFrame: Updated dataframe.
        """
        assert 'full_text' in self.df.columns
        self.df = self.df.copy()
        self.df['clean_text'] = self.df['full_text'].apply(lambda x: self.base_text_preprocessing(x))
        self.df = self.df[self.df['clean_text'] != 'EMPTY_STRING']
        self.df['tokens'] = self.df['clean_text'].apply(lambda x: self.get_tokenized_sentence_list(x))

        return self.df[
            ['incident_id', 'creation_date', 'category_code',
             'category_description', 'facility_code', 'full_text', 'tokens', 'clean_text', ]]

    def execute_steps(self):
        self.sanity_checks()

        self.get_map_notification_types()

        self.process_long_text()

        # Process full text
        self.process_full_text()

        output_df = self.add_cols_wrapper()

        output_df = self.base_preprocessing_remove_duplicates(output_df)

        return output_df.reset_index(drop=True)


def ner_wrapper(sentence):
    def extract_entities_nltk(text):
        words = word_tokenize(text)

        tagged = pos_tag(words)
        entities = ne_chunk(tagged)

        return entities

    # sentence = 'Jani Kristian the organization of my dog '
    result_nltk = extract_entities_nltk(sentence)

    def convert_to_dict(entity_list):
        result_dict = []
        for item in entity_list:
            if isinstance(item, Tree):
                label = item.label()
                leaves = item.leaves()
                result_dict.append({label: [word for word, pos in leaves]})
            else:
                result_dict.append({item[1]: item[0]})
        return result_dict

    d_cont = convert_to_dict(result_nltk)
    nested_list = [d[k] for d in d_cont for k, v in d.items() if k in ['PERSON', 'ORGANIZATION']]  # 'GPE', 'NNP'
    flattened_list = [i if isinstance(i, list) else [i] for i in nested_list]
    result = [item for sublist in flattened_list for item in sublist]

    return result


def stratified_sample_data(df: pd.DataFrame,
                           samples_per_month: int = 500,
                           total_samples: int = 3000,
                           start_date: str = '2023-10-01',
                           end_date: str = '2024-04-01') -> pd.DataFrame:
    """
    Stratified sampling of a DataFrame based on the number of samples per month.

    Args:
        df (pd.DataFrame): Input DataFrame.
        samples_per_month (int): Number of samples to be taken per month. Default is 500.
        total_samples (int): Total number of samples to be taken. Default is 3000.
        start_date (str): Start date for sampling. Default is '2023-10-01'.
        end_date (str): End date for sampling. Default is '2024-04-01'.

    Returns:
        pd.DataFrame: Sampled DataFrame.

    """

    # Remove duplicates
    df = df[~df.duplicated(subset=['detailed_description'])]

    # Convert creation_date to datetime format
    df['creation_date'] = pd.to_datetime(df['creation_date'])

    # Calculate the number of samples per month
    total_samples = total_samples
    months = pd.date_range(start=start_date, end=end_date, freq='M')

    # Initialize an empty DataFrame to store the sampled data
    sampled_df = pd.DataFrame()

    # Iterate over each month and sample 500 rows
    for month in months:
        month_df = df[(df['creation_date'].dt.month == month.month) & (df['creation_date'].dt.year == month.year)]
        sampled_month_df = month_df.sample(n=min(samples_per_month, len(month_df)),
                                           random_state=42)  # Change random_state as needed for reproducibility
        sampled_df = pd.concat([sampled_df, sampled_month_df])

    # If the total number of samples is greater than 3000, randomly sample from the sampled_df
    if len(sampled_df) > total_samples:
        sampled_df = sampled_df.sample(n=total_samples,
                                       random_state=42)  # Change random_state as needed for reproducibility

    return sampled_df
