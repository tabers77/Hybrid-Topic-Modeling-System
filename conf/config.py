from conf.config_paths import ConfigPaths
from conf.config_columns import DefaultColumns
from conf.config_constants import ConfigConstants
from dataclasses import dataclass, field
from dataclasses_json import dataclass_json


class GlobalConfigs:
    def __init__(self, local_run: bool = True, sample_size: float = 1, random_state: int = 42):
        self.local_run = local_run
        self.sample_size = sample_size
        self.random_state = random_state


class BaseModelConfigs:
    def __init__(self, test_size=0.20,
                 pca_components=2,
                 n_top_words=10,
                 learning_decay=0.9,
                 random_state=42,
                 vector_strategy='count_vect',
                 use_train_split=True):
        self.test_size = test_size
        self.pca_components = pca_components
        self.n_top_words = n_top_words
        self.learning_decay = learning_decay
        self.random_state = random_state
        self.vector_strategy = vector_strategy
        self.use_train_split = use_train_split


@dataclass_json
@dataclass(frozen=True)
class ModelConfig:
    _config: dict = field(default_factory=dict)

    def set_config(self, model_name, **kwargs):
        self._config[model_name] = kwargs

    def get_config(self, model_name):
        return self._config.get(model_name, {})


# Usage
config_manager = ModelConfig()
config_manager.set_config("LatentDirichletAllocation",
                          n_components=29,
                          max_iter=10,
                          learning_decay=0.7,
                          learning_method='online',
                          random_state=BaseModelConfigs().random_state,
                          batch_size=128,
                          evaluate_every=-1,
                          n_jobs=-1
                          )

config_manager.set_config("KMeans",
                          n_clusters=2,  # Number of clusters
                          init='k-means++',  # Method for initialization
                          n_init=10,  # Number of times to run k-means
                          max_iter=300,  # Maximum number of iterations for a single run
                          tol=1e-4,  # Tolerance to declare convergence
                          random_state=BaseModelConfigs().random_state,  # Random state for reproducibility
                          )

config_manager.set_config("Bert",
                          min_topic_size=7,
                          verbose=True,
                          embedding_model='paraphrase-MiniLM-L3-v2'

                          )


# TODO: MIGRATE ALL CONFIGS AS PART OF Cfg
@dataclass(frozen=True)
class Cfg:
    constants: ConfigConstants = ConfigConstants()
    paths: ConfigPaths = ConfigPaths()
    columns: DefaultColumns = DefaultColumns()
