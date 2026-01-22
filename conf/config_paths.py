from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class ConfigPaths:
    input_data_local: Path = Path('data/sample_df.csv')
    input_data_dbs: Path = Path('/dbfs/FileStore/safety_project/sample_df.csv')
    sql_query: Path = Path('/workspace/repos/safety_classifier/sql/base_query')
    sql_query_local: Path = Path('sql/base_query')
