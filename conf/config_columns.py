from typing import List

# Define default value for output_columns
DEFAULT_OUTPUT_COLUMNS = ['incident_id', 'creation_date', 'facility_code', 'full_text',
                          'document', 'cluster_name', 'cluster_name_sub', 'grouped_topics', 'final_cluster',
                          'cluster_confidence', 'sentiment', 'sentiment_score', 'category_description']

# Alternative output columns configuration
# DEFAULT_OUTPUT_COLUMNS = ['incident_id', 'creation_date', 'facility_code', 'full_text',
#                           'document', 'cluster_name_sub', 'grouped_topics', 'final_cluster',
#                           'cluster_confidence', 'sentiment', 'sentiment_score', 'category_description']

PREPROCESSED_DF_COLUMNS = ['clean_text', 'category_description', 'incident_id',
                           'facility_code', 'creation_date', 'full_text']


class DefaultColumns:
    output_columns: List[str] = DEFAULT_OUTPUT_COLUMNS
    preprocessed_df_columns: List[str] = PREPROCESSED_DF_COLUMNS
