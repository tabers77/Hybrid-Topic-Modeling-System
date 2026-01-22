"""
Database Connectors Module

This module provides connectors for various data sources.
For portfolio demonstration, the actual connection details are abstracted.
In production, configure your database credentials in a .env file.

Required environment variables (if using Snowflake):
- SNOWFLAKE_USER
- SNOWFLAKE_ROLE
- SNOWFLAKE_AUTHENTICATOR
- SNOWFLAKE_ACCOUNT
- SNOWFLAKE_WAREHOUSE
- SNOWFLAKE_DATABASE
- SNOWFLAKE_SCHEMA
- SNOWFLAKE_PASSWORD
"""

import snowflake.connector
import pandas as pd
from decouple import config
import logging
from conf.config import Cfg
from pyspark.sql import SparkSession
from typing import List

logging.basicConfig(level=logging.WARNING)


class SnowFlakeConn:
    """
    Generic database connector class.
    
    This class demonstrates connection patterns that can be adapted
    for various SQL databases (Snowflake, PostgreSQL, MySQL, etc.).
    """
    def __init__(self, configs):
        self.configs = configs

    def get_connector(self, **kwargs):
        """
        Establish database connection.
        
        For portfolio purposes, configure your specific database credentials.
        """
        if self.configs.local_run:
            con = snowflake.connector.connect(user=config('SNOWFLAKE_USER'),
                                              role=config('SNOWFLAKE_ROLE'),
                                              authenticator=config('SNOWFLAKE_AUTHENTICATOR'),
                                              account=config('SNOWFLAKE_ACCOUNT'),
                                              warehouse=config('SNOWFLAKE_WAREHOUSE'),
                                              database=config('SNOWFLAKE_DATABASE'),
                                              schema=config('SNOWFLAKE_SCHEMA'),
                                              password=config('SNOWFLAKE_PASSWORD')
                                              )
        else:
            con = snowflake.connector.connect(**kwargs)

        return con

    def sql_to_pandas_df(self, connector, query=None):
        logging.info('Converting from SQL to pandas dataframe...')
        if query is None:
            query_path = Cfg.paths.sql_query_local if self.configs.local_run else Cfg.paths.sql_query

            with open(query_path) as sql_file:
                query = sql_file.read()

        dataframe = pd.read_sql(sql=query, con=connector)

        return dataframe


def write_data_to_hive(df: pd.DataFrame, file_name: str) -> None:
    """
    Write a Pandas DataFrame to a Hive table in Databricks.
    
    Note: This function is specific to Databricks/PySpark environments.
    Adapt as needed for your data warehousing solution.

    Parameters:
        df (DataFrame): The Pandas DataFrame to be written to Hive.
        file_name (str): The name of the table to be created in Hive.

    Returns:
        None
    """
    # Set up Spark session
    spark = SparkSession.builder.appName('SafetyClassifier').config("spark.rpc.message.maxSize", "512m").getOrCreate()

    # Convert Pandas DataFrame to Spark DataFrame
    spark_df = spark.createDataFrame(df)

    # Save Spark DataFrame to Hive table
    spark_df.write.mode("overwrite").saveAsTable(f'{Cfg.constants.HIVE_LOCATION}.{file_name}')


def remove_data_from_hive(table_names: List[str]) -> None:
    """
    Remove tables from Hive in Databricks.
    
    Note: Use with caution in production environments.

    Parameters:
        table_names (List[str]): A list of table names to be removed from Hive.

    Returns:
        None
    """
    # Set up Spark session
    spark = SparkSession.builder.appName('SafetyClassifier').config("spark.rpc.message.maxSize", "512m").getOrCreate()

    # Loop through table names and drop each table from Hive
    for table_name in table_names:
        spark.sql(f"DROP TABLE IF EXISTS {Cfg.constants.HIVE_LOCATION}.{table_name}")
