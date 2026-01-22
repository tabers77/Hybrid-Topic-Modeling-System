""" Code for uploading models, parameters and metrics to mlflow """
import mlflow
import logging

logging.basicConfig(level=logging.INFO)


class MLFlowLogger:
    """A class for logging experiments using MLflow.

    Example of how to initiate the UI:
    mlflow ui --backend-store-uri file:///path/to/your/project/mlruns
    """

    def __init__(
            self,
            configs,
            experiment_name=None,
            tags=None,
            registry_uri: str = "file:///path/to/your/project/mlruns"
    ) -> None:
        """
        Initialize the MLFlowLogger.

        Parameters:
        - experiment_name (str): The name of the MLflow experiment.
        - tags (Optional[Dict[str, str]]): Optional tags to be associated with the experiment.
        - local_run (bool): Whether the experiment is running locally and not on Databricks (default is True).
        - registry_uri (str): The URI of the MLflow registry (default is a local file URI).
          Note that this URI is valid for local runs only.
        """
        self.experiment_name = experiment_name
        self.local_run = configs.local_run

        if tags is None:
            self.tags = {"team": "Analytics Principal",
                         "dataset": "Wine",
                         "release.version": "2.2.2"}
        else:
            self.tags = tags

        mlflow.set_registry_uri(registry_uri)

    @staticmethod
    def end_run() -> None:
        """
        End the active MLflow run if there is one.

        This method checks if there is an active run and ends it. Otherwise, it logs a message.
        """
        active_run = mlflow.active_run()
        if active_run:
            mlflow.end_run()
            logging.info('Run ended...')
        else:
            logging.info('There is no mlflow active run...')

    def set_mlflow_experiment(self) -> None:

        # Observe that by default we share the experiments with other databricks users
        if self.experiment_name is None:
            raise ValueError('Please set an experiment name first')

        self.experiment_name = f'/Shared/{self.experiment_name}/' if not self.local_run else self.experiment_name

        mlflow.set_experiment(experiment_name=self.experiment_name)

    def log_general_parameters(self, model, eval_tables, run_name_tag: str,
                               figures: dict,
                               # sample_size: float,
                               end_active_run: bool = False) -> None:
        """
        Upload baseline scores during autopilot mode.

        Note: Make sure to start the UI by running `mlflow ui`.

         :param feature_cols:
             Dictionary of features in the dataset.
        :param eval_tables:
            The DataFrame with evaluation results.
        :param run_name_tag:
            The run_name_tag for MLflow.
        :param model:
            The model.
        :param figures:
            A dictionary mapping species to Matplotlib figures.
        :param sample_size:
            The sample size parameter.
        :param end_active_run:
            Whether to end the active run before starting a new one.
        """

        self.set_mlflow_experiment()

        if end_active_run:
            self.end_run()

        # mlflow.set_tags(self.tags)

        run_name = f'{run_name_tag}_{model.__class__.__name__}'

        with mlflow.start_run(run_name=run_name, nested=False):
            # -----------------------
            # 1. Log model parameters
            # -----------------------
            params = model.get_params()
            mlflow.log_params(params)

            # ---------------------------------------
            # 2. Log evaluation tables in json format
            # ---------------------------------------
            # for table_name, table in eval_tables.items():
            mlflow.log_table(data=eval_tables.results_table, artifact_file="results.json")

            # ---------------------------------------------
            # 3. Log aggregated metrics from adjusted model
            # ---------------------------------------------
            for k, v in eval_tables.results.items():
                if k != 'results_table':
                    mlflow.log_metric(k, v)

            # ---------------------------------
            # 4. Log feature importance figures
            # ---------------------------------
            if isinstance(figures, dict):
                for figure_name, fig in figures.items():
                    mlflow.log_figure(fig, f'plots/{figure_name}.png')
            else:
                raise ValueError('The format expected is dict')

            # -------------------------
            # 5. Log general parameters
            # -------------------------
            # TODO: CHANGE
            # mlflow.log_param('sample_size', sample_size)

        mlflow.end_run()
