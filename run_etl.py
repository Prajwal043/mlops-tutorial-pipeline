from ml_project.etl.pipeline import ETLPipeline
from ml_project.config import load_config
from ml_project.logger import get_logger

logger = get_logger(__name__)


if __name__ == "__main__":
    logger.info(">>> Running ETL pipeline using configs/etl.yaml")

    config = load_config("configs/etl.yaml")
    etl_config = config["etl"]

    pipeline = ETLPipeline(etl_config=etl_config)
    pipeline.run()
