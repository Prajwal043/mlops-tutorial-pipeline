import argparse

from ml_project.config import load_config
from ml_project.logger import get_logger
from ml_project.etl.pipeline import ETLPipeline
from ml_project.data_loader import DataLoader
from ml_project.trainer import ModelTrainer
from ml_project.exceptions import MLProjectError

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run full ETL + training pipeline")

    parser.add_argument(
        "--etl-config",
        type=str,
        default="configs/etl.yaml",
        help="Path to ETL config YAML file",
    )
    parser.add_argument(
        "--train-config",
        type=str,
        default="configs/train.yaml",
        help="Path to training config YAML file",
    )

    return parser.parse_args()


def run_etl(etl_config_path: str):
    logger.info(f">>> [FULL PIPELINE] Starting ETL stage using {etl_config_path}")
    full_config = load_config(etl_config_path)
    etl_config = full_config["etl"]
    env = full_config.get("env", "unknown")

    logger.info(f"[FULL PIPELINE] ETL environment: {env}")

    etl_pipeline = ETLPipeline(etl_config=etl_config)
    etl_pipeline.run()

    logger.info(">>> [FULL PIPELINE] ETL stage completed")


def run_training(train_config_path: str):
    logger.info(f">>> [FULL PIPELINE] Starting training stage using {train_config_path}")

    train_config_all = load_config(train_config_path)
    env = train_config_all.get("env", "unknown")
    logger.info(f"[FULL PIPELINE] Training environment: {env}")

    paths_cfg = train_config_all["paths"]
    model_cfg = train_config_all["model"]
    train_cfg = train_config_all["train"]

    data_path = paths_cfg["data_path"]
    model_dir = paths_cfg["model_dir"]

    data_loader = DataLoader(data_path=data_path)
    df = data_loader.load_data()

    trainer = ModelTrainer(
        model_dir=model_dir,
        model_config=model_cfg,
        train_config=train_cfg,
    )

    accuracy = trainer.train(df)
    model_path = trainer.save_model()

    logger.info(f"[FULL PIPELINE] Training completed. Accuracy: {accuracy:.4f}")
    logger.info(f"[FULL PIPELINE] Model saved at: {model_path}")


if __name__ == "__main__":
    args = parse_args()

    logger.info("===== FULL PIPELINE RUN STARTED =====")
    logger.info(f"Using ETL config: {args.etl_config}")
    logger.info(f"Using Train config: {args.train_config}")

    try:
        run_etl(args.etl_config)
        run_training(args.train_config)
        logger.info("===== FULL PIPELINE RUN COMPLETED SUCCESSFULLY =====")
    except MLProjectError as e:
        logger.exception(f"ML project error during full pipeline: {e}")
    except Exception as e:
        logger.exception(f"Unexpected error during full pipeline: {e}")
