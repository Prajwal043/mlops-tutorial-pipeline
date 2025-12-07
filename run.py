from ml_project.data_loader import DataLoader
from ml_project.trainer import ModelTrainer
from ml_project.logger import get_logger
from ml_project.config import load_config
from ml_project.exceptions import MLProjectError

logger = get_logger(__name__)


if __name__ == "__main__":
    logger.info("==== Training pipeline started ====")

    try:
        config_path: str = "configs/train.yaml"
        config = load_config(config_path)

        data_path: str = config["paths"]["data_path"]
        model_dir: str = config["paths"]["model_dir"]
        model_config = config["model"]
        train_config = config["train"]

        data_loader = DataLoader(data_path=data_path)
        df = data_loader.load_data()

        trainer = ModelTrainer(
            model_dir=model_dir,
            model_config=model_config,
            train_config=train_config,
        )

        accuracy: float = trainer.train(df)
        model_path: str = trainer.save_model()

        logger.info("Training completed successfully")
        logger.info(f"Final Accuracy: {accuracy:.4f}")
        logger.info(f"Model saved at: {model_path}")

    except MLProjectError as e:
        logger.exception(f"ML project error occurred: {e}")
    except Exception as e:
        logger.exception(f"Unexpected error occurred: {e}")

    logger.info("==== Training pipeline finished ====")
