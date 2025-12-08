from ml_project.etl.sqlite_loader import SQLiteLoader
from ml_project.logger import get_logger

logger = get_logger(__name__)


if __name__ == "__main__":
    db_path = "data/database/titanic.db"

    loader = SQLiteLoader(db_path=db_path)

    loader.load_csv("data/raw/passengers.csv", table_name="passengers")
    loader.load_csv("data/raw/tickets.csv", table_name="tickets")

    logger.info("Raw CSVs successfully loaded into SQLite")
