from ml_project.etl.sqlite_loader import SQLiteLoader
from ml_project.etl.transformer import DataTransformer
from ml_project.logger import get_logger

logger = get_logger(__name__)


if __name__ == "__main__":
    db_path = "data/database/titanic.db"
    output_csv = "data/processed/titanic_processed.csv"
    output_parquet = "data/processed/titanic_processed.parquet"

    loader = SQLiteLoader(db_path=db_path)
    transformer = DataTransformer()

    # SQL join (same as test_query)
    join_query = """
    SELECT p.PassengerId, p.Name, p.Sex, p.Age,
           t.Pclass, t.Fare, t.Embarked, t.Survived
    FROM passengers p
    JOIN tickets t
    ON p.PassengerId = t.PassengerId
    """

    df = loader.run_query(join_query)
    df_transformed = transformer.transform(df)

    # Save processed outputs
    import os
    os.makedirs("data/processed", exist_ok=True)

    df_transformed.to_csv(output_csv, index=False)
    df_transformed.to_parquet(output_parquet, index=False)

    logger.info(f"Processed dataset saved to: {output_csv}")
    logger.info(f"Processed dataset saved to: {output_parquet}")
