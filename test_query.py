from ml_project.etl.sqlite_loader import SQLiteLoader

db_path = "data/database/titanic.db"
loader = SQLiteLoader(db_path=db_path)

query = """
SELECT p.PassengerId, p.Name, p.Sex, p.Age,
       t.Pclass, t.Fare, t.Embarked, t.Survived
FROM passengers p
JOIN tickets t
ON p.PassengerId = t.PassengerId
"""
df = loader.run_query(query)
print(df)
