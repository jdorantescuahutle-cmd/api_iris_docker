import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
modelo = DecisionTreeClassifier(random_state=42)
modelo.fit(X_train, y_train)
precision = modelo.score(X_test, y_test)
print(f"Precision en prueba: {precision:.2f}")
joblib.dump(modelo, "modelo_iris.joblib")
print("Modelo guardado en modelo_iris.joblib")
