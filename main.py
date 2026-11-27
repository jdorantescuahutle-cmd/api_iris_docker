from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="API Clasificador Iris")
modelo = joblib.load("modelo_iris.joblib")
clases = ["setosa", "versicolor", "virginica"]

class FlorInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def inicio():
    return FileResponse("index.html")

@app.post("/predict")
def predecir(datos: FlorInput):
    entrada = np.array([[datos.sepal_length, datos.sepal_width, datos.petal_length, datos.petal_width]])
    pred = int(modelo.predict(entrada)[0])
    return {"clase_id": pred, "especie": clases[pred]}
