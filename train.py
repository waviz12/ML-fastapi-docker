import joblib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Загрузка данных
iris = load_iris()
X, y = iris.data, iris.target

# Разделение
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- MLflow эксперимент ---
mlflow.set_experiment("Iris_Classification_Experiment")

with mlflow.start_run():
    # Параметры модели
    max_iter = 200
    C = 1.0
    solver = 'lbfgs'
    
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("C", C)
    mlflow.log_param("solver", solver)
    
    # Обучение
    model = LogisticRegression(max_iter=max_iter, C=C, solver=solver, random_state=42)
    model.fit(X_train, y_train)
    
    # Предсказания и метрики
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("f1_score", f1)
    
    # Сохраняем модель как артефакт MLflow
    mlflow.sklearn.log_model(model, "iris_model")
    
    # Сохраняем локально для FastAPI
    joblib.dump(model, "model.joblib")
    
    print(f"✅ Accuracy: {acc:.2f}, Precision: {prec:.2f}, Recall: {rec:.2f}, F1: {f1:.2f}")
    print("Model saved as model.joblib")
    
    # Регистрация в Model Registry (после завершения run)
    # model_uri = f"runs:/{mlflow.active_run().info.run_id}/iris_model"
    # mlflow.register_model(model_uri, "IrisClassifier")

print("🏁 Training complete.")