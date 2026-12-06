import os
import sys
import time
from pathlib import Path
import mlflow
import pandas as pd

# Добавляем корень проекта в sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.models import manager, MODEL_FAMILIES, MODELS_DIR

# Подключаемся к локальному серверу MLflow (из Docker Compose)
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(MLFLOW_URI)

# Сопоставление названий моделей с их сохранёнными файлами для загрузки в артефакты MLflow
ARTIFACT_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Polynomial Regression": "polynomial_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "SVM (RBF)": "svm.joblib",
    "k-NN": "knn.joblib",
    "CatBoost": "catboost.joblib",
    "XGBoost": "xgboost.joblib",
    "XGBoost (Tuned)": "xgboost_tuned.joblib",
    "LightGBM": "lightgbm.joblib",
    "MLP (FastAI)": "fastai_mlp.pkl",
    "TabNet": "tabnet_model.zip",
    "FT-Transformer": "ft_transformer.pt",
}


def log_all_experiments():
    print(f"Подключение к MLflow по адресу: {MLFLOW_URI}")
    print("Загрузка моделей и расчёт метрик на тестовых выборках...")
    manager.load_all()

    experiments = {
        "california": "California_Housing_Benchmark",
        "medical": "Medical_Cost_Insurance_Benchmark",
    }

    for ds_key, exp_name in experiments.items():
        if not manager.registry[ds_key]:
            print(f"⚠️ Модели для {ds_key} не найдены, пропускаем.")
            continue

        mlflow.set_experiment(exp_name)
        print(f"\n=== Логирование эксперимента: {exp_name} ===")

        # Тестовый пример для замера средней скорости инференса (100 прогонов)
        sample_input = (
            {
                "MedInc": 3.87, "HouseAge": 28.0, "AveRooms": 5.4, "AveBedrms": 1.05,
                "Population": 1425.0, "AveOccup": 3.0, "Latitude": 35.63, "Longitude": -119.57,
            }
            if ds_key == "california"
            else {
                "age": 35, "sex": "male", "bmi": 27.5,
                "children": 1, "smoker": "no", "region": "southwest",
            }
        )
        df_sample = pd.DataFrame([sample_input])

        for model_name in manager.registry[ds_key]:
            metrics = manager.metrics[ds_key].get(model_name, {})
            if not metrics:
                continue

            # Замеряем среднее время инференса на 50 запросах
            t0 = time.perf_counter()
            for _ in range(50):
                manager._batch_predict(ds_key, model_name, df_sample)
            avg_latency_ms = ((time.perf_counter() - t0) / 50) * 1000

            with mlflow.start_run(run_name=model_name):
                # 1. Логируем параметры и метаданные
                mlflow.log_param("dataset", ds_key)
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("model_family", MODEL_FAMILIES.get(model_name, "Other"))
                mlflow.log_param("test_split_random_state", 42)

                # 2. Логируем метрики качества и скорости
                mlflow.log_metric("test_mse", metrics["mse"])
                mlflow.log_metric("test_mae", metrics["mae"])
                mlflow.log_metric("test_r2", metrics["r2"])
                mlflow.log_metric("inference_latency_ms", round(avg_latency_ms, 3))

                # 3. Прикрепляем файл весов модели как артефакт в MLflow
                artifact_filename = ARTIFACT_FILES.get(model_name)
                if artifact_filename:
                    artifact_path = MODELS_DIR / ds_key / artifact_filename
                    if artifact_path.exists():
                        mlflow.log_artifact(str(artifact_path), artifact_path="model_weights")

                print(
                    f"✅ {model_name:<22} | R²: {metrics['r2']:>7.4f} | "
                    f"MSE: {metrics['mse']:>12} | Latency: {avg_latency_ms:.2f} ms"
                )

    print("\n🎉 Все модели, метрики и артефакты успешно загружены в MLflow!")


if __name__ == "__main__":
    log_all_experiments()
