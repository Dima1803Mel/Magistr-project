import os
import pathlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from fastai.tabular.all import load_learner
from pytorch_tabnet.tab_model import TabNetRegressor
from rtdl_revisiting_models import FTTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

MODEL_FAMILIES = {
    "Linear Regression": "Классический ML",
    "Polynomial Regression": "Классический ML",
    "Decision Tree": "Классический ML",
    "Random Forest": "Классический ML",
    "SVM (RBF)": "Классический ML",
    "k-NN": "Классический ML",
    "CatBoost": "Градиентный бустинг",
    "XGBoost": "Градиентный бустинг",
    "XGBoost (Tuned)": "Градиентный бустинг",
    "LightGBM": "Градиентный бустинг",
    "MLP (FastAI)": "Глубокое обучение",
    "TabNet": "Глубокое обучение",
    "FT-Transformer": "Глубокое обучение",
}


class ModelManager:
    def __init__(self):
        self.registry = {"california": {}, "medical": {}}
        self.artifacts = {"california": {}, "medical": {}}
        self.metrics = {"california": {}, "medical": {}}

    def load_all(self):
        """Загружает модели, скейлеры и вычисляет их тестовые метрики (MSE, MAE, R²)."""
        for dataset in ["california", "medical"]:
            ds_dir = MODELS_DIR / dataset
            if not ds_dir.exists():
                continue

            with open(ds_dir / "features.json", "r", encoding="utf-8") as f:
                self.artifacts[dataset]["features"] = json.load(f)

            scaler_name = "ft_scaler.joblib" if dataset == "california" else "x_scaler.joblib"
            self.artifacts[dataset]["x_scaler"] = joblib.load(ds_dir / scaler_name)

            if (ds_dir / "y_scaler.joblib").exists():
                self.artifacts[dataset]["y_scaler"] = joblib.load(ds_dir / "y_scaler.joblib")

            self.artifacts[dataset]["poly"] = joblib.load(ds_dir / "poly_transformer.joblib")

            ml_files = {
                "Linear Regression": "linear_regression.joblib",
                "Polynomial Regression": "polynomial_regression.joblib",
                "Decision Tree": "decision_tree.joblib",
                "Random Forest": "random_forest.joblib",
                "SVM (RBF)": "svm.joblib",
                "k-NN": "knn.joblib",
                "CatBoost": "catboost.joblib",
                "XGBoost": "xgboost.joblib",
                "LightGBM": "lightgbm.joblib",
            }
            if (ds_dir / "xgboost_tuned.joblib").exists():
                ml_files["XGBoost (Tuned)"] = "xgboost_tuned.joblib"

            for name, filename in ml_files.items():
                path = ds_dir / filename
                if path.exists():
                    self.registry[dataset][name] = joblib.load(path)

            # FastAI MLP (патч для загрузки моделей, сохранённых на Windows, в Linux)
            mlp_path = ds_dir / "fastai_mlp.pkl"
            if mlp_path.exists():
                if os.name != "nt":
                    temp = pathlib.WindowsPath
                    pathlib.WindowsPath = pathlib.PosixPath
                    try:
                        self.registry[dataset]["MLP (FastAI)"] = load_learner(mlp_path, cpu=True)
                    finally:
                        pathlib.WindowsPath = temp
                else:
                    self.registry[dataset]["MLP (FastAI)"] = load_learner(mlp_path, cpu=True)


            tabnet_path = ds_dir / "tabnet_model.zip"
            if tabnet_path.exists():
                tabnet = TabNetRegressor()
                tabnet.load_model(str(tabnet_path))
                self.registry[dataset]["TabNet"] = tabnet

            ft_path = ds_dir / "ft_transformer.pt"
            if ft_path.exists():
                ckpt = torch.load(ft_path, map_location="cpu", weights_only=False)
                ft = FTTransformer(
                    n_cont_features=ckpt["n_cont_features"],
                    cat_cardinalities=ckpt["cat_cardinalities"],
                    d_out=1,
                    **ckpt["ft_kwargs"],
                )
                ft.load_state_dict(ckpt["model_state_dict"])
                ft.eval()
                self.registry[dataset]["FT-Transformer"] = ft

            # Вычисляем реальные метрики на X_test / y_test
            self._evaluate_on_test(dataset)

    def _batch_predict(self, dataset: str, name: str, df_raw: pd.DataFrame) -> np.ndarray:
        """Векторное предсказание для батча строк (используется и для теста, и для 1 строки)."""
        art = self.artifacts[dataset]
        model = self.registry[dataset][name]

        if dataset == "california":
            df_feat = df_raw[art["features"]]
            X_scaled = art["x_scaler"].transform(df_feat).astype(np.float32)

            if name == "Polynomial Regression":
                return model.predict(art["poly"].transform(df_feat))
            elif name == "MLP (FastAI)":
                dl = model.dls.test_dl(df_feat)
                preds, _ = model.get_preds(dl=dl)
                return np.expm1(preds.numpy().reshape(-1))
            elif name == "TabNet":
                return model.predict(df_feat.to_numpy()).reshape(-1)
            elif name == "FT-Transformer":
                with torch.no_grad():
                    return model(torch.tensor(X_scaled), None).numpy().reshape(-1)
            else:
                return model.predict(df_feat)

        elif dataset == "medical":
            df_enc = pd.DataFrame({
                "age": df_raw["age"],
                "bmi": df_raw["bmi"],
                "children": df_raw["children"],
                "sex_male": df_raw["sex"] == "male",
                "smoker_yes": df_raw["smoker"] == "yes",
                "region_northwest": df_raw["region"] == "northwest",
                "region_southeast": df_raw["region"] == "southeast",
                "region_southwest": df_raw["region"] == "southwest",
            })[art["features"]]
            X_scaled = art["x_scaler"].transform(df_enc).astype(np.float32)
            y_scaler = art["y_scaler"]

            if name == "Polynomial Regression":
                return model.predict(art["poly"].transform(X_scaled))
            elif name in ["XGBoost (Tuned)", "LightGBM"]:
                return model.predict(df_enc)
            elif name == "MLP (FastAI)":
                dl = model.dls.test_dl(df_raw[["age", "sex", "bmi", "children", "smoker", "region"]])
                preds, _ = model.get_preds(dl=dl)
                return preds.numpy().reshape(-1)
            elif name == "TabNet":
                pred_s = model.predict(X_scaled)
                return y_scaler.inverse_transform(pred_s).reshape(-1)
            elif name == "FT-Transformer":
                with torch.no_grad():
                    pred_s = model(torch.tensor(X_scaled), None).numpy().reshape(-1, 1)
                    return y_scaler.inverse_transform(pred_s).reshape(-1)
            else:
                return model.predict(X_scaled)

    def _evaluate_on_test(self, dataset: str):
        """Считает MSE, MAE и R² на отложенной тестовой выборке для каждой загруженной модели."""
        if dataset == "california" and self.registry["california"]:
            cal = fetch_california_housing()
            X = pd.DataFrame(cal.data, columns=cal.feature_names)
            y = cal.target
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            for name in self.registry["california"]:
                preds = self._batch_predict("california", name, X_test)
                self.metrics["california"][name] = {
                    "mse": round(float(mean_squared_error(y_test, preds)), 4),
                    "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                    "r2": round(float(r2_score(y_test, preds)), 4),
                }

        elif dataset == "medical" and self.registry["medical"]:
            csv_path = next(
                (p for p in [BASE_DIR / "insurance.csv", BASE_DIR / "notebooks" / "insurance.csv"] if p.exists()),
                None,
            )
            if csv_path:
                df_med = pd.read_csv(csv_path)
                X = df_med.drop("charges", axis=1)
                y = df_med["charges"].to_numpy()
                _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                for name in self.registry["medical"]:
                    preds = self._batch_predict("medical", name, X_test)
                    self.metrics["medical"][name] = {
                        "mse": round(float(mean_squared_error(y_test, preds)), 2),
                        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
                        "r2": round(float(r2_score(y_test, preds)), 4),
                    }

    def predict_all(self, dataset: str, input_data: dict) -> list[dict]:
        """Возвращает прогноз для введенного объекта + посчитанные метрики ошибки модели."""
        df_single = pd.DataFrame([input_data])
        results = []

        for name in self.registry[dataset]:
            t0 = time.perf_counter()
            pred = float(np.asarray(self._batch_predict(dataset, name, df_single)).reshape(-1).item())
            elapsed_ms = (time.perf_counter() - t0) * 1000

            m = self.metrics[dataset].get(name, {"mse": None, "mae": None, "r2": None})
            decimals = 4 if dataset == "california" else 2

            results.append({
                "model": name,
                "family": MODEL_FAMILIES.get(name, "Другое"),
                "prediction": round(pred, decimals),
                "test_mae": m["mae"],
                "test_mse": m["mse"],
                "test_r2": m["r2"],
                "inference_ms": round(elapsed_ms, 2),
            })

        # Сортируем от лучшей модели к худшей (по R²)
        results.sort(key=lambda x: x["test_r2"] if x["test_r2"] is not None else -999, reverse=True)
        return results


manager = ModelManager()
