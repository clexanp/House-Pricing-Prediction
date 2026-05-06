# Proses evaluasi metrik terdiri dari:
# 1. RMSE: memproses kesalahan prediksi dalam satuan yang sama dengan 
# target (Sensitif terhadap outlier)
# 2. MAE: memproses rata-rata absolut pada kesalahan prediksi
# 3. R2: memproses berdasarkan variasi nilai, untuk nilai 1 = sempurna
# 0 = kurang baik

import numpy as np
import mlflow
import mlflow.xgboost
import joblib
import os
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.utils.logger import logger_training
from src.utils.config import KONFIGURASI
from src.models.model import buat_model, hitung_feature_importance

def hitung_metrik(y_aktual: np.ndarray,
                  y_prediksi: np.ndarray,
                  dalam_log_space: bool = True) -> dict:
    # Proses perhitungan metrik evaluasi dengan parameter:
    # y_aktual = nilai harga aktual
    # y_prediksi = nilai harga prediksi model
    if dalam_log_space:
        y_aktual   = np.expm1(y_aktual)
        y_prediksi = np.expm1(y_prediksi)

    # RMSE: merupakan akar dari rata-rata kuadrat selisih prediksi 
    # dengan aktual
    rmse = np.sqrt(mean_squared_error(y_aktual, y_prediksi))

    # MAE: merupakan rata-rata absolut dari selisih prediksi
    # dengan aktual
    mae  = mean_absolute_error(y_aktual, y_prediksi)

    # R2: merupakan mengukur kualitas model berdasarkan variasi data
    # dari skala 0 sampai 1
    r2   = r2_score(y_aktual, y_prediksi)

    return {"rmse": rmse, "mae": mae, "r2": r2}


def training_dengan_mlflow(X_latih, X_uji, y_latih, y_uji) -> tuple:

    cfg_mlflow = KONFIGURASI["mlflow"]
    cfg_model  = KONFIGURASI["model"]

    mlflow.set_tracking_uri(cfg_mlflow["tracking_uri"])

    mlflow.set_experiment(cfg_mlflow["nama_eksperimen"])

    logger_training.info("=" * 60)
    logger_training.info("Memulai Training Model Dengan MLFlow Tracking")
    logger_training.info("=" * 60)

    with mlflow.start_run(run_name=cfg_mlflow["nama_run"]) as run:

        id_run = run.info.run_id
        logger_training.info(f"MLflow Run ID: {id_run}")

        params_untuk_log = {
            "n_estimators"     : cfg_model["n_estimators"],
            "learning_rate"    : cfg_model["learning_rate"],
            "max_depth"        : cfg_model["max_depth"],
            "colsample_bytree" : cfg_model["colsample_bytree"],
            "subsample"        : cfg_model["subsample"],
            "min_child_weight" : cfg_model["min_child_weight"],
            "ukuran_test"      : KONFIGURASI["data"]["ukuran_test"],
            "random_state"     : cfg_model["random_state"],
        }
        mlflow.log_params(params_untuk_log)
        logger_training.info(f"Parameter berhasil di-log ke MLflow")

        model = buat_model()

        logger_training.info(f"Mulai training dengan {X_latih.shape[0]} data training...")

        model.fit(
            X_latih, y_latih,
            eval_set=[(X_latih, y_latih), (X_uji, y_uji)],
            verbose=False 
        )

        logger_training.info("Training selesai!")

        pred_latih = model.predict(X_latih)
        metrik_latih = hitung_metrik(y_latih.values, pred_latih)

        pred_uji = model.predict(X_uji)
        metrik_uji = hitung_metrik(y_uji.values, pred_uji)

        mlflow.log_metrics({
            "train_rmse" : metrik_latih["rmse"],
            "train_mae"  : metrik_latih["mae"],
            "train_r2"   : metrik_latih["r2"],
        })

        mlflow.log_metrics({
            "test_rmse"  : metrik_uji["rmse"],
            "test_mae"   : metrik_uji["mae"],
            "test_r2"    : metrik_uji["r2"],
        })

        logger_training.info("METRIK TRAINING SET:")
        logger_training.info(f"   RMSE : Rp {metrik_latih['rmse']:>12,.0f}")
        logger_training.info(f"   MAE  : Rp {metrik_latih['mae']:>12,.0f}")
        logger_training.info(f"   R2   : {metrik_latih['r2']:.4f}")
        logger_training.info("METRIK TEST SET:")
        logger_training.info(f"   RMSE : Rp {metrik_uji['rmse']:>12,.0f}")
        logger_training.info(f"   MAE  : Rp {metrik_uji['mae']:>12,.0f}")
        logger_training.info(f"   R2   : {metrik_uji['r2']:.4f}")

        os.makedirs("models", exist_ok=True)
        path_model = "models/model_harga_rumah.pkl"
        joblib.dump(model, path_model)
        logger_training.info(f"Model disimpan ke: {path_model}")

        mlflow.xgboost.log_model(model, artifact_path="model_xgboost")
        logger_training.info("Model berhasil di-log ke MLflow artifacts")

        df_importance = hitung_feature_importance(model, X_latih.columns.tolist())

        path_importance = "models/feature_importance.csv"
        df_importance.to_csv(path_importance, index=False)
        mlflow.log_artifact(path_importance)

        logger_training.info(f"MLflow Run selesai. ID: {id_run}")
        logger_training.info("Lihat dashboard: jalankan 'mlflow ui' di terminal")

    return model, metrik_uji
