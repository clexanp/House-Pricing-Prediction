import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Optional

from src.utils.logger import logger_training
from src.utils.config import KONFIGURASI


def buat_model(params_kustom: Optional[dict] = None) -> xgb.XGBRegressor:

    cfg_model = KONFIGURASI["model"]

    params = {
        "n_estimators"     : cfg_model.get("n_estimators", 300),
        "learning_rate"    : cfg_model.get("learning_rate", 0.05),
        "max_depth"        : cfg_model.get("max_depth", 6),
        "colsample_bytree" : cfg_model.get("colsample_bytree", 0.8),
        "subsample"        : cfg_model.get("subsample", 0.8),
        "min_child_weight" : cfg_model.get("min_child_weight", 3),
        "random_state"     : cfg_model.get("random_state", 42),
        "n_jobs"           : -1,      
        "verbosity"        : 0,       
        "objective"        : "reg:squarederror",  
    }

    if params_kustom:
        params.update(params_kustom)
        logger_training.info(f"Menggunakan Parameter Custom: {params_kustom}")

    model = xgb.XGBRegressor(**params)

    logger_training.info(f"Model {cfg_model.get('nama', 'XGBoostRegressor')} Berhasil Dibuat")
    logger_training.info(f"Parameter Model: n_estimators={params['n_estimators']}, "
                         f"lr={params['learning_rate']}, "
                         f"max_depth={params['max_depth']}")

    return model


def hitung_feature_importance(model: xgb.XGBRegressor,
                               nama_fitur: list) -> pd.DataFrame:

    skor_kepentingan = model.feature_importances_

    df_importance = pd.DataFrame({
        "nama_fitur"         : nama_fitur,
        "skor_kepentingan"   : skor_kepentingan
    })

    df_importance = df_importance.sort_values(
        "skor_kepentingan", ascending=False
    ).reset_index(drop=True)

    logger_training.info("10 Fitur Terpenting:")
    for _, baris in df_importance.head(10).iterrows():
        logger_training.info(f"   {baris['nama_fitur']:<35} : {baris['skor_kepentingan']:.4f}")

    return df_importance
