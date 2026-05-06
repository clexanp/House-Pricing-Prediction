import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.logger import buat_logger
from src.data.data_loader import muat_data_mentah, tampilkan_info_data
from src.data.data_preprocessor import proses_data_lengkap
from src.models.trainer import training_dengan_mlflow

logger = buat_logger("main_training")


def jalankan_pipeline():

    logger.info("=" * 70)
    logger.info("PIPELINE PREDIKSI HARGA RUMAH — MULAI")
    logger.info("Dataset: House Prices - Advanced Regression Techniques (Kaggle)")
    logger.info("=" * 70)

    logger.info("\n[PROSES 1/3] MEMUAT DATASET")
    logger.info("-" * 40)

    df = muat_data_mentah(path_csv="data/train.csv")

    tampilkan_info_data(df)

    logger.info(f"✓ Data berhasil dimuat: {df.shape[0]} baris × {df.shape[1]} kolom")

    logger.info("\n[PROSES 2/3] PREPROCESSING DATA")
    logger.info("-" * 40)

    X_latih, X_uji, y_latih, y_uji, dict_encoder = proses_data_lengkap(df)

    logger.info(f"✓ Preprocessing selesai")
    logger.info(f"  Training: {X_latih.shape[0]} baris, {X_latih.shape[1]} fitur")
    logger.info(f"  Test    : {X_uji.shape[0]} baris")

    logger.info("\n[PROSES 3/3] TRAINING MODEL + MLFLOW TRACKING")
    logger.info("-" * 40)

    model, metrik_akhir = training_dengan_mlflow(X_latih, X_uji, y_latih, y_uji)

    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE SELESAI — RINGKASAN HASIL")
    logger.info("=" * 70)
    logger.info(f"  RMSE Test  : ${metrik_akhir['rmse']:>10,.0f}")
    logger.info(f"  MAE  Test  : ${metrik_akhir['mae']:>10,.0f}")
    logger.info(f"  R²   Test  : {metrik_akhir['r2']:>10.4f}")
    logger.info("Langkah selanjutnya:")
    logger.info("  1. Lihat dashboard MLflow  : mlflow ui")
    logger.info("  2. Jalankan API FastAPI     : python main.py")
    logger.info("  3. Buka dokumentasi API    : http://localhost:8000/docs")
    logger.info("=" * 70)

if __name__ == "__main__":
    jalankan_pipeline()
