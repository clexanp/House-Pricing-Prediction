# Proses membuat modul yang akan digunakan untuk memuat dataset
# Fungsi nya jika ingin mengubah bagian preprocessing atau training
# bisa di file ini

import pandas as pd    
import os              

# Proses import logger buat data pipeline
from src.utils.logger import logger_data
from src.utils.config import KONFIGURASI


def muat_data_mentah(path_csv: str = None) -> pd.DataFrame:

    if path_csv is None:
        path_csv = KONFIGURASI["data"]["raw_path"]

    logger_data.info(f"Memulai Proses Loading Data Dari: {path_csv}")

    # Proses memvalidasi untuk memastikan file dataset nya sudah ada
    if not os.path.exists(path_csv):
        pesan_error = (
            f"File Dataset Tidak Ditemukan: {path_csv}\n"
        )
        logger_data.error(pesan_error)
        raise FileNotFoundError(pesan_error)

    # Proses membaca dataset 
    df = pd.read_csv(path_csv, index_col="Id")

    # Informasi log yang isinya dataset yang baru dimuat
    logger_data.info(f"Dataset berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    logger_data.info(f"Kolom target 'SalePrice' — min: {df['SalePrice'].min():,.0f} | "
                     f"max: {df['SalePrice'].max():,.0f} | "
                     f"rata-rata: {df['SalePrice'].mean():,.0f}")

    # Proses handle missing value
    jumlah_missing = df.isnull().sum().sum()
    logger_data.info(f"Total nilai kosong (missing values) ditemukan: {jumlah_missing}")

    return df


def tampilkan_info_data(df: pd.DataFrame) -> None:

    # Menampilkan isi informasi dari dataset nya
    logger_data.info("Informasi Dataset")
    logger_data.info(f"Jumlah baris  : {df.shape[0]}")
    logger_data.info(f"Jumlah kolom  : {df.shape[1]}")

    # Memisahkan antara kolom numerik dengan kategorikal
    kolom_numerik    = df.select_dtypes(include=["number"]).columns.tolist()
    kolom_kategorikal = df.select_dtypes(include=["object"]).columns.tolist()

    logger_data.info(f"Kolom numerik   : {len(kolom_numerik)}")
    logger_data.info(f"Kolom kategorikal: {len(kolom_kategorikal)}")

    # Menampilkan kolom missing value beserta detail nya
    missing_per_kolom = df.isnull().sum()
    kolom_ada_missing = missing_per_kolom[missing_per_kolom > 0]

    if len(kolom_ada_missing) > 0:
        logger_data.info(f"Kolom yang Missing Values ({len(kolom_ada_missing)} Kolom):")
        for nama_kolom, jumlah in kolom_ada_missing.sort_values(ascending=False).items():
            persen = (jumlah / len(df)) * 100
            logger_data.info(f"   {nama_kolom:<30} : {jumlah:>4} baris ({persen:.1f}%)")
    else:
        logger_data.info("Tidak Ada Kolom Missing Values")

    logger_data.info("=" * 60)
