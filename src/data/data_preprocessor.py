# Proses preprocessing untuk handle kolom yang banyak missing value
# Untuk feature engineering juga seperti buat fitur baru dari yang udah 
# ada
# Untuk encoding kolom kategorikal ke numerik
# Transformasi target variable
# Split pada proses train dan test
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib           
import os

from src.utils.logger import logger_data
from src.utils.config import KONFIGURASI

# Mengambil parameter split dari konfigurasi
UKURAN_TEST    = KONFIGURASI["data"]["ukuran_test"]
RANDOM_STATE   = KONFIGURASI["data"]["random_state"]

def hapus_kolom_banyak_missing(df: pd.DataFrame, ambang_batas: float = 0.45) -> pd.DataFrame:
    # Handle kolom missing value yang melebihi ambang batas, aku 
    # tetapkan ambang batasnya di 45% karena lebih dari itu data 
    # dianggap gk valid dan mengurangi keakuratan nya

    proporsi_missing = df.isnull().mean()   
    kolom_dibuang = proporsi_missing[proporsi_missing > ambang_batas].index.tolist()

    if kolom_dibuang:
        logger_data.info(f"Menghapus {len(kolom_dibuang)} kolom yang missing > {ambang_batas*100:.0f}%: "
                         f"{kolom_dibuang}")
        df = df.drop(columns=kolom_dibuang)

    return df


def isi_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    # Mengisi kolom missing value dengan ketentuan berikut:
    # Jika kolom numerik maka isi dengan median karena lebih robust 
    # terhadap outlier
    # Jika kolom kategorikal maka isi dengan modus 
    kolom_tidak_ada = [
        "Alley", "BsmtQual", "BsmtCond", "BsmtExposure",
        "BsmtFinType1", "BsmtFinType2", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "Fence", "MiscFeature", "MasVnrType"
    ]

    for kolom in kolom_tidak_ada:
        if kolom in df.columns:
            df[kolom] = df[kolom].fillna("None")

    # Mengisi kolom numerik yang masih ada pakai median kolom tersebut
    kolom_numerik = df.select_dtypes(include=["number"]).columns
    for kolom in kolom_numerik:
        if df[kolom].isnull().any():
            nilai_median = df[kolom].median()
            df[kolom] = df[kolom].fillna(nilai_median)
            logger_data.debug(f"Kolom Numerik '{kolom}' Diisi Median: {nilai_median:.2f}")

    # Mengisi kolom kategorikal yang masih ada pakai modus
    kolom_kategorikal = df.select_dtypes(include=["object"]).columns
    for kolom in kolom_kategorikal:
        if df[kolom].isnull().any():
            nilai_modus = df[kolom].mode()[0]
            df[kolom] = df[kolom].fillna(nilai_modus)
            logger_data.debug(f"Kolom Kategorikal '{kolom}' Diisi Modus: {nilai_modus}")

    sisa_missing = df.isnull().sum().sum()
    logger_data.info(f"Proses Handle Selesai. Sisa Missing Values: {sisa_missing}")

    return df

def buat_fitur_baru(df: pd.DataFrame) -> pd.DataFrame:
    # Proses feature engineering atau membuat fitur baru dari fitur yang
    # sudah ada
    # Menggabungkan luas dari semua lantai jadi satu fitur
    df["total_luas_lantai"] = (
        df.get("TotalBsmtSF", 0) +
        df.get("1stFlrSF", 0)   +
        df.get("2ndFlrSF", 0)
    )

    # Proses menghitung total kamar mandi dengan rumus full bath + 
    # setengah full bath + 1 half bath
    df["total_kamar_mandi"] = (
        df.get("FullBath", 0)      +
        df.get("BsmtFullBath", 0)  +
        0.5 * df.get("HalfBath", 0) +
        0.5 * df.get("BsmtHalfBath", 0)
    )

    # Proses menghitung usia rumus dengan rumus tahun jual - tahun
    # bangun
    if "YrSold" in df.columns and "YearBuilt" in df.columns:
        df["umur_rumah"] = df["YrSold"] - df["YearBuilt"]
        df["umur_rumah"] = df["umur_rumah"].clip(lower=0)

    # Proses menghitung waktu dari terakhir kali renovasi dengan rumus
    # tahun jual - tahun renovasi
    if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
        df["umur_renovasi"] = df["YrSold"] - df["YearRemodAdd"]
        df["umur_renovasi"] = df["umur_renovasi"].clip(lower=0)

    if "GarageArea" in df.columns:
        df["ada_garasi"] = (df["GarageArea"] > 0).astype(int)

    if "PoolArea" in df.columns:
        df["ada_kolam"] = (df["PoolArea"] > 0).astype(int)

    if "TotalBsmtSF" in df.columns:
        df["ada_basement"] = (df["TotalBsmtSF"] > 0).astype(int)

    logger_data.info(f"Feature Engineering Selesai. Total Kolom Sekarang: {df.shape[1]}")

    return df

def encode_kolom_kategorikal(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Mengubah kolom kategorikal (teks) menjadi numerikal dengan label encoding
    # Alasan memakai label encoding karena dataset ini punya banyak kolom
    # kategorikal, kalo pake one-hot encoding nanti malah ngasilin ratusan kolom baru
    # yang tentunya jadi beban memori

    kolom_kategorikal = df.select_dtypes(include=["object"]).columns.tolist()

    # Menyimpan encoder di setiap kolom biar bisa dipake prediksi data baru
    dict_encoder = {}

    for kolom in kolom_kategorikal:
        le = LabelEncoder()
        df[kolom] = le.fit_transform(df[kolom].astype(str))
        dict_encoder[kolom] = le
        logger_data.debug(f"Kolom '{kolom}' di-encode: {len(le.classes_)} kategori unik")

    logger_data.info(f"Label Encoding Selesai Pada {len(kolom_kategorikal)} Kolom Kategorikal")

    return df, dict_encoder

def proses_data_lengkap(df: pd.DataFrame) -> tuple:

    logger_data.info("Memulai Pipline Preprocessing")
    
    # Proses 1: Membersihkan kolom yang missing value
    df = hapus_kolom_banyak_missing(df, ambang_batas=0.45)

    # Proses 2: Mengisi kolom missing values yang masih tersisa
    df = isi_missing_values(df)

    # Proses 3: Memisahkan fitur prediktor (X) dari target (y)
    y = df["SalePrice"].copy()
    X = df.drop(columns=["SalePrice"])

    logger_data.info(f"Fitur prediktor (X): {X.shape[1]} kolom")
    logger_data.info(f"Target (y - SalePrice): {y.shape[0]} baris")

    # Proses 4: Menambahkan fitur baru dari knowledge base
    X = buat_fitur_baru(X)

    # Proses 5: Mengkonversi kolom kategorikal ke numerik
    X, dict_encoder = encode_kolom_kategorikal(X)

    # Proses 6: Memulai transformasi pada target normalisasi distribusi
    y_log = np.log1p(y)
    logger_data.info("Transformasi log1p diterapkan pada SalePrice (target)")

    # Proses 7: Membagi data menjadi train set dan test set
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y_log,
        test_size=UKURAN_TEST,
        random_state=RANDOM_STATE
    )

    logger_data.info(f"Proses Split Data Selesai:")
    logger_data.info(f"Training set : {X_latih.shape[0]} baris")
    logger_data.info(f"Test set     : {X_uji.shape[0]} baris")

    # Menyimpan encoder dan nama kolom buat dipake pas prediksi
    os.makedirs("models", exist_ok=True)
    joblib.dump(dict_encoder, "models/encoders.pkl")
    joblib.dump(X_latih.columns.tolist(), "models/nama_kolom.pkl")
    logger_data.info("Encoder dan Nama Kolom Disimpan ke Folder Models/")

    logger_data.info("Pipline Preprocessing Selesai!")

    return X_latih, X_uji, y_latih, y_uji, dict_encoder
