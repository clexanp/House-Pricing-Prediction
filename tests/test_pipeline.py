import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_preprocessor import (
    hapus_kolom_banyak_missing,
    isi_missing_values,
    buat_fitur_baru,
    encode_kolom_kategorikal
)
from src.models.trainer import hitung_metrik

@pytest.fixture
def df_dummy():

    np.random.seed(42) 

    jumlah_baris = 50

    data = {
        "SalePrice"     : np.random.randint(100000, 500000, jumlah_baris).astype(float),
        "OverallQual"   : np.random.randint(1, 11, jumlah_baris),
        "GrLivArea"     : np.random.randint(500, 3000, jumlah_baris).astype(float),
        "TotalBsmtSF"   : np.random.randint(0, 2000, jumlah_baris).astype(float),
        "GarageArea"    : np.random.randint(0, 800, jumlah_baris).astype(float),
        "YearBuilt"     : np.random.randint(1950, 2010, jumlah_baris),
        "YrSold"        : np.random.randint(2006, 2011, jumlah_baris),
        "YearRemodAdd"  : np.random.randint(1950, 2010, jumlah_baris),
        "1stFlrSF"      : np.random.randint(300, 2000, jumlah_baris).astype(float),
        "2ndFlrSF"      : np.random.randint(0, 1000, jumlah_baris).astype(float),
        "FullBath"      : np.random.randint(0, 4, jumlah_baris),
        "HalfBath"      : np.random.randint(0, 2, jumlah_baris),
        "BsmtFullBath"  : np.random.randint(0, 2, jumlah_baris),
        "BsmtHalfBath"  : np.random.randint(0, 2, jumlah_baris),
        "BedroomAbvGr"  : np.random.randint(1, 6, jumlah_baris),
        "PoolArea"      : np.random.choice([0, 0, 0, 512], jumlah_baris),
        "Neighborhood"  : np.random.choice(["NAmes", "CollgCr", "OldTown"], jumlah_baris),
        "HouseStyle"    : np.random.choice(["1Story", "2Story", "1.5Fin"], jumlah_baris),
        "Exterior1st"   : np.random.choice(["VinylSd", "HdBoard", "MetalSd"], jumlah_baris),
    }

    return pd.DataFrame(data)

@pytest.fixture
def df_dengan_missing(df_dummy):
    df = df_dummy.copy()

    np.random.seed(0)
    for kolom in ["GarageArea", "TotalBsmtSF", "Neighborhood"]:
        indeks_random = np.random.choice(df.index, size=10, replace=False)
        df.loc[indeks_random, kolom] = np.nan

    df["KolomBanyakMissing"] = np.nan
    df.loc[:5, "KolomBanyakMissing"] = "Ada"

    return df

class TestHapusKolomMissing:

    def test_kolom_banyak_missing_terhapus(self, df_dengan_missing):
        hasil = hapus_kolom_banyak_missing(df_dengan_missing, ambang_batas=0.45)
        assert "KolomBanyakMissing" not in hasil.columns, \
            "Kolom dengan >45% missing seharusnya dihapus"

    def test_kolom_normal_tidak_terhapus(self, df_dengan_missing):
        kolom_sebelum = len(df_dengan_missing.columns)
        hasil = hapus_kolom_banyak_missing(df_dengan_missing, ambang_batas=0.45)
        assert len(hasil.columns) >= kolom_sebelum - 1

    def test_output_adalah_dataframe(self, df_dengan_missing):
        hasil = hapus_kolom_banyak_missing(df_dengan_missing)
        assert isinstance(hasil, pd.DataFrame)

class TestIsiMissingValues:

    def test_tidak_ada_missing_setelah_imputation(self, df_dengan_missing):
        df_bersih = hapus_kolom_banyak_missing(df_dengan_missing, ambang_batas=0.45)
        hasil = isi_missing_values(df_bersih)
        jumlah_missing = hasil.isnull().sum().sum()
        assert jumlah_missing == 0, \
            f"Masih Ada {jumlah_missing} Missing Values Setelah Imputation"

    def test_jumlah_baris_tidak_berubah(self, df_dengan_missing):
        df_bersih = hapus_kolom_banyak_missing(df_dengan_missing, ambang_batas=0.45)
        hasil = isi_missing_values(df_bersih)
        assert len(hasil) == len(df_bersih)

class TestBuatFiturBaru:

    def test_fitur_baru_terbentuk(self, df_dummy):
        X = df_dummy.drop(columns=["SalePrice"])
        hasil = buat_fitur_baru(X)
        fitur_diharapkan = [
            "total_luas_lantai",
            "total_kamar_mandi",
            "umur_rumah",
            "umur_renovasi",
            "ada_garasi",
            "ada_kolam",
            "ada_basement",
        ]
        for fitur in fitur_diharapkan:
            assert fitur in hasil.columns, f"Fitur '{fitur}' tidak ditemukan"

    def test_umur_rumah_tidak_negatif(self, df_dummy):
        X = df_dummy.drop(columns=["SalePrice"])
        hasil = buat_fitur_baru(X)
        assert (hasil["umur_rumah"] >= 0).all(), \
            "Ditemukan umur_rumah bernilai negatif"

    def test_fitur_biner_hanya_nol_atau_satu(self, df_dummy):
        X = df_dummy.drop(columns=["SalePrice"])
        hasil = buat_fitur_baru(X)
        for kolom_biner in ["ada_garasi", "ada_kolam", "ada_basement"]:
            nilai_unik = set(hasil[kolom_biner].unique())
            assert nilai_unik.issubset({0, 1}), \
                f"Kolom '{kolom_biner}' berisi nilai selain 0 dan 1: {nilai_unik}"

class TestEncodeKolom:

    def test_tidak_ada_kolom_object_setelah_encode(self, df_dummy):
        X = df_dummy.drop(columns=["SalePrice"])
        X_bersih = isi_missing_values(X.copy())
        X_encoded, _ = encode_kolom_kategorikal(X_bersih)
        kolom_object = X_encoded.select_dtypes(include=["object"]).columns.tolist()
        assert len(kolom_object) == 0, \
            f"Masih ada kolom kategorikal yang belum di-encode: {kolom_object}"

    def test_encoder_tersimpan_dalam_dict(self, df_dummy):
        X = df_dummy.drop(columns=["SalePrice"])
        X_bersih = isi_missing_values(X.copy())
        _, dict_encoder = encode_kolom_kategorikal(X_bersih)
        assert isinstance(dict_encoder, dict)
        assert len(dict_encoder) > 0, "Dict encoder kosong"

class TestHitungMetrik:

    def test_r2_sempurna_jika_prediksi_sama(self):
        y_aktual   = np.log1p(np.array([200000, 300000, 150000, 400000], dtype=float))
        y_prediksi = y_aktual.copy()  
        metrik = hitung_metrik(y_aktual, y_prediksi, dalam_log_space=True)
        assert metrik["r2"] > 0.999, f"R2 untuk prediksi sempurna seharusnya ~1.0, dapat: {metrik['r2']}"

    def test_rmse_nol_jika_prediksi_sempurna(self):
        y = np.log1p(np.array([100000, 250000, 175000], dtype=float))
        metrik = hitung_metrik(y, y.copy(), dalam_log_space=True)
        assert metrik["rmse"] < 1e-6, "RMSE harus mendekati 0 untuk prediksi sempurna"

    def test_metrik_berisi_semua_key(self):
        y = np.log1p(np.array([200000, 300000], dtype=float))
        metrik = hitung_metrik(y, y * 0.9, dalam_log_space=True)
        assert "rmse" in metrik
        assert "mae"  in metrik
        assert "r2"   in metrik
