import numpy as np
import pandas as pd
import joblib
import os
import time
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

from src.utils.logger import logger_api, logger_sistem
from src.utils.config import KONFIGURASI

aplikasi = FastAPI(
    title       ="API Prediksi Harga Rumah",
    description ="Endpoint ML untuk memprediksi harga rumah menggunakan XGBoost. "
                 "Dataset: House Prices - Advanced Regression Techniques (Kaggle)",
    version     ="1.0.0",
    docs_url    ="/docs",     
    redoc_url   ="/redoc",     
)

model_aktif   = None
dict_encoder  = None
nama_kolom    = None


def muat_artefak_model():

    global model_aktif, dict_encoder, nama_kolom

    path_model   = "models/model_harga_rumah.pkl"
    path_encoder = "models/encoders.pkl"
    path_kolom   = "models/nama_kolom.pkl"

    try:
        logger_api.info("Memuat model dan encoder dari file...")

        model_aktif  = joblib.load(path_model)
        dict_encoder = joblib.load(path_encoder)
        nama_kolom   = joblib.load(path_kolom)

        logger_api.info(f"Model berhasil dimuat: {path_model}")
        logger_api.info(f"Jumlah fitur model: {len(nama_kolom)}")

    except FileNotFoundError as e:
        logger_api.error(f"File model tidak ditemukan: {e}")
        logger_api.error("Jalankan train.py terlebih dahulu sebelum menjalankan API")

muat_artefak_model()

class DataRumah(BaseModel):

    OverallQual: int   = Field(default=5,    ge=1, le=10,
                               description="Kualitas keseluruhan material dan finishing (1-10)")

    GrLivArea: float   = Field(default=1500, gt=0,
                               description="Luas area hunian di atas tanah (sqft)")

    TotalBsmtSF: float = Field(default=800,  ge=0,
                               description="Total luas basement (sqft)")

    GarageArea: float  = Field(default=400,  ge=0,
                               description="Luas garasi (sqft)")

    YearBuilt: int     = Field(default=2000, ge=1800, le=2024,
                               description="Tahun rumah dibangun")

    YrSold: int        = Field(default=2010, ge=2006, le=2010,
                               description="Tahun rumah terjual")

    YearRemodAdd: int  = Field(default=2000, ge=1950, le=2024,
                               description="Tahun renovasi terakhir")

    FirstFlrSF: float  = Field(default=900,  gt=0,
                               description="Luas lantai pertama (sqft)")

    FullBath: int      = Field(default=2,    ge=0, le=4,
                               description="Jumlah kamar mandi penuh")

    BedroomAbvGr: int  = Field(default=3,    ge=0, le=10,
                               description="Jumlah kamar tidur di atas tanah")

    OverallCond: int   = Field(default=5,    ge=1, le=10,
                               description="Kondisi keseluruhan bangunan (1-10)")

    GarageCars: int    = Field(default=2,    ge=0, le=5,
                               description="Kapasitas garasi (jumlah mobil)")

    class Config:
        
        json_schema_extra = {
            "example": {
                "OverallQual"  : 7,
                "GrLivArea"    : 1710,
                "TotalBsmtSF"  : 856,
                "GarageArea"   : 730,
                "YearBuilt"    : 2003,
                "YrSold"       : 2008,
                "YearRemodAdd" : 2003,
                "FirstFlrSF"   : 856,
                "FullBath"     : 2,
                "BedroomAbvGr" : 3,
                "OverallCond"  : 8,
                "GarageCars"   : 2,
            }
        }


class HasilPrediksi(BaseModel):
    
    status              : str     
    harga_prediksi_usd  : float  
    harga_prediksi_idr  : float   
    waktu_prediksi_ms   : float  
    timestamp           : str    

@aplikasi.get("/", tags=["Health Check"])
async def root():
    logger_api.info("Health check request diterima")
    logger_sistem.info("GET / — API aktif dan berjalan")

    return {
        "status"     : "aktif",
        "pesan"      : "API Prediksi Harga Rumah berjalan dengan normal",
        "versi"      : "1.0.0",
        "model_siap" : model_aktif is not None,
        "timestamp"  : datetime.now().isoformat(),
    }


@aplikasi.get("/info", tags=["Model Info"])
async def info_model():

    if model_aktif is None:
        raise HTTPException(
            status_code=503,
            detail="Model belum dimuat. Jalankan train.py terlebih dahulu."
        )

    logger_api.info("Request info model diterima")

    return {
        "nama_model"    : KONFIGURASI["model"]["nama"],
        "jumlah_fitur"  : len(nama_kolom) if nama_kolom else "tidak diketahui",
        "n_estimators"  : KONFIGURASI["model"]["n_estimators"],
        "learning_rate" : KONFIGURASI["model"]["learning_rate"],
        "status_model"  : "aktif",
        "timestamp"     : datetime.now().isoformat(),
    }


@aplikasi.post("/prediksi", response_model=HasilPrediksi, tags=["Prediksi"])
async def prediksi_harga(data: DataRumah):

    waktu_mulai = time.time()

    logger_api.info(f"Request prediksi diterima | OverallQual={data.OverallQual} | "
                    f"GrLivArea={data.GrLivArea} sqft | YearBuilt={data.YearBuilt}")

    if model_aktif is None:
        logger_api.error("Prediksi gagal: model belum dimuat")
        raise HTTPException(
            status_code=503,
            detail="Model belum siap. Hubungi administrator."
        )

    try:
        data_input = {
            "OverallQual"  : data.OverallQual,
            "GrLivArea"    : data.GrLivArea,
            "TotalBsmtSF"  : data.TotalBsmtSF,
            "GarageArea"   : data.GarageArea,
            "YearBuilt"    : data.YearBuilt,
            "YrSold"       : data.YrSold,
            "YearRemodAdd" : data.YearRemodAdd,
            "1stFlrSF"     : data.FirstFlrSF,
            "FullBath"     : data.FullBath,
            "BedroomAbvGr" : data.BedroomAbvGr,
            "OverallCond"  : data.OverallCond,
            "GarageCars"   : data.GarageCars,
            "2ndFlrSF"         : 0,
            "BsmtFullBath"     : 0,
            "HalfBath"         : 0,
            "BsmtHalfBath"     : 0,
            "PoolArea"         : 0,
        }

        df_input = pd.DataFrame([data_input])

        df_input["total_luas_lantai"] = (
            df_input.get("TotalBsmtSF", 0) +
            df_input.get("1stFlrSF", 0)    +
            df_input.get("2ndFlrSF", 0)
        )
        df_input["total_kamar_mandi"] = (
            df_input.get("FullBath", 0)      +
            df_input.get("BsmtFullBath", 0)  +
            0.5 * df_input.get("HalfBath", 0) +
            0.5 * df_input.get("BsmtHalfBath", 0)
        )
        df_input["umur_rumah"]    = df_input["YrSold"] - df_input["YearBuilt"]
        df_input["umur_renovasi"] = df_input["YrSold"] - df_input["YearRemodAdd"]
        df_input["ada_garasi"]    = (df_input["GarageArea"] > 0).astype(int)
        df_input["ada_kolam"]     = (df_input["PoolArea"] > 0).astype(int)
        df_input["ada_basement"]  = (df_input["TotalBsmtSF"] > 0).astype(int)

        if nama_kolom:
            for kolom in nama_kolom:
                if kolom not in df_input.columns:
                    df_input[kolom] = 0
            df_input = df_input[nama_kolom]

        hasil_log = model_aktif.predict(df_input)

        harga_usd = float(np.expm1(hasil_log[0]))

        kurs_idr  = 16000
        harga_idr = harga_usd * kurs_idr

        waktu_ms = (time.time() - waktu_mulai) * 1000

        logger_api.info(f"Prediksi berhasil | Harga: ${harga_usd:,.0f} | "
                        f"Waktu: {waktu_ms:.1f}ms")
        logger_sistem.info(f"Prediksi sukses | latency={waktu_ms:.1f}ms | "
                           f"harga_usd={harga_usd:.0f}")

        return HasilPrediksi(
            status              ="sukses",
            harga_prediksi_usd  =round(harga_usd, 2),
            harga_prediksi_idr  =round(harga_idr, 2),
            waktu_prediksi_ms   =round(waktu_ms, 2),
            timestamp           =datetime.now().isoformat(),
        )

    except Exception as e:
        logger_api.error(f"Error saat prediksi: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Terjadi kesalahan saat prediksi: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn

    cfg_api = KONFIGURASI["api"]

    logger_api.info(f"Menjalankan FastAPI di {cfg_api['host']}:{cfg_api['port']}")

    uvicorn.run(
        "main:aplikasi",
        host    =cfg_api["host"],
        port    =cfg_api["port"],
        reload  =True,     
        workers =cfg_api["workers"],
    )
