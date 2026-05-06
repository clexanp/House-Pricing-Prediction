import yaml    
import os     
from typing import Any  

def muat_konfigurasi(path_file: str = None) -> dict:

    if path_file is None:
        direktori_ini = os.path.dirname(os.path.abspath(__file__))
        root_proyek = os.path.dirname(os.path.dirname(direktori_ini))
        path_file = os.path.join(root_proyek, "config", "config.yaml")

    if not os.path.exists(path_file):
        raise FileNotFoundError(
            f"File konfigurasi tidak ditemukan di: {path_file}\n"
            "Pastikan file config/config.yaml sudah tersedia."
        )

    with open(path_file, "r", encoding="utf-8") as berkas:
        konfigurasi = yaml.safe_load(berkas)

    return konfigurasi

def ambil_nilai(konfigurasi: dict, *kunci: str, default: Any = None) -> Any:

    nilai = konfigurasi 

    for k in kunci:
        if isinstance(nilai, dict) and k in nilai:
            nilai = nilai[k]   
        else:
            return default     

    return nilai

KONFIGURASI = muat_konfigurasi()
