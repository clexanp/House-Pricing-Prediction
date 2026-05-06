import logging        
import os             
from datetime import datetime  

def buat_logger(nama_modul: str, level: str = "INFO") -> logging.Logger:

    folder_log = "logs"
    os.makedirs(folder_log, exist_ok=True)

    tanggal_hari_ini = datetime.now().strftime("%Y-%m-%d")
    nama_file_log = os.path.join(folder_log, f"pipeline_{tanggal_hari_ini}.log")

    format_log = "[%(asctime)s] %(levelname)-8s | %(name)-20s | %(message)s"
    formatter = logging.Formatter(format_log, datefmt="%Y-%m-%d %H:%M:%S")

    logger = logging.getLogger(nama_modul)

    level_angka = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(level_angka)

    if not logger.handlers:

        handler_console = logging.StreamHandler()
        handler_console.setFormatter(formatter)
        logger.addHandler(handler_console)

        handler_file = logging.FileHandler(nama_file_log, encoding="utf-8")
        handler_file.setFormatter(formatter)
        logger.addHandler(handler_file)

    return logger

logger_data = buat_logger("data_pipeline")

logger_training = buat_logger("model_training")

logger_api = buat_logger("api_request")

logger_sistem = buat_logger("sistem_monitor")
