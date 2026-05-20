import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "wind-turbine-fault-detection-2024")
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'windturbine.db')}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    MODELS_DIR = os.path.join(BASE_DIR, "models")
    DATA_DIR = os.path.join(BASE_DIR, "data")

    CHARACTERISTIC_FREQS = {
        "IMS": {
            "sampling_rate": 20000,
            "BPFI": 290.86,
            "BPFO": 231.54,
            "BSF": 137.06,
        },
        "PRONOSTIA": {
            "sampling_rate": 25600,
            "BPFI": 221.6,
            "BPFO": 168.3,
            "BSF": 107.7,
        },
    }
