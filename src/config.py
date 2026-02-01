"""
Q-Sense Configuration
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

# Ensure directories exist
UPLOADS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Database
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR}/qsense.db")

# Model configuration
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR))
BASE_MODEL_NAME = "distilbert-base-uncased"
COLUMN_MAPPER_MODEL_NAME = "qsense-column-mapper"
ONNX_MODEL_NAME = "qsense-column-mapper.onnx"

# Model parameters
MAX_SEQUENCE_LENGTH = 32
BATCH_SIZE = 32
CONFIDENCE_THRESHOLD = 0.8

# Target columns for extraction
TARGET_COLUMNS = [
	"nom_produit",
	"description",
	"prix_vente",
	"prix_achat",
	"marge",
	"stock_minimum",
	"rayon"
]

# API configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")

# Training configuration
TRAINING_CONFIG = {
	"epochs": 5,
	"batch_size": 32,
	"learning_rate": 2e-5,
	"warmup_steps": 100,
	"weight_decay": 0.01,
	"max_grad_norm": 1.0,
}
