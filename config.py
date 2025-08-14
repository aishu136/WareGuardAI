import os

# Paths
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_IMAGES_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_IMAGES_DIR = os.path.join(DATA_DIR, "processed")
VECTOR_DB_DIR = os.path.join(DATA_DIR, "vectors")
os.makedirs(RAW_IMAGES_DIR, exist_ok=True)
os.makedirs(PROCESSED_IMAGES_DIR, exist_ok=True)
os.makedirs(VECTOR_DB_DIR, exist_ok=True)

# Models
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")

# LLM Providers
DEFAULT_PROVIDER = os.getenv("MODEL_PROVIDER", "huggingface")  # "huggingface" | "bedrock"
HF_TEXT_GEN_MODEL = os.getenv("HF_TEXT_GEN_MODEL", "distilgpt2")  # light & easy
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0")  # example

# Kaggle
KAGGLE_DATASET_DEFAULT = os.getenv("KAGGLE_DATASET_DEFAULT", "msambare/amazon-product-dataset")
KAGGLE_DOWNLOAD_DIR = RAW_IMAGES_DIR  # put images or image-like files here

# Misc
MAX_RETURN_RESULTS = 5
