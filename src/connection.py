import os
import sys
import warnings
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError


# ---------------------------------------------------------
# Resolve project root (two levels up if inside /src/)
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

warnings.filterwarnings("ignore")

# Fill the following to have mysql connection 
# MYSQL_USER="your-info"
# MYSQL_PASSWORD="your-info"
# MYSQL_HOST="your-info"
# MYSQL_PORT="your-info"
# MYSQL_DB="car_insurance"






# ---------------------------------------------------------
# Load environment variables from project root .env
# ---------------------------------------------------------
def _load_env() -> None:
    """
    Load environment variables from the .env file located
    at the project root.
    """
    env_path = ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        raise FileNotFoundError(f".env file not found at: {env_path}")


# ---------------------------------------------------------
# Build MySQL URL safely
# ---------------------------------------------------------
def _mysql_url() -> str:
    """
    Construct a safe MySQL SQLAlchemy URL using environment variables.
    """
    _load_env()

    user = os.getenv("MYSQL_USER")
    password = os.getenv("MYSQL_PASSWORD")
    host = os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("MYSQL_PORT", "3306")
    database = os.getenv("MYSQL_DB")

    # Validate credentials
    if not all([user, password, database]):
        raise ValueError(
            "MySQL credentials missing. "
            "Ensure MYSQL_USER, MYSQL_PASSWORD, MYSQL_DB exist in your .env file."
        )

    # Encode password safely
    safe_password = quote_plus(password)

    # Return SQLAlchemy URL
    return f"mysql+pymysql://{user}:{safe_password}@{host}:{port}/{database}"


# ---------------------------------------------------------
# Create SQLAlchemy Engine
# ---------------------------------------------------------
def get_db_connection():
    """
    Return a SQLAlchemy engine using the credentials defined in .env.
    """
    try:
        engine = create_engine(_mysql_url(), echo=False)
        return engine
    except SQLAlchemyError as exc:
        raise RuntimeError(
            "Database connection failed. Check your MySQL credentials and server settings."
        ) from exc