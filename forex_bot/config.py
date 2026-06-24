"""Încărcare și validare configurație din config.yaml și variabile de mediu."""
import os
import yaml
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).parent.parent


def load_config(path: str = None) -> dict:
    cfg_path = Path(path) if path else _ROOT / "config.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Suprascrie cu variabile de mediu dacă există
    cfg["trading"]["mode"] = os.getenv("BOT_MODE", cfg["trading"]["mode"])
    cfg["trading"]["initial_balance"] = float(
        os.getenv("INITIAL_BALANCE", cfg["trading"]["initial_balance"])
    )
    # Chei API broker (opționale pentru live trading)
    cfg["broker"] = {
        "api_key": os.getenv("BROKER_API_KEY", ""),
        "api_secret": os.getenv("BROKER_API_SECRET", ""),
        "account_id": os.getenv("BROKER_ACCOUNT_ID", ""),
    }
    return cfg


def setup_logging(cfg: dict) -> logging.Logger:
    log_cfg = cfg.get("logging", {})
    log_level = getattr(logging, log_cfg.get("level", "INFO"))
    log_file = _ROOT / log_cfg.get("file", "logs/forex_bot.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    from logging.handlers import RotatingFileHandler
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(log_level)

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    root.addHandler(ch)

    # File handler cu rotație
    fh = RotatingFileHandler(
        log_file,
        maxBytes=log_cfg.get("max_bytes", 5_242_880),
        backupCount=log_cfg.get("backup_count", 3),
    )
    fh.setFormatter(formatter)
    root.addHandler(fh)

    return logging.getLogger("forex_bot")
