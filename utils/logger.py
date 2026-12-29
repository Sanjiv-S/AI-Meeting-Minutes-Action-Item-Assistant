import logging 

from logging.handlers import RotatingFileHandler
from config import LOG_DIR

LOG_DIR.mkdir(parents=True,exist_ok=True)
LOG_FILE = LOG_DIR / "application.log"

formatter=logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

file_handler= RotatingFileHandler(
    LOG_FILE,
    maxBytes=5 * 1024 * 1024,
    backupCount=3,
    encoding="utf-8"
)

file_handler.setFormatter(formatter)

# Console handler
console_handler = logging.StreamHandler()

console_handler.setFormatter(formatter)


def get_logger(name):

    logger = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    if not logger.handlers:

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    logger.propagate = False

    return logger