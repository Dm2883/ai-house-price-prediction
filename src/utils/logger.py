import logging
import sys


def get_logger(name=__name__):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    return logger
