"""
Logging Configuration

Provides structured logging configuration with optional JSON output.
"""

import sys

import structlog
from loguru import logger as loguru_logger

from app.config import settings


def configure_logging():
    """
    Configure logging based on settings.

    Returns structured logger if ENABLE_STRUCTURED_LOGGING is True,
    otherwise returns standard loguru logger.
    """
    if settings.ENABLE_STRUCTURED_LOGGING:
        # Configure structlog for structured JSON logging
        structlog.configure(
            processors=[
                structlog.stdlib.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.dev.set_exc_info,
                structlog.processors.JSONRenderer(),
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )

        # Create structlog logger
        struct_logger = structlog.get_logger()
        return struct_logger
    else:
        # Use loguru with standard configuration
        loguru_logger.remove()
        
        # Console output
        loguru_logger.add(
            sys.stderr,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level=settings.LOG_LEVEL,
        )
        
        # File output
        from pathlib import Path
        log_file = Path(settings.DATA_DIR) / "app.log"
        loguru_logger.add(
            str(log_file),
            rotation="10 MB",
            retention="10 days",
            level=settings.LOG_LEVEL,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        )
        
        return loguru_logger


# Create logger instance
logger = configure_logging()
