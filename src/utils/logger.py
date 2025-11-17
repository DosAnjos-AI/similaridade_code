import logging
import os
from pathlib import Path
from typing import Optional


def configurar_logger(
    nome: str = "classificador",
    nivel: str = "INFO",
    arquivo_log: Optional[str] = None
) -> logging.Logger:
    """
    Configura e retorna um logger para o sistema.

    Args:
        nome: Nome do logger
        nivel: Nível de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        arquivo_log: Caminho opcional para salvar logs em arquivo

    Returns:
        Logger configurado
    """
    logger = logging.getLogger(nome)
    logger.setLevel(getattr(logging, nivel.upper()))

    # Remove handlers existentes para evitar duplicação
    logger.handlers.clear()

    # Formato padrão
    formato = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Handler para console
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formato)
    logger.addHandler(console_handler)

    # Handler para arquivo (se especificado)
    if arquivo_log:
        # Garante que o diretório existe
        Path(arquivo_log).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(arquivo_log, encoding='utf-8')
        file_handler.setFormatter(formato)
        logger.addHandler(file_handler)

    return logger
