"""Conexión a Oracle Autonomous Database (ADB) mediante wallet mTLS.

Usa python-oracledb en modo *thin* (no requiere Oracle Instant Client).
Las credenciales se leen desde variables de entorno (.env).

Variables de entorno esperadas (ver .env.example):
    DB_USER            Usuario de la base de datos (por defecto: ADMIN)
    DB_PASSWORD        Contraseña del usuario de la BD
    DB_DSN             Alias TNS a usar (rag_low | rag_medium | rag_high | rag_tp | rag_tpurgent)
    WALLET_PASSWORD    Contraseña del wallet (la que definiste al descargarlo desde OCI)
    WALLET_DIR         Ruta a la carpeta del wallet (por defecto: ./wallet)
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import oracledb
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
WALLET_DIR = Path(os.getenv("WALLET_DIR", BASE_DIR / "wallet")).resolve()

DB_USER = os.getenv("DB_USER", "ADMIN")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_DSN = os.getenv("DB_DSN", "rag_low")
WALLET_PASSWORD = os.getenv("WALLET_PASSWORD")


def _check_config() -> None:
    """Valida que existan el wallet y las credenciales mínimas."""
    if not WALLET_DIR.is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta del wallet: {WALLET_DIR}")
    if not (WALLET_DIR / "tnsnames.ora").is_file():
        raise FileNotFoundError(f"Falta tnsnames.ora dentro de {WALLET_DIR}")
    if not DB_PASSWORD:
        raise ValueError("Falta DB_PASSWORD en el entorno (.env)")
    if not WALLET_PASSWORD:
        raise ValueError("Falta WALLET_PASSWORD en el entorno (.env)")


def get_connection() -> oracledb.Connection:
    """Devuelve una conexión nueva a la ADB. Recuerda cerrarla (o usa connection())."""
    _check_config()
    return oracledb.connect(
        user=DB_USER,
        password=DB_PASSWORD,
        dsn=DB_DSN,
        config_dir=str(WALLET_DIR),
        wallet_location=str(WALLET_DIR),
        wallet_password=WALLET_PASSWORD,
    )


@contextmanager
def connection():
    """Context manager: abre y cierra la conexión automáticamente.

    Ejemplo:
        with connection() as conn:
            with conn.cursor() as cur:
                cur.execute("select 1 from dual")
                print(cur.fetchone())
    """
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def get_pool(min_sessions: int = 1, max_sessions: int = 4, increment: int = 1) -> oracledb.ConnectionPool:
    """Crea un pool de conexiones (recomendado para apps con concurrencia)."""
    _check_config()
    return oracledb.create_pool(
        user=DB_USER,
        password=DB_PASSWORD,
        dsn=DB_DSN,
        config_dir=str(WALLET_DIR),
        wallet_location=str(WALLET_DIR),
        wallet_password=WALLET_PASSWORD,
        min=min_sessions,
        max=max_sessions,
        increment=increment,
    )
