"""Prueba rápida de conexión a la Oracle Autonomous Database.

Uso:
    v/bin/python test_connection.py
"""

import sys

from db import DB_DSN, DB_USER, connection


def main() -> int:
    print(f"Conectando como {DB_USER} usando DSN '{DB_DSN}' ...")
    try:
        with connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "select banner_full from v$version where rownum = 1"
                )
                version = cur.fetchone()[0]
                cur.execute(
                    "select sys_context('userenv', 'service_name'), "
                    "sys_context('userenv', 'current_schema') from dual"
                )
                service, schema = cur.fetchone()
        print("✅ Conexión exitosa")
        print(f"   Versión : {version}")
        print(f"   Servicio: {service}")
        print(f"   Esquema : {schema}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"❌ Error de conexión: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
