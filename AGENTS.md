# AGENTS.md — Reglas de Trabajo y Roles en `rag-normativo-32069`

> Estándar operativo `jll-factory` para el proyecto **Asistente Normativo RAG — Reglamento de la Ley N.° 32069** (`rag-normativo-32069`).

---

## 1. Flujo Git y Ramas

- **`develop`** es la rama principal de integración. Todo cambio entra mediante rama por *issue* o *work order* (`feat/<id>-<slug>`, `fix/<id>-<slug>`, `chore/<id>-<slug>`, `docs/<id>-<slug>`) y **Pull Request** hacia `develop`.
- **`main`** solo se actualiza al cerrar incrementos o hitos estables mediante PR desde `develop` y su respectivo *tag* / *Release*.
- **Commits:** formato **Conventional Commits** (`feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`, `ci:`).

---

## 2. Reglas de Seguridad Obligatorias

- **Cero secretos en el repositorio:** prohibido versionar `.env`, API keys, *wallets* o credenciales de Oracle OCI (`.p12`, `.sso`, `.pem`, `.key`), tokens o configuraciones privadas. Usar únicamente plantillas `.env.example`.
- **Cero datos sensibles o de clientes:** prohibido subir comprobantes reales sin anonimizar, contratos privados o documentos productivos.
- **Portabilidad:** prohibido introducir rutas absolutas ligadas a máquinas locales (ej. `/mnt/d/...`, `C:\Users\...`). Toda ruta de datos, índices o configuración debe resolverse con `Path(__file__).resolve()` y variables de entorno configurables.
- **Identidad del proyecto:** mantener únicamente la marca `rag-normativo-32069` (sin referencias a marcas externas o clientes).

---

## 3. Verificaciones y Pruebas Obligatorias

Antes de abrir o actualizar un Pull Request hacia `develop`, todo cambio debe pasar localmente y en CI:

- **Linting Python (`ruff`):**
  ```bash
  ruff check core/rag/config.py app/backend tests
  ```
- **Pruebas unitarias (`pytest`):**
  ```bash
  pytest tests -q
  ```
- **Build Frontend (`app/frontend`):**
  ```bash
  cd app/frontend && npm ci && npm run build
  ```

---

## 4. Roles de Agentes (`jll-factory`)

| Rol | Skill | Responsabilidad principal |
| :--- | :--- | :--- |
| **Líder** | `flujo-lider` | Planifica *work orders*, gestiona issues/PRs y coordina integración hacia `develop`/`main`. |
| **Implementador** | `flujo-implementador` | Ejecuta una sola WO en su rama, corre verificaciones locales y abre PR con auto-revisión obligatoria. **Nunca hace merge.** |
| **Auditor** | `flujo-auditor` | Revisa el PR de forma independiente (solo lectura) criterio por criterio, clasifica hallazgos (`B`/`D`/`E`) y emite veredicto sobre el SHA. |
