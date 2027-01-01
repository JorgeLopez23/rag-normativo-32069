import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BACKEND_FILES = [
    REPO_ROOT / "app" / "backend" / "main.py",
    REPO_ROOT / "app" / "backend" / "rag_engine.py",
    REPO_ROOT / "app" / "backend" / "graph.py",
    REPO_ROOT / "app" / "backend" / "ingesta_portal.py",
]

FORBIDDEN_PATTERNS = [
    re.compile(r"moonlabs", re.IGNORECASE),
    re.compile(r"moonlabsai", re.IGNORECASE),
    re.compile(r"neora", re.IGNORECASE),
    re.compile(r"/mnt/d/PROYECTOS/RAG", re.IGNORECASE),
]

EXCLUDED_PARTS = {".git", "node_modules", ".venv", "__pycache__", "dist"}


def test_backend_python_syntax_valid():
    for path in BACKEND_FILES:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))


def test_core_python_syntax_valid():
    for path in (REPO_ROOT / "core" / "rag").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))


def test_no_forbidden_brands_or_hardcoded_paths():
    violations = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_PARTS for part in path.parts):
            continue
        # Evitar que este mismo test se dispare por las definiciones de patrones.
        if path.resolve() == Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(text):
                violations.append(f"{path.relative_to(REPO_ROOT)} -> {pat.pattern}")

    assert not violations, f"Se encontraron referencias prohibidas: {violations}"
