from pathlib import Path

from langchain_core.tools import tool

WORKSPACE = Path(__file__).parent.parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


def _safe_path(filename: str) -> Path:
    resolved = (WORKSPACE / filename).resolve()
    if not str(resolved).startswith(str(WORKSPACE.resolve())):
        raise ValueError("Path traversal blocked — must stay within workspace/")
    return resolved


@tool
def read_file(filename: str) -> str:
    """Read a file from the workspace directory. Returns the file contents."""
    try:
        path = _safe_path(filename)
        if not path.exists():
            return f"File not found: {filename}"
        return path.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(filename: str, content: str) -> str:
    """Write content to a file in the workspace directory. Creates parent directories if needed."""
    try:
        path = _safe_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Written {len(content)} chars to {filename}"
    except Exception as e:
        return f"Error writing file: {e}"


@tool
def list_directory(path: str = ".") -> str:
    """List files and directories in the workspace. Use '.' for root workspace."""
    try:
        target = _safe_path(path)
        if not target.exists():
            return f"Directory not found: {path}"
        entries = sorted(target.iterdir())
        lines = []
        for e in entries:
            prefix = "📁" if e.is_dir() else "📄"
            size = e.stat().st_size if e.is_file() else ""
            lines.append(f"  {prefix} {e.name}" + (f" ({size} bytes)" if size else ""))
        return "\n".join(lines) or "[Empty directory]"
    except Exception as e:
        return f"Error listing directory: {e}"
