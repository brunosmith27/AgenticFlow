import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.tools import tool

VENV_PYTHON = str(Path(__file__).parent.parent / ".venv" / "bin" / "python3")


@tool
def run_python_code(code: str) -> str:
    """Execute Python code in a sandboxed subprocess. Returns stdout/stderr output.
    Use this to run calculations, data analysis, or test code snippets.
    Has numpy, scipy, and standard library available. 30-second timeout."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        tmp_path = Path(f.name)

    python_bin = VENV_PYTHON if Path(VENV_PYTHON).exists() else sys.executable

    try:
        result = subprocess.run(
            [python_bin, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=tempfile.gettempdir(),
        )
        output = ""
        if result.stdout:
            output += f"STDOUT:\n{result.stdout}"
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
        return output.strip() or "[No output]"
    except subprocess.TimeoutExpired:
        return "ERROR: Code execution timed out (30s limit)"
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        tmp_path.unlink(missing_ok=True)


@tool
def run_shell_command(command: str) -> str:
    """Execute a shell command and return its output.
    Only use for safe, read-only operations like listing files, checking versions, etc.
    Has a 15-second timeout."""
    blocked = ["rm -rf", "sudo", "mkfs", "dd if=", "> /dev/", "chmod 777"]
    for b in blocked:
        if b in command:
            return f"BLOCKED: Command contains forbidden pattern '{b}'"

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR: {result.stderr}"
        return output.strip() or "[No output]"
    except subprocess.TimeoutExpired:
        return "ERROR: Command timed out (15s limit)"
    except Exception as e:
        return f"ERROR: {e}"
