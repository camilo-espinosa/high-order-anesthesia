"""Format paths for notebook messages without exposing machine-specific directories."""

from pathlib import Path


def relative_path(value):
    """Show a project-relative path, or the filename for paths outside the project."""
    if isinstance(value, (list, tuple)):
        return [relative_path(item) for item in value]
    path = Path(value)
    if not path.is_absolute():
        return str(path)
    root = Path(__file__).resolve().parents[2]
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.name
