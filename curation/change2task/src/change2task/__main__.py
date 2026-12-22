"""Allow python -m change2task without a separate executable on PATH."""

from change2task.cli.app import app

if __name__ == "__main__":
    app()
