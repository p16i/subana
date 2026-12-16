import importlib.metadata

try:
    __version__ = importlib.metadata.version(__name__)
except importlib.metadata.PackageNotFoundError:
    # running from a source checkout that isn't installed, e.g., in the container with PYTHONPATH=.
    __version__ = "unknown"
