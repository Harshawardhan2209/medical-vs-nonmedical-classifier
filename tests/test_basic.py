"""Basic tests to verify project setup."""

import sys
from pathlib import Path

# Add src to path for importing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src import __version__


def test_version():
    """Test that version is defined."""
    assert __version__ == "0.1.0"


def test_import_modules():
    """Test that all modules can be imported."""
    import src.extractors
    import src.model
    import src.pipeline
    import src.preprocessing
    import src.utils

    # Basic smoke test - if we get here, imports worked
    assert True
