"""Pytest configuration and fixtures"""
import pytest
from pathlib import Path

@pytest.fixture
def project_root():
    """Return project root directory"""
    return Path(__file__).parent.parent

@pytest.fixture
def manifest_path(project_root):
    """Return manifest.json path"""
    return project_root / "course_manifest" / "manifest.json"
