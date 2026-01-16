"""Test manifest structure"""
import json

def test_manifest_exists(manifest_path):
    """Test that manifest file exists"""
    assert manifest_path.exists()

def test_manifest_structure(manifest_path):
    """Test manifest has required fields"""
    with open(manifest_path) as f:
        manifest = json.load(f)

    assert "course_title" in manifest
    assert "pages" in manifest
    assert "modules" in manifest
    assert len(manifest["modules"]) == 7  # 7-day course
