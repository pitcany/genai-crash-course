#!/usr/bin/env python3
"""
Generate lesson folders and content from manifest.json

This script reads course_manifest/manifest.json and generates:
- Lesson directories under lessons/
- README.md files with lesson content
- exercises.md files
- Placeholder Python files for labs

Usage:
    python scripts/generate_from_manifest.py
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_manifest() -> Dict[str, Any]:
    """Load course manifest"""
    manifest_path = PROJECT_ROOT / "course_manifest" / "manifest.json"
    if not manifest_path.exists():
        print(f"✗ Manifest not found: {manifest_path}")
        print("Run 'make sync-notion' first to create the manifest")
        sys.exit(1)

    with open(manifest_path) as f:
        return json.load(f)


def create_lesson_directory(lesson: Dict[str, Any]):
    """Create a lesson directory with README and exercises"""
    slug = lesson["slug"]
    lesson_dir = PROJECT_ROOT / "lessons" / slug

    # Create directory
    lesson_dir.mkdir(parents=True, exist_ok=True)

    # Generate README.md
    readme_content = generate_readme(lesson)
    readme_path = lesson_dir / "README.md"
    readme_path.write_text(readme_content)

    # Generate exercises.md
    exercises_content = generate_exercises(lesson)
    exercises_path = lesson_dir / "exercises.md"
    exercises_path.write_text(exercises_content)

    # Create __init__.py
    init_path = lesson_dir / "__init__.py"
    init_path.write_text('"""' + lesson["title"] + '"""\n')

    print(f"✓ Created {slug}/")


def generate_readme(lesson: Dict[str, Any]) -> str:
    """Generate README.md content for a lesson"""
    title = lesson["title"]
    objectives = lesson.get("learning_objectives", [])
    sections = lesson.get("sections", [])

    content = f"# {title}\n\n"

    # Add Notion URL
    notion_url = lesson.get("notion_url", "")
    if notion_url:
        content += f"> **Notion Source:** [{title}]({notion_url})\n\n"

    # Learning objectives
    if objectives:
        content += "## 🎯 Learning Objectives\n\n"
        content += "By the end of this lesson, you will:\n\n"
        for obj in objectives:
            content += f"- {obj}\n"
        content += "\n"

    # Sections overview
    if sections:
        content += "## 📚 Content Overview\n\n"
        content += "This lesson covers:\n\n"
        for section in sections:
            content += f"- {section}\n"
        content += "\n"

    # Placeholder for detailed content
    content += "## 🧠 Core Concepts\n\n"
    content += "> **Note:** This section will be populated from Notion content.\n"
    content += "> For now, refer to the Notion page linked above.\n\n"

    # Labs section
    if lesson.get("has_code"):
        content += "## 🧑‍💻 Hands-On Labs\n\n"
        content += "This lesson includes practical coding exercises. See:\n\n"
        content += f"- `lab_*.py` files in this directory\n"
        content += f"- [exercises.md](./exercises.md) for practice problems\n\n"

    # Resources
    content += "## 📚 Additional Resources\n\n"
    content += "- [Course Overview](../../README.md)\n"
    content += f"- [Notion Page]({notion_url})\n"
    content += "- [Exercises](./exercises.md)\n\n"

    # Next steps
    content += "## ⏭️ Next Steps\n\n"
    content += "1. Read through the core concepts\n"
    content += "2. Complete the hands-on labs\n"
    content += "3. Try the exercises\n"
    content += "4. Experiment with the mini-projects\n\n"

    content += "---\n\n"
    content += f"**Source:** Notion lesson - {title}\n"

    return content


def generate_exercises(lesson: Dict[str, Any]) -> str:
    """Generate exercises.md content"""
    title = lesson["title"]

    content = f"# Exercises: {title}\n\n"
    content += "> Practice problems and mini-projects for this lesson\n\n"

    content += "## 📝 Warm-Up Exercises\n\n"
    content += "### Exercise 1: TODO\n\n"
    content += "**Task:** [To be filled from Notion content]\n\n"
    content += "**Hints:**\n"
    content += "- Hint 1\n"
    content += "- Hint 2\n\n"

    content += "### Exercise 2: TODO\n\n"
    content += "**Task:** [To be filled from Notion content]\n\n"

    content += "## 🧪 Mini-Project\n\n"
    content += "**Project:** [To be filled from Notion content]\n\n"
    content += "**Requirements:**\n"
    content += "- Requirement 1\n"
    content += "- Requirement 2\n\n"

    content += "## 🎯 Challenge Problems\n\n"
    content += "### Challenge 1: TODO\n\n"
    content += "**Task:** [To be filled from Notion content]\n\n"

    content += "---\n\n"
    content += "**Note:** Complete exercise content will be populated from Notion.\n"

    return content


def create_src_structure():
    """Create src/genai_crash_course package structure"""
    src_dir = PROJECT_ROOT / "src" / "genai_crash_course"

    # Create main package
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "__init__.py").write_text('"""GenAI Crash Course - Shared utilities"""\n\n__version__ = "0.1.0"\n')

    # Create subpackages
    subpackages = ["embeddings", "prompting", "agents", "rag", "evals", "utils"]

    for pkg in subpackages:
        pkg_dir = src_dir / pkg
        pkg_dir.mkdir(exist_ok=True)
        (pkg_dir / "__init__.py").write_text(f'"""{pkg.title()} utilities"""\n')

    print("✓ Created src/genai_crash_course/ package structure")


def create_tests_structure():
    """Create tests directory structure"""
    tests_dir = PROJECT_ROOT / "tests"
    tests_dir.mkdir(exist_ok=True)

    # Create __init__.py
    (tests_dir / "__init__.py").write_text("")

    # Create conftest.py
    conftest_content = '''"""Pytest configuration and fixtures"""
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
'''
    (tests_dir / "conftest.py").write_text(conftest_content)

    # Create a sample test
    test_content = '''"""Test manifest structure"""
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
'''
    (tests_dir / "test_manifest.py").write_text(test_content)

    print("✓ Created tests/ directory")


def main():
    """Main entry point"""
    print("=" * 60)
    print("Generate Lessons from Manifest")
    print("=" * 60)
    print()

    try:
        # Load manifest
        manifest = load_manifest()

        print(f"Loaded manifest: {manifest['course_title']}")
        print(f"  Modules: {len(manifest['modules'])}")
        print(f"  Pages: {len(manifest['pages'])}")
        print()

        # Create src structure
        create_src_structure()

        # Create tests structure
        create_tests_structure()

        # Generate lesson directories
        print("Generating lesson directories...")
        for page in manifest["pages"]:
            if page["type"] == "lesson":
                create_lesson_directory(page)

        print()
        print("=" * 60)
        print("✓ Generation complete!")
        print("=" * 60)
        print()
        print("Next steps:")
        print("  1. Review generated lesson directories in lessons/")
        print("  2. Populate detailed content from Notion")
        print("  3. Add code examples to lab files")
        print()

    except Exception as e:
        print(f"✗ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
