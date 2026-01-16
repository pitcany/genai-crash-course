#!/usr/bin/env python3
"""
Helper script to populate a lesson README from Notion content.
This script takes Notion-fetched content and formats it for the lesson README.
"""

import sys
import json
from pathlib import Path

def populate_lesson_readme(lesson_slug: str, notion_content: str, notion_url: str):
    """Populate lesson README with Notion content"""
    lesson_dir = Path(f"lessons/{lesson_slug}")
    readme_path = lesson_dir / "README.md"
    
    # Read existing to preserve structure
    if readme_path.exists():
        print(f"Updating {readme_path}")
        readme_path.write_text(notion_content)
        print(f"✓ Updated {lesson_slug}/README.md")
    else:
        print(f"⚠ {readme_path} not found")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: populate_lesson_from_notion.py <slug> <content_file> <notion_url>")
        sys.exit(1)
    
    slug = sys.argv[1]
    content_file = sys.argv[2]
    notion_url = sys.argv[3]
    
    with open(content_file) as f:
        content = f.read()
    
    populate_lesson_readme(slug, content, notion_url)
