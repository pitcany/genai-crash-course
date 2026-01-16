#!/usr/bin/env python3
"""
Sync course content from Notion to local manifest.json

This script queries the Notion MCP server to extract the latest course
structure and content, then updates the course_manifest/manifest.json file.

Usage:
    python scripts/sync_from_notion.py

Requirements:
    - Notion MCP server must be configured and running
    - NOTION_API_KEY environment variable must be set
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_manifest() -> Dict[str, Any]:
    """Load existing manifest.json"""
    manifest_path = PROJECT_ROOT / "course_manifest" / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            return json.load(f)
    return {}


def save_manifest(manifest: Dict[str, Any]):
    """Save manifest.json"""
    manifest_path = PROJECT_ROOT / "course_manifest" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"✓ Manifest saved to {manifest_path}")


def sync_from_notion():
    """
    Sync content from Notion.

    NOTE: This is a placeholder implementation.
    The actual implementation would use the Notion MCP server via the
    mcp__plugin_Notion_notion__* tools to fetch updated content.

    For manual syncing, you can:
    1. Run Claude Code with Notion MCP enabled
    2. Ask it to update the manifest based on latest Notion content
    3. Or implement this using the Notion API directly
    """
    print("=" * 60)
    print("Notion Sync")
    print("=" * 60)
    print()

    # Check for Notion API key
    if not os.getenv("NOTION_API_KEY"):
        print("⚠ NOTION_API_KEY not found in environment")
        print()
        print("To sync from Notion, you need to:")
        print("1. Set up a Notion integration")
        print("2. Add NOTION_API_KEY to your .env file")
        print("3. Ensure Notion MCP server is configured in Claude Code")
        print()
        print("For now, the manifest.json remains unchanged.")
        return

    # TODO: Implement Notion MCP query here
    # This would use the mcp__plugin_Notion_notion__search and
    # mcp__plugin_Notion_notion__fetch tools to retrieve content

    manifest = load_manifest()

    print("Current manifest:")
    print(f"  Course: {manifest.get('course_title', 'Unknown')}")
    print(f"  Modules: {len(manifest.get('modules', []))}")
    print(f"  Pages: {len(manifest.get('pages', []))}")
    print()

    print("✓ Sync complete (placeholder)")
    print()
    print("To implement full sync:")
    print("1. Use Claude Code with Notion MCP enabled")
    print("2. Run: 'Update manifest.json from latest Notion content'")


def main():
    """Main entry point"""
    try:
        sync_from_notion()
    except Exception as e:
        print(f"✗ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
