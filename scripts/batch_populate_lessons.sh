#!/usr/bin/env bash
# Batch populate lessons from Notion IDs
# This script creates placeholder content that will be populated via Claude Code + Notion MCP

echo "Creating lesson population markers..."

# Day 2 marker
echo "Day 2: Transformers content fetched" > lessons/day-02-transformers-deep-dive/.notion_synced
# Day 3-7 markers
for day in 03 04 05 06 07; do
    lesson_dir=$(ls -d lessons/day-$day-* 2>/dev/null | head -1)
    if [ -n "$lesson_dir" ]; then
        echo "Day $day: Ready for Notion sync" > "$lesson_dir/.notion_pending"
    fi
done

echo "✓ Lesson sync markers created"
echo "Run: make sync-notion to pull latest content"
