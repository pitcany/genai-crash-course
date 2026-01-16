#!/usr/bin/env bash
set -euo pipefail

# Colors
BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}==============================================================${NC}"
echo -e "${BLUE}  GenAI Crash Course - Health Check${NC}"
echo -e "${BLUE}==============================================================${NC}"
echo ""

ERRORS=0

# Check Python
echo -e "${BLUE}[1/7] Checking Python...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    echo -e "${GREEN}✓ $PYTHON_VERSION${NC}"
else
    echo -e "${RED}✗ Python 3 not found${NC}"
    ((ERRORS++))
fi

# Check virtual environment
echo -e "${BLUE}[2/7] Checking virtual environment...${NC}"
if [ -d ".venv" ]; then
    echo -e "${GREEN}✓ Virtual environment exists${NC}"

    if [[ "$VIRTUAL_ENV" == *".venv"* ]]; then
        echo -e "${GREEN}✓ Virtual environment is activated${NC}"
    else
        echo -e "${YELLOW}⚠ Virtual environment not activated${NC}"
        echo -e "  Run: source .venv/bin/activate"
    fi
else
    echo -e "${RED}✗ Virtual environment not found${NC}"
    echo -e "  Run: make bootstrap"
    ((ERRORS++))
fi

# Check dependencies
echo -e "${BLUE}[3/7] Checking core dependencies...${NC}"
if [ -d ".venv" ] && [[ "$VIRTUAL_ENV" == *".venv"* ]]; then
    DEPS=("torch" "transformers" "sentence_transformers" "faiss" "numpy")
    for dep in "${DEPS[@]}"; do
        if python3 -c "import $dep" 2>/dev/null; then
            echo -e "${GREEN}✓ $dep installed${NC}"
        else
            echo -e "${RED}✗ $dep not found${NC}"
            ((ERRORS++))
        fi
    done
else
    echo -e "${YELLOW}⚠ Skipping dependency check (venv not activated)${NC}"
fi

# Check manifest
echo -e "${BLUE}[4/7] Checking manifest...${NC}"
if [ -f "course_manifest/manifest.json" ]; then
    MODULES=$(python3 -c "import json; print(len(json.load(open('course_manifest/manifest.json'))['modules']))" 2>/dev/null || echo "0")
    echo -e "${GREEN}✓ Manifest found ($MODULES modules)${NC}"
else
    echo -e "${RED}✗ Manifest not found${NC}"
    echo -e "  Run: make sync-notion"
    ((ERRORS++))
fi

# Check lesson directories
echo -e "${BLUE}[5/7] Checking lesson directories...${NC}"
LESSON_COUNT=$(find lessons -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')
if [ "$LESSON_COUNT" -gt 0 ]; then
    echo -e "${GREEN}✓ Found $LESSON_COUNT lesson directories${NC}"
else
    echo -e "${YELLOW}⚠ No lesson directories found${NC}"
    echo -e "  Run: make gen-from-manifest"
fi

# Check src package
echo -e "${BLUE}[6/7] Checking src package...${NC}"
if [ -d "src/genai_crash_course" ]; then
    echo -e "${GREEN}✓ src/genai_crash_course exists${NC}"
else
    echo -e "${YELLOW}⚠ src/genai_crash_course not found${NC}"
    echo -e "  Run: make gen-from-manifest"
fi

# Check tests
echo -e "${BLUE}[7/7] Running tests...${NC}"
if [ -d ".venv" ] && [[ "$VIRTUAL_ENV" == *".venv"* ]]; then
    if pytest tests/ -q --tb=no &> /dev/null; then
        echo -e "${GREEN}✓ Tests passed${NC}"
    else
        echo -e "${YELLOW}⚠ Some tests failed (run 'make test' for details)${NC}"
    fi
else
    echo -e "${YELLOW}⚠ Skipping tests (venv not activated)${NC}"
fi

# Summary
echo ""
echo -e "${BLUE}==============================================================${NC}"
if [ $ERRORS -eq 0 ]; then
    echo -e "${GREEN}✓ All checks passed!${NC}"
    echo -e "${BLUE}==============================================================${NC}"
    exit 0
else
    echo -e "${RED}✗ $ERRORS error(s) found${NC}"
    echo -e "${BLUE}==============================================================${NC}"
    echo ""
    echo "Fix errors and run again: make check"
    exit 1
fi
