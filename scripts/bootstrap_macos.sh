#!/usr/bin/env bash
set -euo pipefail

# Colors for output
BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}==============================================================${NC}"
echo -e "${BLUE}  Generative AI Crash Course - macOS Bootstrap${NC}"
echo -e "${BLUE}==============================================================${NC}"
echo ""

# Check if running on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo -e "${YELLOW}Warning: This script is optimized for macOS${NC}"
    echo -e "${YELLOW}It may work on Linux, but hasn't been tested${NC}"
    read -p "Continue anyway? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Step 1: Check Python version
echo -e "${BLUE}[1/6] Checking Python version...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)

    if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 11 ]; then
        echo -e "${GREEN}✓ Python $PYTHON_VERSION found${NC}"
    else
        echo -e "${RED}✗ Python 3.11+ required (found $PYTHON_VERSION)${NC}"
        echo ""
        echo "Install Python 3.11+ via Homebrew:"
        echo "  brew install python@3.11"
        exit 1
    fi
else
    echo -e "${RED}✗ Python 3 not found${NC}"
    echo ""
    echo "Install Python via Homebrew:"
    echo "  brew install python@3.11"
    exit 1
fi

# Step 2: Install uv package manager
echo ""
echo -e "${BLUE}[2/6] Checking for uv package manager...${NC}"
if command -v uv &> /dev/null; then
    UV_VERSION=$(uv --version | head -n1)
    echo -e "${GREEN}✓ uv found: $UV_VERSION${NC}"
else
    echo -e "${YELLOW}uv not found. Installing...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Add uv to PATH for current session
    export PATH="$HOME/.cargo/bin:$PATH"

    if command -v uv &> /dev/null; then
        echo -e "${GREEN}✓ uv installed successfully${NC}"
    else
        echo -e "${RED}✗ uv installation failed${NC}"
        echo "Please install manually: https://github.com/astral-sh/uv"
        exit 1
    fi
fi

# Step 3: Create virtual environment
echo ""
echo -e "${BLUE}[3/6] Creating virtual environment...${NC}"
if [ -d ".venv" ]; then
    echo -e "${YELLOW}Virtual environment already exists${NC}"
    read -p "Recreate? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf .venv
        uv venv
        echo -e "${GREEN}✓ Virtual environment recreated${NC}"
    else
        echo -e "${GREEN}✓ Using existing virtual environment${NC}"
    fi
else
    uv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Step 4: Activate virtual environment and install dependencies
echo ""
echo -e "${BLUE}[4/6] Installing dependencies...${NC}"
source .venv/bin/activate

# Install the package in editable mode with dev dependencies
uv pip install -e ".[dev]"

echo -e "${GREEN}✓ Dependencies installed${NC}"

# Step 5: Install pre-commit hooks
echo ""
echo -e "${BLUE}[5/6] Installing pre-commit hooks...${NC}"
pre-commit install
echo -e "${GREEN}✓ Pre-commit hooks installed${NC}"

# Step 6: Create .env file if it doesn't exist
echo ""
echo -e "${BLUE}[6/6] Setting up environment variables...${NC}"
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${GREEN}✓ Created .env file from template${NC}"
    echo -e "${YELLOW}⚠ Please update .env with your API keys if needed${NC}"
else
    echo -e "${GREEN}✓ .env file already exists${NC}"
fi

# Summary
echo ""
echo -e "${BLUE}==============================================================${NC}"
echo -e "${GREEN}✓ Bootstrap complete!${NC}"
echo -e "${BLUE}==============================================================${NC}"
echo ""
echo "Next steps:"
echo ""
echo "  1. Activate the virtual environment:"
echo -e "     ${YELLOW}source .venv/bin/activate${NC}"
echo ""
echo "  2. Verify installation:"
echo -e "     ${YELLOW}make test${NC}"
echo ""
echo "  3. Start with Day 1:"
echo -e "     ${YELLOW}cd lessons/day-01-what-genai-actually-is${NC}"
echo -e "     ${YELLOW}cat README.md${NC}"
echo ""
echo "  4. Run a lesson:"
echo -e "     ${YELLOW}make run-lesson MODULE=day-01-what-genai-actually-is${NC}"
echo ""
echo "  5. Sync from Notion (if you have NOTION_API_KEY set):"
echo -e "     ${YELLOW}make sync-notion${NC}"
echo ""
echo -e "${BLUE}Happy learning! 🚀${NC}"
echo ""
