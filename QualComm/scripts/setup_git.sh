#!/bin/bash
# Git Setup Script for Windows (run in Git Bash or WSL)

echo "=== FinCrime Guardian - Git Setup ==="
echo ""

# Check if git is installed
if ! command -v git &> /dev/null; then
    echo "ERROR: Git is not installed!"
    echo "Please install Git from: https://git-scm.com/download/win"
    exit 1
fi

echo "✓ Git is installed"
echo ""

# Initialize git if not already
if [ ! -d ".git" ]; then
    echo "Initializing git repository..."
    git init
    echo "✓ Repository initialized"
else
    echo "✓ Git repository already exists"
fi

echo ""
echo "Next steps:"
echo "1. Configure git (if first time):"
echo "   git config --global user.name 'Your Name'"
echo "   git config --global user.email 'your.email@example.com'"
echo ""
echo "2. Add files:"
echo "   git add ."
echo ""
echo "3. Create initial commit:"
echo "   git commit -m 'Initial commit: FinCrime Guardian'"
echo ""
echo "4. Create repository on GitHub, then:"
echo "   git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git"
echo "   git branch -M main"
echo "   git push -u origin main"
echo ""
echo "See GITHUB_UPLOAD_GUIDE.md for detailed instructions!"

