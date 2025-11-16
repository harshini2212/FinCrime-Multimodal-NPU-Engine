# GitHub Upload Guide

This guide will help you upload your FinCrime Guardian project to GitHub.

## Prerequisites

1. **Install Git** (if not already installed):
   - Download from: https://git-scm.com/download/win
   - Or use: `winget install Git.Git` (if you have Windows Package Manager)

2. **Create a GitHub Account** (if you don't have one):
   - Go to: https://github.com
   - Sign up for a free account

## Step-by-Step Instructions

### Step 1: Install Git (if needed)

Check if Git is installed:
```bash
git --version
```

If not installed, download and install from: https://git-scm.com/download/win

### Step 2: Configure Git (First Time Only)

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### Step 3: Initialize Git Repository

Open PowerShell or Command Prompt in your project directory:

```bash
cd C:\Users\hackuser\Downloads\QualComm
git init
```

### Step 4: Add Files to Git

```bash
# Add all files (respecting .gitignore)
git add .

# Check what will be committed
git status
```

### Step 5: Create Initial Commit

```bash
git commit -m "Initial commit: FinCrime Guardian - On-device fraud detection with NPU acceleration"
```

### Step 6: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `FinCrime-Guardian` (or your preferred name)
3. Description: "On-device financial crime detection using multimodal AI, accelerated by Snapdragon NPU"
4. Choose **Public** or **Private**
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click **Create repository**

### Step 7: Connect Local Repository to GitHub

GitHub will show you commands. Use these:

```bash
# Add remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/FinCrime-Guardian.git

# Rename default branch to main (if needed)
git branch -M main

# Push to GitHub
git push -u origin main
```

You'll be prompted for your GitHub username and password (or Personal Access Token).

### Step 8: Set Up Authentication (if needed)

If you get authentication errors:

1. **Create a Personal Access Token:**
   - Go to: https://github.com/settings/tokens
   - Click "Generate new token (classic)"
   - Select scopes: `repo` (full control)
   - Generate and copy the token

2. **Use token as password** when pushing (username = your GitHub username)

Or use GitHub CLI:
```bash
# Install GitHub CLI
winget install GitHub.cli

# Authenticate
gh auth login
```

## Alternative: Using GitHub Desktop

If you prefer a GUI:

1. Download GitHub Desktop: https://desktop.github.com/
2. Sign in with your GitHub account
3. File → Add Local Repository
4. Select your project folder
5. Publish repository to GitHub

## What Gets Uploaded

✅ **Included:**
- All source code
- Documentation
- Configuration files
- Scripts
- README and guides

❌ **Excluded (via .gitignore):**
- Model files (*.onnx, *.pt, *.pth)
- Database files (*.db, *.sqlite)
- Python cache (__pycache__)
- Virtual environments
- API keys and secrets
- Temporary files

## After Uploading

### Add a Repository Description

On GitHub, add:
- **Description**: "On-device financial crime detection using multimodal AI (vision, audio, text) accelerated by Qualcomm Snapdragon NPU"
- **Topics**: `ai`, `machine-learning`, `fraud-detection`, `onnx`, `qualcomm`, `npu`, `edge-computing`, `streamlit`, `python`

### Update README

Your README.md is already comprehensive! Make sure it includes:
- Project description
- Installation instructions
- Usage examples
- Architecture overview

## Troubleshooting

### "Git is not recognized"
- Install Git: https://git-scm.com/download/win
- Restart your terminal after installation

### "Authentication failed"
- Use Personal Access Token instead of password
- Or set up SSH keys

### "Large file" errors
- Models are excluded via .gitignore
- If you need to include models, use Git LFS:
  ```bash
  git lfs install
  git lfs track "*.onnx"
  git add .gitattributes
  ```

### "Repository already exists"
- Delete the remote and re-add:
  ```bash
  git remote remove origin
  git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git
  ```

## Quick Command Reference

```bash
# Initialize
git init

# Add files
git add .

# Commit
git commit -m "Your commit message"

# Add remote
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Push
git push -u origin main

# Check status
git status

# View changes
git diff
```

## Next Steps After Upload

1. **Add a license** (if not already added)
2. **Create releases** for major versions
3. **Add badges** to README (build status, etc.)
4. **Set up GitHub Actions** for CI/CD (optional)
5. **Invite collaborators** (if working in a team)

## Security Notes

⚠️ **Before pushing, make sure:**
- No API keys or tokens are in the code
- No passwords or secrets are committed
- `.env` files are in .gitignore
- Database files with real data are excluded

Your `.gitignore` is already configured to exclude sensitive files!

