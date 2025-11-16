# Git Setup Script for PowerShell

Write-Host "=== FinCrime Guardian - Git Setup ===" -ForegroundColor Cyan
Write-Host ""

# Check if git is installed
$gitInstalled = $false
try {
    $null = git --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        $gitVersion = git --version
        Write-Host "Git is installed: $gitVersion" -ForegroundColor Green
        $gitInstalled = $true
    }
} catch {
    $gitInstalled = $false
}

if (-not $gitInstalled) {
    Write-Host "ERROR: Git is not installed!" -ForegroundColor Red
    Write-Host "Please install Git from: https://git-scm.com/download/win" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Or install via winget:" -ForegroundColor Yellow
    Write-Host "  winget install Git.Git" -ForegroundColor Yellow
    exit 1
}

Write-Host ""

# Initialize git if not already
if (-not (Test-Path ".git")) {
    Write-Host "Initializing git repository..." -ForegroundColor Yellow
    git init
    Write-Host "Repository initialized" -ForegroundColor Green
} else {
    Write-Host "Git repository already exists" -ForegroundColor Green
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Configure git (if first time):"
Write-Host "   git config --global user.name 'Your Name'"
Write-Host "   git config --global user.email 'your.email@example.com'"
Write-Host ""
Write-Host "2. Add files:"
Write-Host "   git add ."
Write-Host ""
Write-Host "3. Create initial commit:"
Write-Host "   git commit -m 'Initial commit: FinCrime Guardian'"
Write-Host ""
Write-Host "4. Create repository on GitHub, then:"
Write-Host "   git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git"
Write-Host "   git branch -M main"
Write-Host "   git push -u origin main"
Write-Host ""
Write-Host "See GITHUB_UPLOAD_GUIDE.md for detailed instructions!" -ForegroundColor Cyan
