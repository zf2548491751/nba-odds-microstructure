<#
.SYNOPSIS
    一键从 GitHub 私有仓库的 live-db Release 拉取最新 nba_odds_market.db 到本地。
.DESCRIPTION
    1. 自动将本地现有 data/nba_odds_market.db 备份为带时间戳的 .bak 文件（以防万一）。
    2. 清理本地残留的 -wal / -shm 文件，避免与云端新库冲突。
    3. 通过 gh CLI（若未安装可提示安装或使用 GITHUB_TOKEN）下载最新 nba_odds_market.db。
#>

$ErrorActionPreference = "Stop"

$Repo = "zf2548491751/nba-odds-microstructure"
$Tag = "live-db"
$AssetName = "nba_odds_market.db"
$RootDir = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $RootDir "data"
$TargetDb = Join-Path $DataDir $AssetName

if (-not (Test-Path $DataDir)) {
    New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
}

# 1. 自动备份本地旧库
if (Test-Path $TargetDb) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $BackupPath = "$TargetDb.bak_$Stamp"
    Copy-Item -Path $TargetDb -Destination $BackupPath -Force
    Write-Host "[1/3] 已自动备份本地旧库 -> $BackupPath" -ForegroundColor Cyan
} else {
    Write-Host "[1/3] 本地暂无旧库，跳过备份。" -ForegroundColor Gray
}

# 2. 清理旧 WAL/SHM 临时文件（防止与云端覆盖后的单文件库冲突）
foreach ($suffix in @("-wal", "-shm")) {
    $sidecar = "$TargetDb$suffix"
    if (Test-Path $sidecar) {
        Remove-Item -Path $sidecar -Force
    }
}

# 3. 从 GitHub Release live-db 下载最新数据库
$ghCmd = Get-Command gh -ErrorAction SilentlyContinue
if ($null -ne $ghCmd) {
    Write-Host "[2/3] 正在通过 gh CLI 从 $Repo ($Tag) 下载最新 $AssetName ..." -ForegroundColor Yellow
    & gh release download $Tag --repo $Repo --pattern $AssetName --dir $DataDir --clobber
    if ($LASTEXITCODE -ne 0) {
        throw "gh release download 失败（退出码 $LASTEXITCODE）。请先确认已执行 'gh auth login' 且云端已运行过至少一次工作流。"
    }
} elseif ($env:GITHUB_TOKEN) {
    Write-Host "[2/3] 未检测到 gh CLI，改用 GITHUB_TOKEN 通过 GitHub API 下载..." -ForegroundColor Yellow
    $headers = @{
        "Authorization" = "Bearer $($env:GITHUB_TOKEN)"
        "Accept"        = "application/vnd.github+json"
        "User-Agent"    = "nba-odds-sync"
    }
    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/tags/$Tag" -Headers $headers
    $asset = $rel.assets | Where-Object { $_.name -eq $AssetName } | Select-Object -First 1
    if ($null -eq $asset) {
        throw "Release '$Tag' 中尚未找到资产 '$AssetName'。"
    }
    $dlHeaders = @{
        "Authorization" = "Bearer $($env:GITHUB_TOKEN)"
        "Accept"        = "application/octet-stream"
        "User-Agent"    = "nba-odds-sync"
    }
    Invoke-WebRequest -Uri $asset.url -Headers $dlHeaders -OutFile $TargetDb
} else {
    throw "未找到 gh CLI 且未设置 GITHUB_TOKEN。请先安装 GitHub CLI (winget install GitHub.cli) 并执行 'gh auth login'。"
}

$sizeKB = [math]::Round((Get-Item $TargetDb).Length / 1KB, 1)
Write-Host "[3/3] 同步完成！最新云端数据库已落盘至 $TargetDb ($sizeKB KB)" -ForegroundColor Green
Write-Host "      现在可以直接双击 '打开实时网页看板.bat' 查看最新云端盘口与模拟账本！" -ForegroundColor Green
