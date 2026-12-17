param([string]$Python = "python")
# プロジェクトの場所を基準に起動する
# 以项目所在位置为基准启动
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    & $Python -m streamlit run src/app.py --server.address 127.0.0.1
}
finally {
    Pop-Location
}
