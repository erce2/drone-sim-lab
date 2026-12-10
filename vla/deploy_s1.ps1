# 把 s1_package 部署到云服务器 —— 注意是"两跳"
#
# 第 1 跳：工作区 -> C:\work\drone_lab            （中转副本，**不生效**）
# 第 2 跳：C:\work\drone_lab -> Isaac Lab 任务树  （**真正被 import 的文件**）
#
# 2026-12-09 的教训：只做第 1 跳，跑的还是旧场景，白跑了一整轮预览。
# 本脚本因此把第 2 跳和"部署后哈希校验"都做进来自动化。
#
# 用法（在仓库根目录执行）：
#   .\s1_package\deploy_s1.ps1
#   .\s1_package\deploy_s1.ps1 -Remote gpu
param(
    [string]$Remote = "gpu",
    [string]$RemoteDir = "C:/work/drone_lab",
    [string]$IsaacTaskDir = "C:\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\direct\drone_gate_vla"
)

$ErrorActionPreference = "Continue"
$here = $PSScriptRoot

Write-Host "== [1/4] 上传到 ${Remote}:${RemoteDir} ==" -ForegroundColor Cyan
scp -r -o BatchMode=yes "$here\tasks" "${Remote}:${RemoteDir}/"
scp -o BatchMode=yes "$here\smoke_s1.py" "${Remote}:${RemoteDir}/"

Write-Host "`n== [2/4] 部署到 Isaac Lab 任务树（真正生效的那份）==" -ForegroundColor Cyan
ssh -o BatchMode=yes $Remote "copy /Y ${IsaacTaskDir}\drone_gate_vla_env.py ${IsaacTaskDir}\drone_gate_vla_env.py.bak 2>nul & rmdir /s /q ${IsaacTaskDir}\__pycache__ 2>nul"
scp -o BatchMode=yes "$here\tasks\drone_gate_vla_env.py" "${Remote}:$($IsaacTaskDir -replace '\\','/')/drone_gate_vla_env.py"
scp -o BatchMode=yes "$here\tasks\__init__.py" "${Remote}:$($IsaacTaskDir -replace '\\','/')/__init__.py"
scp -o BatchMode=yes "$here\tasks\agents\__init__.py" "${Remote}:$($IsaacTaskDir -replace '\\','/')/agents/__init__.py"
scp -o BatchMode=yes "$here\tasks\agents\rsl_rl_ppo_cfg.py" "${Remote}:$($IsaacTaskDir -replace '\\','/')/agents/rsl_rl_ppo_cfg.py"

Write-Host "`n== [3/4] 校验：本地 vs 生效文件 SHA256 ==" -ForegroundColor Cyan
$files = @("smoke_s1.py", "tasks\__init__.py", "tasks\drone_gate_vla_env.py",
           "tasks\agents\__init__.py", "tasks\agents\rsl_rl_ppo_cfg.py")
$isaacMap = @{
    "tasks\__init__.py"           = "$IsaacTaskDir\__init__.py"
    "tasks\drone_gate_vla_env.py" = "$IsaacTaskDir\drone_gate_vla_env.py"
    "tasks\agents\__init__.py"    = "$IsaacTaskDir\agents\__init__.py"
    "tasks\agents\rsl_rl_ppo_cfg.py" = "$IsaacTaskDir\agents\rsl_rl_ppo_cfg.py"
}
foreach ($f in $files) {
    $p = Join-Path $here $f
    if (-not (Test-Path $p)) { Write-Host ("  [SKIP] {0} (本地不存在)" -f $f); continue }
    $lh = (Get-FileHash $p -Algorithm SHA256).Hash
    $remotePath = if ($isaacMap.ContainsKey($f)) { $isaacMap[$f] } else { "$RemoteDir\$_" }
    if ($f -eq "smoke_s1.py") { $remotePath = "$RemoteDir\smoke_s1.py" }
    $rh = (ssh -o BatchMode=yes $Remote "powershell -NoProfile -Command (Get-FileHash '$remotePath' -Algorithm SHA256).Hash" 2>&1 |
           Where-Object { $_ -match '^[0-9A-F]{64}$' } | Select-Object -First 1)
    $mark = if ($rh -and $rh.Trim() -eq $lh) { "OK  " } else { "DIFF" }
    Write-Host ("  [{0}] {1}" -f $mark, $f)
}

Write-Host "`n== [4/4] 冒烟：确认跑的是新场景 ==" -ForegroundColor Cyan
Write-Host "  日志里必须出现：coplanar=True half w/h=0.350/0.275"
Write-Host "  若出现 coplanar=None  half w/h=0.450/0.350 -> 部署没生效"
Write-Host "`n完成。下一步在服务器上执行："
Write-Host "  cd C:\work\drone_lab"
Write-Host "  call C:\IsaacLab\_isaac_sim\python.bat -u _v7_preview.py --enable_cameras --headless"