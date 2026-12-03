# One-click launcher for Ternary Bonsai 2.5 27B (PTQ1_0 + BasinKV) on an 8 GB NVIDIA GPU.
#   .\run-bonsai.ps1            # default: AGENT — 128K ctx, BasinKV (Sphere INT4 + WHT-INT4), ~57.6 tok/s decode, ~5.8 GiB VRAM
#   .\run-bonsai.ps1 -MaxCtx    # 256K ctx, BasinKV (Sphere INT4 + WHT-INT4), ~6.0 GiB VRAM
#   .\run-bonsai.ps1 -Mtp       # FAST MTP — ~106 tok/s decode (draft-mtp), 8K ctx (close heavy GPU apps for 16K)
#   .\run-bonsai.ps1 -Effort xhigh  # default 'medium' (Bonsai 2.5 supports 'medium' and 'xhigh'; 'low' acts like xhigh)
#   .\run-bonsai.ps1 -Lan       # listen on 0.0.0.0 (requires API key)
#   .\run-bonsai.ps1 -NoKey     # disable API key check for local-only use
# Endpoint: http://127.0.0.1:8080/v1   Model alias: bonsai-2.5-27b
param(
  [switch]$MaxCtx,
  [switch]$Mtp,
  [switch]$Lan,
  [switch]$NoKey,
  [ValidateSet("medium","xhigh")] [string]$Effort = "medium",
  [int]$Port = 8080,
  [int]$Ctx = 0
)

$root  = $PSScriptRoot
$model = Join-Path $root "models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
$keyFile = Join-Path $root ".secrets\bonsai-api-key.txt"
$bindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }

if ($Lan -and $NoKey) { throw "Refusing to listen on 0.0.0.0 without an API key." }

if ($Mtp) {
  if ($Ctx -le 0) { $Ctx = 8192 }
  $exe = Join-Path $root "llama.cpp\prism-b12232\llama-server.exe"
  $a = @(
    "-m", $model, "--alias", "bonsai-2.5-27b", "--host", $bindHost, "--port", "$Port",
    "-ngl", "99", "-fa", "on", "-c", "$Ctx", "-np", "1", "--cache-ram", "0",
    "-ctk", "q8_0", "-ctv", "q8_0", "-b", "256", "-ub", "256",
    "--min-p", "0", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
    "--spec-type", "draft-mtp", "--spec-draft-n-min", "0", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.1",
    "--chat-template-kwargs", ('{\"reasoning_effort\":\"' + $Effort + '\"}')
  )
  $need = 6700
  $mode = "MTP-FAST (prism-b12232, ${Ctx} ctx, ~106 tok/s)"
} else {
  if ($Ctx -le 0) { $Ctx = if ($MaxCtx) { 262144 } else { 131072 } }
  $exe = Join-Path $root "llama.cpp\bin-basinkv\llama-server.exe"
  $a = @(
    "-m", $model, "--alias", "bonsai-2.5-27b", "--host", $bindHost, "--port", "$Port",
    "-ngl", "99", "-fa", "on", "-c", "$Ctx", "-np", "1", "--cache-ram", "0",
    "-b", "512", "-ub", "512",
    "--oasiskv", "--oasiskv-resident", "2048", "--oasiskv-cap", "8",
    "--oasiskv-index", "sphere", "--oasiskv-beta", "0.10", "--oasiskv-kv-quant", "wht_int4",
    "--min-p", "0", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
    "--chat-template-kwargs", ('{\"reasoning_effort\":\"' + $Effort + '\"}')
  )
  $need = 6200
  $mode = "BASINKV-AGENT (bin-basinkv, ${Ctx} ctx, ~57.6 tok/s)"
}

if (-not $NoKey -and (Test-Path $keyFile)) {
  $a += @("--api-key-file", $keyFile)
  $keyState = "required"
} elseif (-not $NoKey -and $Lan) {
  throw "API key file missing: $keyFile"
} else {
  $keyState = "none"
}

$free = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits).Trim()
if ($free -lt $need) {
  Write-Warning "Only $free MiB VRAM free (want >= $need MiB). Close heavy GPU apps if speed drops."
}
Write-Host "Starting $mode on http://${bindHost}:$Port  effort=$Effort  key=$keyState"
& $exe @a
