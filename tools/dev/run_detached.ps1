<#
Development helper: runs a long build step detached from the calling shell, with its environment, a log and a
completion marker (<log>.done holding the exit code).
  run_detached.ps1 -Log <file> -Env @{MK_REF='ref'} -- <exe> <args...>
#>
param(
    [Parameter(Mandatory)] [string] $Log,
    [hashtable] $Env = @{},
    [Parameter(ValueFromRemainingArguments)] [string[]] $Command
)
foreach ($k in $Env.Keys) { Set-Item -Path "Env:$k" -Value $Env[$k] }
$done = "$Log.done"
if (Test-Path -LiteralPath $done) { Remove-Item -LiteralPath $done }
$exe = $Command[0]
$rest = @($Command | Select-Object -Skip 1)
& $exe @rest *> $Log
Set-Content -LiteralPath $done -Value $LASTEXITCODE -Encoding ascii
