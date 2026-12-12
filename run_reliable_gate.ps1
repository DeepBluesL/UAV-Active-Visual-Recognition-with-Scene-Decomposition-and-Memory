param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-ReliabilityModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "strict_views.$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @()
    if ($Stage -eq 'all') {
        Invoke-ReliabilityModule 'reliable_fit'
        Invoke-ReliabilityModule 'reliable_replay'
        Invoke-ReliabilityModule 'reliable_cached'
        $options = @('--local')
    }
    Invoke-ReliabilityModule 'reliable_report' $options
    Invoke-ReliabilityModule 'verify_reliable' $options
}
finally { Pop-Location }
