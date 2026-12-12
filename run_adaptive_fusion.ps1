param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-FusionModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @()
    if ($Stage -eq 'all') {
        foreach ($module in ('fusion_oof','fusion_fit','fusion_quality','fusion_control','fusion_nested')) {
            Invoke-FusionModule $module
        }
        $options = @('--local')
    }
    Invoke-FusionModule 'fusion_report' $options
    Invoke-FusionModule 'verify_fusion' $options
}
finally { Pop-Location }
