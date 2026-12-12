param(
    [ValidateSet('recount', 'all', 'single', 'active', 'replay', 'graph')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-StrictViewsModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "strict_views.$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Stage -eq 'recount') { Invoke-StrictViewsModule 'recount' }
    if ($Stage -eq 'graph') { Invoke-StrictViewsModule 'check_graph' }
    if ($Stage -in @('single','all')) {
        if (-not (Test-Path -LiteralPath 'output/strict_views/pixels/complete.json')) {
            Invoke-StrictViewsModule 'prepare'
        }
        Invoke-StrictViewsModule 'fit'
        Invoke-StrictViewsModule 'audit_ids' @('--out','output/strict_views/checked/id_audit.json')
        Invoke-StrictViewsModule 'packet'
    }
    if ($Stage -in @('active','all')) {
        Invoke-StrictViewsModule 'active'
        Invoke-StrictViewsModule 'walk_packet' @('--pack')
        Invoke-StrictViewsModule 'recount' @('--folder','output/strict_views/checked')
    }
    if ($Stage -in @('replay','all')) { Invoke-StrictViewsModule 'replay' }
}
finally { Pop-Location }
