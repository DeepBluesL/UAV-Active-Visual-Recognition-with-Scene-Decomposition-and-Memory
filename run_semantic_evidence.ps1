param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-SemanticModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @()
    if ($Stage -eq 'all') {
        Invoke-SemanticModule 'semantic_maps'
        Invoke-SemanticModule 'semantic_fit'
        Invoke-SemanticModule 'semantic_maps' @('--test')
        Invoke-SemanticModule 'semantic_exposure'
        $options = @('--local')
    }
    Invoke-SemanticModule 'semantic_report' $options
    Invoke-SemanticModule 'verify_semantic' $options
    Invoke-SemanticModule 'semantic_probe' $options
}
finally { Pop-Location }
