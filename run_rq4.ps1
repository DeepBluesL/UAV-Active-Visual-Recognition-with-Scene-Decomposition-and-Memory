param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-QuestionFourModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @()
    if ($Stage -eq 'all') {
        Invoke-QuestionFourModule 'rq4_fit'
        $options = @('--local')
    }
    Invoke-QuestionFourModule 'rq4_report' $options
    Invoke-QuestionFourModule 'verify_rq4' $options
}
finally { Pop-Location }
