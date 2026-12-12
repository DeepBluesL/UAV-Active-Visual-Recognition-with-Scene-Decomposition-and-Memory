param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-ConflictStudyModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "strict_views.$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @()
    if ($Stage -eq 'all') {
        Invoke-ConflictStudyModule 'conflict_fit'
        Invoke-ConflictStudyModule 'conflict_replay'
        Invoke-ConflictStudyModule 'conflict_cross'
        $options = @('--local')
    }
    Invoke-ConflictStudyModule 'conflict_report' $options
    Invoke-ConflictStudyModule 'conflict_cross_report' $options
    Invoke-ConflictStudyModule 'verify_pairs' $options
}
finally { Pop-Location }
