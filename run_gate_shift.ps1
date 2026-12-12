param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-GateShiftModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "strict_views.$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Stage -eq 'all') {
        Invoke-GateShiftModule 'audit_endpoints'
        Invoke-GateShiftModule 'shadow'
        Invoke-GateShiftModule 'crossover'
        Invoke-GateShiftModule 'analyze_shift' @('--pack')
        Invoke-GateShiftModule 'gate_targets'
        Invoke-GateShiftModule 'analyze_targets' @('--local')
        Invoke-GateShiftModule 'axis_replication'
        Invoke-GateShiftModule 'analyze_axis' @('--local')
        Invoke-GateShiftModule 'rule_bounds' @('--local')
    } else {
        Invoke-GateShiftModule 'analyze_shift'
        Invoke-GateShiftModule 'analyze_targets'
        Invoke-GateShiftModule 'analyze_axis'
        Invoke-GateShiftModule 'rule_bounds'
    }
}
finally { Pop-Location }
