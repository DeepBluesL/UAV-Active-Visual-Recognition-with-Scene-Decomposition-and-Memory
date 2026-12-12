param(
    [ValidateSet('recount','all')]
    [string]$Stage = 'recount',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
function Invoke-GateTransferModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $Python -m "strict_views.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "strict_views.$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Stage -eq 'all') {
        Invoke-GateTransferModule 'transfer'
        Invoke-GateTransferModule 'transfer_report' @('--local')
        Invoke-GateTransferModule 'transfer_paths'
        Invoke-GateTransferModule 'path_report' @('--local')
        Invoke-GateTransferModule 'verify_transfer' @('--folder','output/gate_transfer')
    } else {
        Invoke-GateTransferModule 'transfer_report'
        Invoke-GateTransferModule 'path_report'
        Invoke-GateTransferModule 'verify_transfer'
    }
}
finally { Pop-Location }
