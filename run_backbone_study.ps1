param(
    [ValidateSet('verify', 'recount', 'all', 'images')]
    [string]$Stage = 'recount',
    [string]$Python = 'python',
    [string]$VisionPython = $Python
)
$ErrorActionPreference = 'Stop'
function Invoke-BackboneStudyModule {
    param([string]$Module, [string[]]$Arguments = @(), [string]$Interpreter = $Python)
    Write-Host "Running strict_views.backbones.$Module $Arguments"
    & $Interpreter -u -m "strict_views.backbones.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Module failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @()
    if ($Stage -eq 'all' -or $Stage -eq 'images') {
        Invoke-BackboneStudyModule 'common' -Interpreter $VisionPython
    }
    if ($Stage -eq 'images') {
        Invoke-BackboneStudyModule 'check_crops' -Interpreter $VisionPython
        return
    }
    if ($Stage -eq 'all') {
        Invoke-BackboneStudyModule 'embed' -Interpreter $VisionPython
        Invoke-BackboneStudyModule 'train'
        Invoke-BackboneStudyModule 'proposals' -Interpreter $VisionPython
        Invoke-BackboneStudyModule 'optimization' -Interpreter $VisionPython
        Invoke-BackboneStudyModule 'fit_five'
        foreach ($module in ('embed', 'proposals', 'optimization')) {
            Invoke-BackboneStudyModule $module @('--test') $VisionPython
        }
        Invoke-BackboneStudyModule 'packet'
        Invoke-BackboneStudyModule 'extra_packet'
        Invoke-BackboneStudyModule 'stress_inputs' -Interpreter $VisionPython
        Invoke-BackboneStudyModule 'resolution_fit'
        $options = @('--local')
        Invoke-BackboneStudyModule 'check_crops' $options $VisionPython
    }
    if ($Stage -ne 'verify') {
        foreach ($module in ('endpoints', 'events', 'crossed', 'diagnostics', 'expand', 'stress', 'resolution')) {
            Invoke-BackboneStudyModule $module $options
        }
    }
    Invoke-BackboneStudyModule 'verify' $options
    Invoke-BackboneStudyModule 'tables' $options
    Invoke-BackboneStudyModule 'explorer' $options
    if ($Stage -eq 'recount') {
        & $Python -m docs.backbone_study.pilot.score
        if ($LASTEXITCODE -ne 0) { throw "The training-only pilot recount failed" }
    }
}
finally { Pop-Location }
