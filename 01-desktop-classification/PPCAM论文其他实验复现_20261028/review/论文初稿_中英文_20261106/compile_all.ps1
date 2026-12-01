$ErrorActionPreference = 'Stop'
$paperRoot = $PSScriptRoot
$latexEngine = 'C:\Program Files\MiKTeX\miktex\bin\x64\xelatex.exe'
if (-not (Test-Path -LiteralPath $latexEngine)) { throw 'XeLaTeX was not found in the configured MiKTeX installation.' }
Push-Location -LiteralPath $paperRoot
try {
    New-Item -ItemType Directory -Path 'build' -Force | Out-Null
    foreach ($language in @('zh','en')) {
        foreach ($pass in 1..3) {
            Write-Host "Compiling $language, pass $pass / 3"
            $ErrorActionPreference = 'Continue'
            & $latexEngine --disable-installer --no-shell-escape --interaction=nonstopmode --halt-on-error --output-directory=build "paper_$language.tex" *> "build/compile_${language}_${pass}.txt"
            $compileExitCode = $LASTEXITCODE
            $ErrorActionPreference = 'Stop'
            if ($compileExitCode -ne 0) {
                Get-Content -LiteralPath "build/compile_${language}_${pass}.txt" -Tail 30
                throw "Compilation failed: $language, pass $pass. Source and logs are preserved."
            }
        }
        Copy-Item -LiteralPath "build/paper_$language.pdf" -Destination "paper_$language.pdf" -Force
        Write-Host "Ready: $paperRoot\paper_$language.pdf"
    }
} finally { Pop-Location }
