$ErrorActionPreference = 'Stop'
$kit = $PSScriptRoot
function Copy-Tree($from, $to, $extra = @()) {
    & robocopy $from $to /E /R:1 /W:1 /NFL /NDL /NJH /NJS /NP @extra
    if ($LASTEXITCODE -ge 8) { throw "Copy failed: $from ($LASTEXITCODE)" }
}
Copy-Tree 'D:\success\Qwen3-VL-4B' "$kit\models\Qwen3-VL-4B" @('/XF','*.candidate','*.chunks.json')
Copy-Tree 'D:\success\Qwen3-VL-Embedding-2B' "$kit\models\Qwen3-VL-Embedding-2B" @('/XD','.cache','__pycache__')
Copy-Tree 'D:\CodexEnvs\classification' "$kit\python" @('/XD','__pycache__')
Copy-Tree 'D:\success\.venv\Lib\site-packages' "$kit\python\overlay" @('/XD','__pycache__')
@('overlay','DLLs','Lib','Lib\site-packages','.','import site') | Set-Content "$kit\python\python310._pth" -Encoding ASCII
New-Item -ItemType Directory -Force "$kit\examples" | Out-Null
foreach ($name in @('instruct_demo.py','embedding_demo.py','qwen_core.py')) {
    $text = Get-Content "D:\success\qwen_call_demo_20261119\$name" -Raw -Encoding UTF8
    $text = $text.Replace('ROOT / "Qwen3-', 'ROOT / "models" / "Qwen3-')
    [IO.File]::WriteAllText("$kit\examples\$name", $text, [Text.UTF8Encoding]::new($false))
}
Copy-Tree 'D:\success\qwen_call_demo_20261119\samples' "$kit\examples\samples"
Write-Output 'Assembly complete'
