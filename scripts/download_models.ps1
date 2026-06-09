param(
    [string]$WeightsDir = "weights"
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $WeightsDir | Out-Null

$models = @(
    @{
        Name = "SFace face recognizer"
        Url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        Out = Join-Path $WeightsDir "face_recognition_sface_2021dec.onnx"
        MinBytes = 10000000
    }
)

foreach ($model in $models) {
    if ((Test-Path $model.Out) -and ((Get-Item $model.Out).Length -ge $model.MinBytes)) {
        Write-Host "[OK] $($model.Name) already exists: $($model.Out)"
        continue
    }

    Write-Host "[DL] $($model.Name)"
    Write-Host "     $($model.Url)"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --retry 5 --retry-delay 2 -o $model.Out $model.Url
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed with exit code $LASTEXITCODE"
        }
    } else {
        Invoke-WebRequest -Uri $model.Url -OutFile $model.Out
    }

    $size = (Get-Item $model.Out).Length
    if ($size -lt $model.MinBytes) {
        throw "Downloaded file is too small: $($model.Out) ($size bytes)"
    }
    Write-Host "[OK] Saved $($model.Out) ($size bytes)"
}
