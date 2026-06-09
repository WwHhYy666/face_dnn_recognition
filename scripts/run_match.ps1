$ErrorActionPreference = "Stop"

# Fill config\person_name.txt with the display name, saved as UTF-8.
$PersonName = "YOUR_PERSON_NAME_HERE"
$NameFile = "config\person_name.txt"
if (Test-Path $NameFile) {
    $PersonName = (Get-Content -Encoding UTF8 $NameFile -Raw).Trim()
    if ([string]::IsNullOrWhiteSpace($PersonName)) {
        $PersonName = "YOUR_PERSON_NAME_HERE"
    }
}

# Default project images: 单人照.png and 多人照.jpg.
# Edit these values if your images use different names.
$Image1 = -join @([char]0x5355, [char]0x4EBA, [char]0x7167, ".png")
$Image2 = -join @([char]0x591A, [char]0x4EBA, [char]0x7167, ".jpg")

$Threads = 4
$Threshold = "0.363"
$HaarModel = "third-part\opencv\build\etc\haarcascades\haarcascade_frontalface_default.xml"
$HaarScale = "1.08"
$HaarNeighbors = 3
$Gallery = "config\known_people.generated.csv"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

if (-not (Test-Path $Image1)) {
    throw "Image1 was not found: $Image1. Put the image in the project root or edit scripts\run_match.ps1."
}
if (-not (Test-Path $Image2)) {
    throw "Image2 was not found: $Image2. Put the image in the project root or edit scripts\run_match.ps1."
}
if (-not (Test-Path $HaarModel)) {
    throw "Haar cascade was not found: $HaarModel. Copy it from your OpenCV installation or edit scripts\run_match.ps1."
}
if (-not (Test-Path "weights\face_recognition_sface_2021dec.onnx")) {
    throw "SFace model was not found. Run: powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1"
}

$galleryContent = "name,image_path`n$PersonName,../$Image1`n"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $ProjectRoot $Gallery), $galleryContent, $utf8NoBom)

$localOpenCvBin = Join-Path $ProjectRoot "third-part\opencv\build\x64\vc16\bin"
if (Test-Path (Join-Path $localOpenCvBin "opencv_world4110.dll")) {
    $env:PATH = "$localOpenCvBin;$env:PATH"
} elseif (Test-Path "D:\anaconda\envs\audio_visual_seld_dcase2023\Library\bin\opencv_core4120.dll") {
    $env:PATH = "D:\anaconda\envs\audio_visual_seld_dcase2023\Library\bin;$env:PATH"
}

$exe = Join-Path $ProjectRoot "build-msvc\FaceRecognition.exe"
if (-not (Test-Path $exe)) {
    $exe = Join-Path $ProjectRoot "build\Release\FaceRecognition.exe"
}
if (-not (Test-Path $exe)) {
    throw "FaceRecognition.exe was not found. Run scripts\build_msvc.bat first."
}

& $exe match `
    --image1 $Image1 `
    --image2 $Image2 `
    --name $PersonName `
    --gallery $Gallery `
    --threads $Threads `
    --threshold $Threshold `
    --haar-model $HaarModel `
    --haar-scale $HaarScale `
    --haar-neighbors $HaarNeighbors `
    --out "out\match_report.txt" `
    --annotate-dir "out\annotated"
