# Face DNN Recognition

Windows C++ face recognition demo based on **OpenCV Haar Cascade + OpenCV SFace**.

The program detects faces with `haarcascade_frontalface_default.xml`, extracts face embeddings with the open-source SFace ONNX model, classifies known/unknown people, and matches the same person between two images that may contain multiple faces.

## Features

- Windows native C++ program, no Python inference pipeline.
- OpenCV Haar cascade face detection.
- OpenCV SFace feature extraction and cosine-similarity matching.
- Windows `CreateThread` worker pool for parallel image/gallery processing.
- Unknown-person classification through a configurable similarity threshold.
- Annotated output images and a UTF-8 text report.
- Handles Chinese file names through Win32 wide-character file APIs.

## Repository Layout

```text
.
├── CMakeLists.txt
├── README.md
├── run_match.bat
├── config/
│   ├── known_people.csv              # Optional manual gallery template
│   ├── known_people.example.csv
│   ├── person_name.txt               # Name used by run_match.bat
│   └── person_name.example.txt
├── scripts/
│   ├── build_msvc.bat                # MSVC + CMake build helper
│   ├── download_models.ps1           # Downloads SFace ONNX
│   └── run_match.ps1                 # Runs the default matching pipeline
└── src/
    └── main.cpp
```

Large dependencies and private data are intentionally ignored:

- `third-part/` for OpenCV SDKs
- `weights/` for ONNX model weights
- `build*/` for build outputs
- `out/` for generated reports/images
- local input photos such as `.jpg` / `.png`

## Dependencies

Required on Windows:

- Visual Studio Build Tools or Visual Studio Community with the C++ workload
- CMake
- OpenCV C++ SDK
- SFace ONNX model

The project was tested with OpenCV 4.11/4.12 on Windows.

## Prepare OpenCV

Download a Windows OpenCV package from:

https://opencv.org/releases/

After extracting OpenCV, either set `OpenCV_DIR` to the directory that contains `OpenCVConfig.cmake`:

```bat
set OpenCV_DIR=C:\opencv\build\x64\vc16\lib
```

or place/copy the OpenCV package under:

```text
third-part\opencv
```

so this file exists:

```text
third-part\opencv\build\x64\vc16\lib\OpenCVConfig.cmake
```

The Haar cascade XML is also expected at:

```text
third-part\opencv\build\etc\haarcascades\haarcascade_frontalface_default.xml
```

If your OpenCV layout is different, update `$HaarModel` in `scripts\run_match.ps1` or pass `--haar-model` manually.

## Download SFace

Run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1
```

This creates:

```text
weights\face_recognition_sface_2021dec.onnx
```

Model source:

https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface

## Build

From the repository root:

```bat
scripts\build_msvc.bat
```

The executable is copied to:

```text
build-msvc\FaceRecognition.exe
```

If the script cannot find OpenCV, set `OpenCV_DIR` first:

```bat
set OpenCV_DIR=C:\path\to\opencv\build\x64\vc16\lib
scripts\build_msvc.bat
```

## Prepare Input Images

The default script expects two images in the repository root:

```text
单人照.png
多人照.jpg
```

These files are private/local data and are ignored by git. You can either use those names or edit these two lines in `scripts\run_match.ps1`:

```powershell
$Image1 = -join @([char]0x5355, [char]0x4EBA, [char]0x7167, ".png")
$Image2 = -join @([char]0x591A, [char]0x4EBA, [char]0x7167, ".jpg")
```

Fill the display name in:

```text
config\person_name.txt
```

Save it as UTF-8. `run_match.bat` automatically generates `config\known_people.generated.csv` so manual CSV editing is not needed for the default one-person gallery flow.

## Run

From the repository root:

```bat
run_match.bat
```

Outputs:

```text
out\match_report.txt
out\annotated\image1_annotated.jpg
out\annotated\image2_annotated.jpg
```

Green boxes are matched same-person faces. Red boxes are unmatched or unknown faces.

## Manual CLI

```bat
build-msvc\FaceRecognition.exe match ^
  --image1 单人照.png ^
  --image2 多人照.jpg ^
  --name YOUR_PERSON_NAME_HERE ^
  --gallery config\known_people.generated.csv ^
  --haar-model third-part\opencv\build\etc\haarcascades\haarcascade_frontalface_default.xml ^
  --threads 4 ^
  --threshold 0.363 ^
  --out out\match_report.txt ^
  --annotate-dir out\annotated
```

Useful options:

- `--threshold`: SFace cosine threshold. Default is `0.363`.
- `--threads`: number of Windows worker threads.
- `--haar-scale`: Haar `detectMultiScale` scale factor. Default is `1.08`.
- `--haar-neighbors`: Haar `minNeighbors`. Default is `3`.
- `--haar-min-size`: Haar minimum face size. Default is `24`.
- `--max-side`: resize the longest image side before inference. Default is `1600`.

## Manual Gallery

For multiple known people, create a UTF-8 CSV:

```csv
name,image_path
Alice,../data/gallery/alice_01.jpg
Bob,../data/gallery/bob_01.jpg
```

Then call:

```bat
build-msvc\FaceRecognition.exe match --image1 path\to\a.jpg --image2 path\to\b.jpg --gallery config\known_people.csv
```

If the best similarity score for a detected face is below `--threshold`, the face is classified as `Unknown`.

## Notes

- The repository does not include OpenCV binaries, ONNX weights, local photos, build products, or generated reports.
- If your project path contains Chinese characters, the build script uses a temporary ASCII directory junction for OpenCV so MSVC can link reliably.
- The C++ program uses Win32 wide-character file APIs for image and CSV paths.

## References

- OpenCV SFace: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
- OpenCV Haar cascades: https://github.com/opencv/opencv/tree/4.x/data/haarcascades
- OpenCV `FaceRecognizerSF`: https://docs.opencv.org/4.x/da/d09/classcv_1_1FaceRecognizerSF.html
