#include <windows.h>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Config {
    std::string haarModel = "third-part/opencv/build/etc/haarcascades/haarcascade_frontalface_default.xml";
    std::string recognizerModel = "weights/face_recognition_sface_2021dec.onnx";
    std::string galleryCsv = "config/known_people.csv";
    std::string image1;
    std::string image2;
    std::string targetName = "YOUR_PERSON_NAME_HERE";
    std::string outReport = "out/match_report.txt";
    std::string annotateDir = "out/annotated";
    double haarScale = 1.08;
    int haarNeighbors = 3;
    int haarMinSize = 24;
    int maxSide = 1600;
    int threads = 4;
    double matchThreshold = 0.363;
};

struct FaceRecord {
    int index = -1;
    cv::Rect bbox;
    float detScore = 0.0f;
    cv::Mat feature;
    std::string label = "Unknown";
    double labelScore = 0.0;
};

struct ImageJob {
    std::string path;
    std::string personName;
    std::string tag;
    bool isGallery = false;
};

struct ImageResult {
    ImageJob job;
    std::vector<FaceRecord> faces;
    cv::Mat image;
    std::string error;
    double resizeScale = 1.0;
};

struct KnownFace {
    std::string name;
    std::string path;
    int faceIndex = -1;
    cv::Mat feature;
};

struct PairMatch {
    int face1 = -1;
    int face2 = -1;
    double score = 0.0;
};

static double overlapOverSmallerBox(const cv::Rect& a, const cv::Rect& b) {
    cv::Rect inter = a & b;
    double interArea = static_cast<double>(inter.area());
    double minArea = static_cast<double>(std::min(a.area(), b.area()));
    if (interArea <= 0.0 || minArea <= 0.0) {
        return 0.0;
    }
    return interArea / minArea;
}

static void suppressDuplicateFaces(std::vector<FaceRecord>& faces, double overlapThreshold) {
    std::sort(faces.begin(), faces.end(), [](const FaceRecord& a, const FaceRecord& b) {
        return a.detScore > b.detScore;
    });

    std::vector<FaceRecord> kept;
    for (const FaceRecord& face : faces) {
        bool duplicate = false;
        for (const FaceRecord& existing : kept) {
            if (overlapOverSmallerBox(face.bbox, existing.bbox) >= overlapThreshold) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            kept.push_back(face);
        }
    }

    std::sort(kept.begin(), kept.end(), [](const FaceRecord& a, const FaceRecord& b) {
        if (a.bbox.y == b.bbox.y) {
            return a.bbox.x < b.bbox.x;
        }
        return a.bbox.y < b.bbox.y;
    });
    for (size_t i = 0; i < kept.size(); ++i) {
        kept[i].index = static_cast<int>(i);
    }
    faces.swap(kept);
}

static cv::Mat makeFaceRowFromBox(const cv::Rect& box, float score) {
    cv::Mat row = cv::Mat::zeros(1, 15, CV_32F);
    float x = static_cast<float>(box.x);
    float y = static_cast<float>(box.y);
    float w = static_cast<float>(box.width);
    float h = static_cast<float>(box.height);

    row.at<float>(0, 0) = x;
    row.at<float>(0, 1) = y;
    row.at<float>(0, 2) = w;
    row.at<float>(0, 3) = h;
    row.at<float>(0, 4) = x + 0.30f * w;
    row.at<float>(0, 5) = y + 0.38f * h;
    row.at<float>(0, 6) = x + 0.70f * w;
    row.at<float>(0, 7) = y + 0.38f * h;
    row.at<float>(0, 8) = x + 0.50f * w;
    row.at<float>(0, 9) = y + 0.58f * h;
    row.at<float>(0, 10) = x + 0.35f * w;
    row.at<float>(0, 11) = y + 0.76f * h;
    row.at<float>(0, 12) = x + 0.65f * w;
    row.at<float>(0, 13) = y + 0.76f * h;
    row.at<float>(0, 14) = score;
    return row;
}

struct WorkerContext {
    Config cfg;
    std::vector<ImageJob>* jobs = nullptr;
    std::vector<ImageResult>* results = nullptr;
    volatile LONG nextIndex = -1;
};

static std::string trim(const std::string& value) {
    size_t first = 0;
    while (first < value.size() && std::isspace(static_cast<unsigned char>(value[first]))) {
        ++first;
    }
    size_t last = value.size();
    while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) {
        --last;
    }
    return value.substr(first, last - first);
}

static std::string wideToUtf8(const wchar_t* value) {
    if (value == nullptr) {
        return std::string();
    }
    int needed = WideCharToMultiByte(CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return std::string();
    }
    std::string result(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value, -1, result.data(), needed, nullptr, nullptr);
    return result;
}

static std::wstring utf8ToWide(const std::string& value) {
    if (value.empty()) {
        return std::wstring();
    }
    int needed = MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, nullptr, 0);
    if (needed <= 1) {
        return std::wstring();
    }
    std::wstring result(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, result.data(), needed);
    return result;
}

static std::wstring fullPathWide(const std::wstring& path) {
    DWORD needed = GetFullPathNameW(path.c_str(), 0, nullptr, nullptr);
    if (needed == 0) {
        return path;
    }
    std::wstring result(static_cast<size_t>(needed), L'\0');
    DWORD written = GetFullPathNameW(path.c_str(), needed, result.data(), nullptr);
    if (written == 0) {
        return path;
    }
    result.resize(static_cast<size_t>(written));
    return result;
}

static bool isRelativeWide(const std::wstring& path) {
    if (path.empty()) {
        return true;
    }
    if (path.size() >= 2 && path[1] == L':') {
        return false;
    }
    if (path.size() >= 2 && path[0] == L'\\' && path[1] == L'\\') {
        return false;
    }
    return path[0] != L'\\' && path[0] != L'/';
}

static std::wstring parentPathWide(const std::wstring& path) {
    size_t pos = path.find_last_of(L"\\/");
    if (pos == std::wstring::npos) {
        return L".";
    }
    return path.substr(0, pos);
}

static std::string resolveRelativeToUtf8(const std::wstring& baseDir, const std::string& path) {
    std::wstring widePath = utf8ToWide(path);
    std::wstring combined = isRelativeWide(widePath) ? (baseDir + L"\\" + widePath) : widePath;
    return wideToUtf8(fullPathWide(combined).c_str());
}

static std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

static bool fileExists(const std::string& path) {
    DWORD attrs = GetFileAttributesW(utf8ToWide(path).c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

static std::vector<unsigned char> readBinaryFile(const std::string& path) {
    HANDLE file = CreateFileW(
        utf8ToWide(path).c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 0) {
        CloseHandle(file);
        throw std::runtime_error("Cannot get file size: " + path);
    }
    if (size.QuadPart > static_cast<LONGLONG>(std::numeric_limits<DWORD>::max())) {
        CloseHandle(file);
        throw std::runtime_error("File is too large: " + path);
    }

    std::vector<unsigned char> bytes(static_cast<size_t>(size.QuadPart));
    DWORD read = 0;
    BOOL ok = bytes.empty() || ReadFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &read, nullptr);
    CloseHandle(file);
    if (!ok || read != bytes.size()) {
        throw std::runtime_error("Cannot read file: " + path);
    }
    return bytes;
}

static std::string readTextFileUtf8(const std::string& path) {
    std::vector<unsigned char> bytes = readBinaryFile(path);
    if (bytes.size() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF) {
        return std::string(bytes.begin() + 3, bytes.end());
    }
    return std::string(bytes.begin(), bytes.end());
}

static std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool inQuotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char ch = line[i];
        if (ch == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                current.push_back('"');
                ++i;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (ch == ',' && !inQuotes) {
            fields.push_back(trim(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(trim(current));
    return fields;
}

static std::vector<ImageJob> loadGalleryJobs(const std::string& csvPath) {
    std::vector<ImageJob> jobs;
    if (!fileExists(csvPath)) {
        return jobs;
    }

    std::string csvContent = readTextFileUtf8(csvPath);
    std::istringstream input(csvContent);
    std::wstring base = parentPathWide(fullPathWide(utf8ToWide(csvPath)));
    std::string line;
    int lineNo = 0;
    while (std::getline(input, line)) {
        ++lineNo;
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') {
            continue;
        }
        std::vector<std::string> fields = splitCsvLine(t);
        if (fields.size() < 2 || lower(fields[0]) == "name") {
            continue;
        }

        std::string name = trim(fields[0]);
        std::string imagePath = trim(fields[1]);
        if (name.empty() || imagePath.empty()) {
            std::cerr << "Skip gallery line " << lineNo << ": empty name or image path.\n";
            continue;
        }

        ImageJob job;
        job.path = resolveRelativeToUtf8(base, imagePath);
        job.personName = name;
        job.tag = "gallery";
        job.isGallery = true;
        jobs.push_back(job);
    }
    return jobs;
}

static cv::Mat readImageChecked(const std::string& path) {
    std::vector<unsigned char> bytes = readBinaryFile(path);
    if (bytes.empty()) {
        throw std::runtime_error("Image file is empty: " + path);
    }
    cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("Cannot decode image: " + path);
    }
    return image;
}

static double resizeForProcessing(cv::Mat& image, int maxSide) {
    if (maxSide <= 0) {
        return 1.0;
    }
    int side = std::max(image.cols, image.rows);
    if (side <= maxSide) {
        return 1.0;
    }
    double scale = static_cast<double>(maxSide) / static_cast<double>(side);
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    image = resized;
    return scale;
}

static ImageResult processOneImage(
    const ImageJob& job,
    const Config& cfg,
    cv::CascadeClassifier& haar,
    cv::Ptr<cv::FaceRecognizerSF>& recognizer) {
    ImageResult result;
    result.job = job;

    result.image = readImageChecked(job.path);
    result.resizeScale = resizeForProcessing(result.image, cfg.maxSide);

    std::vector<cv::Rect> boxes;
    cv::Mat gray;
    cv::cvtColor(result.image, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);
    haar.detectMultiScale(
        gray,
        boxes,
        cfg.haarScale,
        cfg.haarNeighbors,
        0,
        cv::Size(cfg.haarMinSize, cfg.haarMinSize));

    if (boxes.empty()) {
        return result;
    }

    for (const cv::Rect& box : boxes) {
        cv::Mat faceRow = makeFaceRowFromBox(box, 0.999f);
        cv::Mat aligned;
        cv::Mat feature;
        recognizer->alignCrop(result.image, faceRow, aligned);
        recognizer->feature(aligned, feature);

        FaceRecord face;
        face.index = static_cast<int>(result.faces.size());
        face.bbox = cv::Rect(
            cvRound(faceRow.at<float>(0, 0)),
            cvRound(faceRow.at<float>(0, 1)),
            cvRound(faceRow.at<float>(0, 2)),
            cvRound(faceRow.at<float>(0, 3)));
        if (faceRow.cols > 14) {
            face.detScore = faceRow.at<float>(0, 14);
        }
        face.feature = feature.clone();
        result.faces.push_back(face);
    }
    suppressDuplicateFaces(result.faces, 0.40);
    return result;
}

static DWORD WINAPI workerProc(LPVOID data) {
    WorkerContext* ctx = static_cast<WorkerContext*>(data);
    try {
        cv::CascadeClassifier haar;
        if (!haar.load(ctx->cfg.haarModel)) {
            throw std::runtime_error("Cannot load Haar cascade: " + ctx->cfg.haarModel);
        }

        cv::Ptr<cv::FaceRecognizerSF> recognizer = cv::FaceRecognizerSF::create(
            ctx->cfg.recognizerModel,
            "",
            cv::dnn::DNN_BACKEND_OPENCV,
            cv::dnn::DNN_TARGET_CPU);

        while (true) {
            LONG index = InterlockedIncrement(&ctx->nextIndex);
            if (index < 0 || index >= static_cast<LONG>(ctx->jobs->size())) {
                break;
            }
            try {
                (*ctx->results)[static_cast<size_t>(index)] =
                    processOneImage((*ctx->jobs)[static_cast<size_t>(index)], ctx->cfg, haar, recognizer);
            } catch (const std::exception& ex) {
                ImageResult failed;
                failed.job = (*ctx->jobs)[static_cast<size_t>(index)];
                failed.error = ex.what();
                (*ctx->results)[static_cast<size_t>(index)] = failed;
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "Worker startup failed: " << ex.what() << "\n";
        return 2;
    }
    return 0;
}

static std::vector<ImageResult> runJobs(const std::vector<ImageJob>& jobs, const Config& cfg) {
    std::vector<ImageResult> results(jobs.size());
    if (jobs.empty()) {
        return results;
    }

    WorkerContext ctx;
    ctx.cfg = cfg;
    ctx.jobs = const_cast<std::vector<ImageJob>*>(&jobs);
    ctx.results = &results;
    ctx.nextIndex = -1;

    int threadCount = std::max(1, std::min(cfg.threads, static_cast<int>(jobs.size())));
    std::vector<HANDLE> handles;
    handles.reserve(static_cast<size_t>(threadCount));
    for (int i = 0; i < threadCount; ++i) {
        HANDLE handle = CreateThread(nullptr, 0, workerProc, &ctx, 0, nullptr);
        if (!handle) {
            throw std::runtime_error("CreateThread failed.");
        }
        handles.push_back(handle);
    }

    WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(), TRUE, INFINITE);
    for (HANDLE handle : handles) {
        CloseHandle(handle);
    }
    return results;
}

static std::string labelForScore(const std::string& name, double score, double threshold) {
    std::ostringstream ss;
    if (name.empty() || score < threshold) {
        ss << "Unknown";
    } else {
        ss << name << " (" << std::fixed << std::setprecision(3) << score << ")";
    }
    return ss.str();
}

static double cosineMatchWithRecognizer(
    const cv::Ptr<cv::FaceRecognizerSF>& recognizer,
    const cv::Mat& a,
    const cv::Mat& b) {
    return recognizer->match(a, b, cv::FaceRecognizerSF::FR_COSINE);
}

static void classifyFaces(
    ImageResult& result,
    const std::vector<KnownFace>& gallery,
    const Config& cfg,
    cv::Ptr<cv::FaceRecognizerSF>& matcher) {
    for (FaceRecord& face : result.faces) {
        double bestScore = -1.0;
        std::string bestName;
        for (const KnownFace& known : gallery) {
            double score = cosineMatchWithRecognizer(matcher, face.feature, known.feature);
            if (score > bestScore) {
                bestScore = score;
                bestName = known.name;
            }
        }
        face.labelScore = bestScore;
        face.label = bestScore >= cfg.matchThreshold ? bestName : "Unknown";
    }
}

static std::vector<PairMatch> matchImages(
    const ImageResult& a,
    const ImageResult& b,
    const Config& cfg,
    cv::Ptr<cv::FaceRecognizerSF>& matcher) {
    std::vector<PairMatch> all;
    for (const FaceRecord& fa : a.faces) {
        for (const FaceRecord& fb : b.faces) {
            PairMatch pm;
            pm.face1 = fa.index;
            pm.face2 = fb.index;
            pm.score = cosineMatchWithRecognizer(matcher, fa.feature, fb.feature);
            all.push_back(pm);
        }
    }

    std::sort(all.begin(), all.end(), [](const PairMatch& x, const PairMatch& y) {
        return x.score > y.score;
    });

    std::vector<PairMatch> chosen;
    std::vector<bool> usedA(a.faces.size(), false);
    std::vector<bool> usedB(b.faces.size(), false);
    for (const PairMatch& pm : all) {
        if (pm.score < cfg.matchThreshold) {
            break;
        }
        if (!usedA[static_cast<size_t>(pm.face1)] && !usedB[static_cast<size_t>(pm.face2)]) {
            chosen.push_back(pm);
            usedA[static_cast<size_t>(pm.face1)] = true;
            usedB[static_cast<size_t>(pm.face2)] = true;
        }
    }
    return chosen;
}

static void drawAnnotatedImage(
    const ImageResult& result,
    const std::string& outPath,
    const std::string& prefix,
    const std::map<int, int>& matchedIds) {
    if (result.image.empty()) {
        return;
    }
    cv::Mat annotated = result.image.clone();
    for (const FaceRecord& face : result.faces) {
        auto it = matchedIds.find(face.index);
        bool matched = it != matchedIds.end();
        cv::Scalar color = matched ? cv::Scalar(45, 220, 45) : cv::Scalar(60, 60, 230);
        cv::rectangle(annotated, face.bbox, color, 2);

        std::ostringstream label;
        label << prefix << face.index;
        if (matched) {
            label << " M" << it->second;
        }
        if (!face.label.empty()) {
            label << " " << face.label;
        }

        int baseLine = 0;
        cv::Size textSize = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseLine);
        int x = std::max(0, face.bbox.x);
        int y = std::max(textSize.height + 4, face.bbox.y - 4);
        cv::rectangle(
            annotated,
            cv::Rect(x, y - textSize.height - 4, textSize.width + 6, textSize.height + baseLine + 6),
            color,
            cv::FILLED);
        cv::putText(
            annotated,
            label.str(),
            cv::Point(x + 3, y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(255, 255, 255),
            1,
            cv::LINE_AA);
    }
    std::vector<unsigned char> encoded;
    if (!cv::imencode(".jpg", annotated, encoded)) {
        throw std::runtime_error("Cannot encode annotated image: " + outPath);
    }

    HANDLE file = CreateFileW(
        utf8ToWide(outPath).c_str(),
        GENERIC_WRITE,
        0,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Cannot write annotated image: " + outPath);
    }
    DWORD written = 0;
    BOOL ok = WriteFile(file, encoded.data(), static_cast<DWORD>(encoded.size()), &written, nullptr);
    CloseHandle(file);
    if (!ok || written != encoded.size()) {
        throw std::runtime_error("Cannot finish annotated image: " + outPath);
    }
}

static void ensureParentDir(const std::string& filePath) {
    fs::path p(filePath);
    if (!p.parent_path().empty()) {
        fs::create_directories(p.parent_path());
    }
}

static void ensureDir(const std::string& dirPath) {
    if (!dirPath.empty()) {
        fs::create_directories(fs::path(dirPath));
    }
}

static std::string joinPath(const std::string& dir, const std::string& fileName) {
    return (fs::path(dir) / fileName).string();
}

static std::vector<KnownFace> collectKnownFaces(const std::vector<ImageResult>& galleryResults) {
    std::vector<KnownFace> gallery;
    for (const ImageResult& result : galleryResults) {
        if (!result.error.empty()) {
            continue;
        }
        for (const FaceRecord& face : result.faces) {
            KnownFace known;
            known.name = result.job.personName;
            known.path = result.job.path;
            known.faceIndex = face.index;
            known.feature = face.feature.clone();
            gallery.push_back(known);
        }
    }
    return gallery;
}

static void writeReport(
    const Config& cfg,
    const ImageResult& img1,
    const ImageResult& img2,
    const std::vector<ImageResult>& galleryResults,
    const std::vector<KnownFace>& gallery,
    const std::vector<PairMatch>& matches,
    double elapsedSec) {
    ensureParentDir(cfg.outReport);
    std::ofstream out(cfg.outReport);
    if (!out) {
        throw std::runtime_error("Cannot write report: " + cfg.outReport);
    }

    out << "\xEF\xBB\xBF";
    out << "FaceRecognition OpenCV report\n";
    out << "================================\n";
    out << "Target name placeholder: " << cfg.targetName << "\n";
    out << "Image 1: " << img1.job.path << "\n";
    out << "Image 2: " << img2.job.path << "\n";
    out << "Match threshold: " << std::fixed << std::setprecision(3) << cfg.matchThreshold << "\n";
    out << "Detector: Haar cascade\n";
    out << "Haar model: " << cfg.haarModel
        << ", scale=" << cfg.haarScale
        << ", neighbors=" << cfg.haarNeighbors
        << ", min_size=" << cfg.haarMinSize << "\n";
    out << "Threads: " << cfg.threads << "\n";
    out << "Elapsed seconds: " << std::fixed << std::setprecision(3) << elapsedSec << "\n\n";

    out << "Known gallery\n";
    out << "-------------\n";
    out << "CSV: " << cfg.galleryCsv << "\n";
    out << "Loaded face prototypes: " << gallery.size() << "\n";
    for (const ImageResult& result : galleryResults) {
        if (!result.error.empty()) {
            out << "[ERROR] " << result.job.personName << ", " << result.job.path << ": " << result.error << "\n";
        } else if (result.faces.empty()) {
            out << "[WARN] " << result.job.personName << ", " << result.job.path << ": no face detected\n";
        } else if (result.faces.size() > 1) {
            out << "[WARN] " << result.job.personName << ", " << result.job.path
                << ": " << result.faces.size() << " faces detected, all are used as prototypes\n";
        }
    }
    if (gallery.empty()) {
        out << "No known gallery face loaded. Pair matching still works; classification returns Unknown.\n";
    }
    out << "\n";

    auto writeImageFaces = [&](const char* title, const ImageResult& result) {
        out << title << "\n";
        out << std::string(title).assign(std::strlen(title), '-') << "\n";
        if (!result.error.empty()) {
            out << "ERROR: " << result.error << "\n\n";
            return;
        }
        out << "Detected faces: " << result.faces.size() << "\n";
        for (const FaceRecord& face : result.faces) {
            out << "Face " << face.index
                << " bbox=(" << face.bbox.x << "," << face.bbox.y << ","
                << face.bbox.width << "," << face.bbox.height << ")"
                << " det=" << std::fixed << std::setprecision(3) << face.detScore
                << " class=" << labelForScore(face.label, face.labelScore, cfg.matchThreshold)
                << "\n";
        }
        out << "\n";
    };

    writeImageFaces("Image 1 faces", img1);
    writeImageFaces("Image 2 faces", img2);

    out << "Same-person matches between the two images\n";
    out << "------------------------------------------\n";
    if (matches.empty()) {
        out << "No pair reached the threshold. These people are treated as different/unknown under current threshold.\n";
    } else {
        int matchNo = 0;
        for (const PairMatch& pm : matches) {
            const FaceRecord& f1 = img1.faces[static_cast<size_t>(pm.face1)];
            const FaceRecord& f2 = img2.faces[static_cast<size_t>(pm.face2)];
            out << "M" << matchNo++
                << ": image1 face " << pm.face1
                << " <-> image2 face " << pm.face2
                << ", cosine=" << std::fixed << std::setprecision(3) << pm.score
                << ", image1_class=" << f1.label
                << ", image2_class=" << f2.label
                << "\n";
        }
    }
    out << "\nAnnotated output directory: " << cfg.annotateDir << "\n";
}

static void printUsage() {
    std::cout
        << "Usage:\n"
        << "  FaceRecognition.exe match --image1 path --image2 path [options]\n\n"
        << "Required:\n"
        << "  --image1 PATH                 First input image, can contain many faces.\n"
        << "  --image2 PATH                 Second input image, can contain many faces.\n\n"
        << "Options:\n"
        << "  --name TEXT                   Placeholder/name for the person you want to mark.\n"
        << "  --gallery PATH                CSV: name,image_path. Default config/known_people.csv\n"
        << "  --threshold FLOAT             Cosine threshold. Default 0.363 for SFace.\n"
        << "  --threads INT                 Windows worker threads. Default 4.\n"
        << "  --out PATH                    Report path. Default out/match_report.txt\n"
        << "  --annotate-dir PATH           Annotated image output directory.\n"
        << "  --haar-model PATH             Haar cascade XML path.\n"
        << "  --haar-scale FLOAT            Haar detectMultiScale factor. Default 1.08\n"
        << "  --haar-neighbors INT          Haar minNeighbors. Default 3\n"
        << "  --haar-min-size INT           Haar minimum face size. Default 24\n"
        << "  --rec-model PATH              SFace ONNX path.\n"
        << "  --max-side INT                Resize largest side before inference. Default 1600, <=0 disables.\n";
}

static std::map<std::string, std::string> parseOptions(int argc, char** argv, int start) {
    std::map<std::string, std::string> options;
    for (int i = start; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0) {
            throw std::runtime_error("Unexpected argument: " + key);
        }
        if (i + 1 >= argc) {
            throw std::runtime_error("Missing value for argument: " + key);
        }
        options[key] = argv[++i];
    }
    return options;
}

static int parseIntOption(const std::map<std::string, std::string>& options, const std::string& key, int fallback) {
    auto it = options.find(key);
    if (it == options.end()) {
        return fallback;
    }
    return std::stoi(it->second);
}

static double parseDoubleOption(const std::map<std::string, std::string>& options, const std::string& key, double fallback) {
    auto it = options.find(key);
    if (it == options.end()) {
        return fallback;
    }
    return std::stod(it->second);
}

static std::string parseStringOption(
    const std::map<std::string, std::string>& options,
    const std::string& key,
    const std::string& fallback) {
    auto it = options.find(key);
    return it == options.end() ? fallback : it->second;
}

static Config loadConfig(const std::vector<std::string>& argv) {
    int argc = static_cast<int>(argv.size());
    if (argc < 2) {
        throw std::runtime_error("Missing mode.");
    }
    std::string mode = lower(argv[1]);
    if (mode == "-h" || mode == "--help" || mode == "help") {
        printUsage();
        std::exit(0);
    }
    if (mode != "match") {
        throw std::runtime_error("Unsupported mode: " + mode);
    }

    std::vector<char*> rawArgv;
    rawArgv.reserve(argv.size());
    for (const std::string& arg : argv) {
        rawArgv.push_back(const_cast<char*>(arg.c_str()));
    }
    std::map<std::string, std::string> options = parseOptions(argc, rawArgv.data(), 2);
    Config cfg;
    cfg.image1 = parseStringOption(options, "--image1", "");
    cfg.image2 = parseStringOption(options, "--image2", "");
    cfg.targetName = parseStringOption(options, "--name", cfg.targetName);
    cfg.galleryCsv = parseStringOption(options, "--gallery", cfg.galleryCsv);
    cfg.haarModel = parseStringOption(options, "--haar-model", cfg.haarModel);
    cfg.recognizerModel = parseStringOption(options, "--rec-model", cfg.recognizerModel);
    cfg.outReport = parseStringOption(options, "--out", cfg.outReport);
    cfg.annotateDir = parseStringOption(options, "--annotate-dir", cfg.annotateDir);
    cfg.haarScale = parseDoubleOption(options, "--haar-scale", cfg.haarScale);
    cfg.haarNeighbors = parseIntOption(options, "--haar-neighbors", cfg.haarNeighbors);
    cfg.haarMinSize = parseIntOption(options, "--haar-min-size", cfg.haarMinSize);
    cfg.maxSide = parseIntOption(options, "--max-side", cfg.maxSide);
    cfg.threads = parseIntOption(options, "--threads", cfg.threads);
    cfg.matchThreshold = parseDoubleOption(options, "--threshold", cfg.matchThreshold);

    if (cfg.image1.empty() || cfg.image2.empty()) {
        throw std::runtime_error("--image1 and --image2 are required.");
    }
    if (cfg.threads <= 0) {
        cfg.threads = 1;
    }
    return cfg;
}

static void validateModels(const Config& cfg) {
    if (!fileExists(cfg.haarModel)) {
        throw std::runtime_error("Haar cascade is missing: " + cfg.haarModel);
    }
    if (!fileExists(cfg.recognizerModel)) {
        throw std::runtime_error("Recognizer model is missing: " + cfg.recognizerModel);
    }
}

int wmain(int argc, wchar_t** wargv) {
    try {
        SetConsoleOutputCP(CP_UTF8);
        std::vector<std::string> argv;
        argv.reserve(static_cast<size_t>(argc));
        for (int i = 0; i < argc; ++i) {
            argv.push_back(wideToUtf8(wargv[i]));
        }
        Config cfg = loadConfig(argv);
        validateModels(cfg);

        auto begin = std::chrono::steady_clock::now();

        std::vector<ImageJob> jobs;
        ImageJob image1;
        image1.path = cfg.image1;
        image1.tag = "image1";
        jobs.push_back(image1);

        ImageJob image2;
        image2.path = cfg.image2;
        image2.tag = "image2";
        jobs.push_back(image2);

        std::vector<ImageJob> galleryJobs = loadGalleryJobs(cfg.galleryCsv);
        jobs.insert(jobs.end(), galleryJobs.begin(), galleryJobs.end());

        std::vector<ImageResult> allResults = runJobs(jobs, cfg);
        ImageResult img1 = allResults[0];
        ImageResult img2 = allResults[1];
        std::vector<ImageResult> galleryResults;
        for (size_t i = 2; i < allResults.size(); ++i) {
            galleryResults.push_back(allResults[i]);
        }

        std::vector<KnownFace> gallery = collectKnownFaces(galleryResults);
        cv::Ptr<cv::FaceRecognizerSF> matcher = cv::FaceRecognizerSF::create(
            cfg.recognizerModel,
            "",
            cv::dnn::DNN_BACKEND_OPENCV,
            cv::dnn::DNN_TARGET_CPU);

        classifyFaces(img1, gallery, cfg, matcher);
        classifyFaces(img2, gallery, cfg, matcher);
        std::vector<PairMatch> matches = matchImages(img1, img2, cfg, matcher);

        ensureDir(cfg.annotateDir);
        std::map<int, int> matchIds1;
        std::map<int, int> matchIds2;
        for (size_t i = 0; i < matches.size(); ++i) {
            matchIds1[matches[i].face1] = static_cast<int>(i);
            matchIds2[matches[i].face2] = static_cast<int>(i);
        }
        drawAnnotatedImage(img1, joinPath(cfg.annotateDir, "image1_annotated.jpg"), "A", matchIds1);
        drawAnnotatedImage(img2, joinPath(cfg.annotateDir, "image2_annotated.jpg"), "B", matchIds2);

        auto end = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(end - begin).count();

        writeReport(cfg, img1, img2, galleryResults, gallery, matches, elapsed);

        std::cout << "Done.\n";
        std::cout << "Report: " << cfg.outReport << "\n";
        std::cout << "Annotated images: " << cfg.annotateDir << "\n";
        std::cout << "Matched same-person pairs: " << matches.size() << "\n";
        for (const PairMatch& pm : matches) {
            std::cout << "  image1 face " << pm.face1
                      << " <-> image2 face " << pm.face2
                      << ", cosine=" << std::fixed << std::setprecision(3) << pm.score
                      << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n\n";
        printUsage();
        return 1;
    }
}
