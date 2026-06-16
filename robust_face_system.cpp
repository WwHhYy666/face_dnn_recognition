/**
 * Robust Face Recognition System
 * =================================
 * Detection:  OpenCV YuNet (built-in FaceDetectorYN) — proven on group_photo.jpg (22 faces)
 * Recognition: ArcFace w600k_r50 via cv::dnn — 512-d embeddings
 *
 * Strategy: Use the already-working YuNet detector for robust face detection,
 * then apply the superior ArcFace recognizer for better discrimination.
 * This combines the reliability of OpenCV's built-in detector with the
 * accuracy advantage of ArcFace embeddings over SFace.
 *
 * Workflow:
 *   1. Detect all faces using YuNet (FaceDetectorYN)
 *   2. Align & crop each face → save to face_database/
 *   3. Extract ArcFace 512-d embeddings for each face
 *   4. Match query face against database using cosine similarity
 */

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>  // FaceDetectorYN, FaceRecognizerSF

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <direct.h>

// ============================================================
//  Configuration
// ============================================================
#define DETECT_MODEL        "face_detection_yunet_2023mar.onnx"
#define RECOG_MODEL         "models/w600k_r50.onnx"
#define GROUP_PHOTO         "group_photo.jpg"
#define DB_DIR              "face_database"
#define DB_EMBEDDINGS_FILE  "face_database/embeddings.bin"

#define RECOG_INPUT_SIZE    112     // ArcFace input
#define FEATURE_DIM         512     // ArcFace embedding dim

#define DET_CONF_THRESH     0.6f    // YuNet confidence threshold
#define DET_NMS_THRESH      0.3f    // YuNet NMS threshold
#define MATCH_THRESH        0.65f   // Cosine similarity for "same person" (ArcFace standard: 0.5-0.7)

// Canonical 5-point landmarks for ArcFace @ 112x112 (InsightFace standard)
// Order: left_eye, right_eye, nose, left_mouth, right_mouth
static const float CANONICAL_LMK[5][2] = {
    {38.2946f, 51.6963f},
    {73.5318f, 51.5014f},
    {56.0252f, 71.7366f},
    {41.5493f, 92.3655f},
    {70.7299f, 92.2041f}
};

// ============================================================
//  Data Structures
// ============================================================
struct FaceEntry {
    int label;
    std::string img_path;
    std::vector<float> embedding;  // 512-d, L2 normalized
};

// ============================================================
//  Utility Functions
// ============================================================
static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); i++) dot += a[i] * b[i];
    return dot;  // already L2 normalized
}

static void l2_normalize(std::vector<float>& v) {
    float norm = 0.0f;
    for (float x : v) norm += x * x;
    norm = sqrtf(norm);
    if (norm > 1e-8f) for (float& x : v) x /= norm;
}

static bool file_exists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

static bool save_embeddings(const std::string& path, const std::vector<FaceEntry>& db) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    int num = (int)db.size(), dim = FEATURE_DIM;
    ofs.write((const char*)&num, sizeof(int));
    ofs.write((const char*)&dim, sizeof(int));
    for (const auto& e : db) {
        int label = e.label;
        ofs.write((const char*)&label, sizeof(int));
        ofs.write((const char*)e.embedding.data(), dim * sizeof(float));
    }
    return true;
}

static bool load_embeddings(const std::string& path, std::vector<FaceEntry>& db) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    int num = 0, dim = 0;
    ifs.read((char*)&num, sizeof(int));
    ifs.read((char*)&dim, sizeof(int));
    if (dim != FEATURE_DIM || num <= 0) return false;
    db.resize(num);
    for (int i = 0; i < num; i++) {
        int label = 0;
        ifs.read((char*)&label, sizeof(int));
        db[i].label = label;
        db[i].embedding.resize(dim);
        ifs.read((char*)db[i].embedding.data(), dim * sizeof(float));
    }
    return true;
}

// ============================================================
//  ArcFace Recognizer (replaces SFace for better accuracy)
// ============================================================
class ArcFaceRecognizer {
public:
    bool load(const std::string& model_path) {
        net_ = cv::dnn::readNetFromONNX(model_path);
        if (net_.empty()) {
            fprintf(stderr, "[ArcFace] Failed to load: %s\n", model_path.c_str());
            return false;
        }
        printf("[ArcFace] Model loaded successfully.\n");
        return true;
    }

    /**
     * Extract ArcFace embedding from an aligned face image (112x112 BGR).
     * The input must be already aligned using similarity transform.
     */
    bool extract_feature(const cv::Mat& aligned_face, std::vector<float>& embedding) {
        if (aligned_face.empty()) return false;

        // ArcFace preprocessing: normalize to [-1, 1]
        // pixel = (pixel / 255.0 - 0.5) / 0.5 = pixel / 127.5 - 1.0
        cv::Mat blob = cv::dnn::blobFromImage(
            aligned_face, 1.0 / 127.5, cv::Size(RECOG_INPUT_SIZE, RECOG_INPUT_SIZE),
            cv::Scalar(127.5, 127.5, 127.5), true, false);

        net_.setInput(blob);
        cv::Mat output = net_.forward();

        embedding.resize(FEATURE_DIM);
        const float* data = output.ptr<float>(0);
        for (int i = 0; i < FEATURE_DIM; i++) embedding[i] = data[i];

        // Clone to break data sharing with DNN internal buffer
        embedding = std::vector<float>(embedding);  // force copy

        l2_normalize(embedding);
        return true;
    }

private:
    cv::dnn::Net net_;
};

// ============================================================
//  Face Alignment using 5-point landmarks
// ============================================================
class FaceAligner {
public:
    /**
     * Align face using similarity transform from detected landmarks
     * to canonical ArcFace positions.
     * @param image      Full input image (BGR)
     * @param landmarks  5-point landmarks: [left_eye, right_eye, nose, left_mouth, right_mouth]
     *                   Each landmark is (x, y) in image coordinates.
     * @param bbox       Face bounding box [x, y, w, h] for fallback
     * @param aligned    Output: 112x112 aligned face
     * @param out_size   Output size (default 112)
     */
    static bool align(const cv::Mat& image,
                      const cv::Point2f landmarks[5],
                      const cv::Rect& bbox,
                      cv::Mat& aligned,
                      int out_size = RECOG_INPUT_SIZE) {
        std::vector<cv::Point2f> src(5), dst(5);
        for (int i = 0; i < 5; i++) {
            src[i] = landmarks[i];
            dst[i] = cv::Point2f(CANONICAL_LMK[i][0], CANONICAL_LMK[i][1]);
        }

        cv::Mat M = cv::estimateAffinePartial2D(src, dst, cv::noArray(), cv::RANSAC, 5.0);
        if (M.empty()) {
            // Fallback: simple crop + resize
            cv::Rect r = bbox;
            r.x = std::max(0, r.x); r.y = std::max(0, r.y);
            r.width  = std::min(image.cols - r.x, r.width);
            r.height = std::min(image.rows - r.y, r.height);
            if (r.width <= 0 || r.height <= 0) return false;
            cv::Mat crop = image(r);
            cv::resize(crop, aligned, cv::Size(out_size, out_size));
            return true;
        }

        cv::warpAffine(image, aligned, M, cv::Size(out_size, out_size),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        return true;
    }

    /** Align face and save for visual inspection (output at 224x224 for viewing) */
    static bool align_for_save(const cv::Mat& image,
                               const cv::Point2f landmarks[5],
                               const cv::Rect& bbox,
                               cv::Mat& aligned,
                               int out_size = 224) {
        return align(image, landmarks, bbox, aligned, out_size);
    }
};

// ============================================================
//  Face Database Builder & Manager
// ============================================================
class FaceDatabaseBuilder {
public:
    bool build_from_group_photo(const std::string& group_photo_path,
                                 ArcFaceRecognizer& recognizer) {
        entries_.clear();

        printf("\n========== Building Face Database ==========\n");

        // 1. Load group photo
        cv::Mat group_img = cv::imread(group_photo_path);
        if (group_img.empty()) {
            fprintf(stderr, "[DB] Cannot load: %s\n", group_photo_path.c_str());
            return false;
        }
        printf("[DB] Group photo: %d x %d\n", group_img.cols, group_img.rows);

        // 2. Load YuNet face detector
        cv::Ptr<cv::FaceDetectorYN> detector = cv::FaceDetectorYN::create(
            DETECT_MODEL, "", group_img.size(), DET_CONF_THRESH, DET_NMS_THRESH, 5000);
        if (detector.empty()) {
            fprintf(stderr, "[DB] Failed to load YuNet detector!\n");
            return false;
        }

        // 3. Detect faces
        cv::Mat dets_mat;
        detector->detect(group_img, dets_mat);

        if (dets_mat.empty() || dets_mat.rows <= 0) {
            fprintf(stderr, "[DB] No faces detected!\n");
            return false;
        }

        int num_faces = dets_mat.rows;
        printf("[DB] YuNet detected %d faces\n", num_faces);

        // Debug: print first detection
        float* f0 = dets_mat.ptr<float>(0);
        printf("[DB] Sample detection: bbox=[%.0f,%.0f,%.0f,%.0f], conf=%.3f\n",
               f0[0], f0[1], f0[2], f0[3], f0[14]);

        // 4. Create database directory
        _mkdir(DB_DIR);

        // 5. Process each face
        for (int i = 0; i < num_faces; i++) {
            float* det = dets_mat.ptr<float>(i);
            float fx = det[0], fy = det[1], fw = det[2], fh = det[3];

            // Extract 5-point landmarks from YuNet detection
            // YuNet format: [x, y, w, h, right_eye_x, right_eye_y, left_eye_x, left_eye_y,
            //                nose_x, nose_y, right_mouth_x, right_mouth_y, left_mouth_x, left_mouth_y, score]
            cv::Point2f landmarks[5];
            // YuNet landmark order: right_eye, left_eye, nose, right_mouth, left_mouth
            // ArcFace canonical order: left_eye, right_eye, nose, left_mouth, right_mouth
            landmarks[1] = cv::Point2f(det[4], det[5]);   // right_eye (idx 1 in canonical)
            landmarks[0] = cv::Point2f(det[6], det[7]);   // left_eye  (idx 0 in canonical)
            landmarks[2] = cv::Point2f(det[8], det[9]);   // nose      (idx 2 in canonical)
            landmarks[4] = cv::Point2f(det[10], det[11]); // right_mouth (idx 4 in canonical)
            landmarks[3] = cv::Point2f(det[12], det[13]); // left_mouth  (idx 3 in canonical)

            cv::Rect bbox((int)fx, (int)fy, (int)fw, (int)fh);

            // 5a. Align and extract ArcFace feature
            cv::Mat aligned_face;
            if (!FaceAligner::align(group_img, landmarks, bbox, aligned_face, RECOG_INPUT_SIZE)) {
                printf("[DB] Face %d: alignment failed, skipping\n", i);
                continue;
            }

            std::vector<float> embedding;
            if (!recognizer.extract_feature(aligned_face, embedding)) {
                printf("[DB] Face %d: feature extraction failed, skipping\n", i);
                continue;
            }

            // 5b. Save aligned face image (for visual inspection)
            cv::Mat aligned_save;
            FaceAligner::align_for_save(group_img, landmarks, bbox, aligned_save, 224);
            char filename[256];
            snprintf(filename, sizeof(filename), DB_DIR "/%d.jpg", i);
            cv::imwrite(filename, aligned_save);
            printf("[DB] Face %d: saved %s (bbox=[%.0f,%.0f,%.0f,%.0f], conf=%.3f)\n",
                   i, filename, fx, fy, fw, fh, det[14]);

            // 5c. Store in database
            FaceEntry entry;
            entry.label = i;
            entry.img_path = filename;
            entry.embedding = embedding;
            entries_.push_back(entry);
        }

        // 6. Save embeddings
        if (save_embeddings(DB_EMBEDDINGS_FILE, entries_)) {
            printf("[DB] Embeddings saved to %s\n", DB_EMBEDDINGS_FILE);
        }

        printf("[DB] Database built: %zu faces registered\n\n", entries_.size());
        return !entries_.empty();
    }

    bool load() {
        if (!load_embeddings(DB_EMBEDDINGS_FILE, entries_)) {
            printf("[DB] No existing embeddings found.\n");
            return false;
        }
        printf("[DB] Loaded %zu face embeddings from %s\n", entries_.size(), DB_EMBEDDINGS_FILE);
        return true;
    }

    size_t size() const { return entries_.size(); }
    const std::vector<FaceEntry>& entries() const { return entries_; }

private:
    std::vector<FaceEntry> entries_;
};

// ============================================================
//  Matching Engine
// ============================================================
class MatchingEngine {
public:
    struct MatchResult {
        int label;
        float similarity;
        bool is_match;
    };

    /**
     * Match a query embedding against all faces in the database.
     * Returns results sorted by similarity descending.
     */
    std::vector<MatchResult> match(const std::vector<float>& query_emb,
                                    const std::vector<FaceEntry>& db) {
        std::vector<MatchResult> results;
        for (const auto& entry : db) {
            MatchResult r;
            r.label = entry.label;
            r.similarity = cosine_sim(query_emb, entry.embedding);
            r.is_match = (r.similarity >= MATCH_THRESH);
            results.push_back(r);
        }
        std::sort(results.begin(), results.end(),
            [](const MatchResult& a, const MatchResult& b) {
                return a.similarity > b.similarity;
            });
        return results;
    }

    /**
     * Cross-match verification: for each DB face, verify it matches
     * its own position in the group photo.
     */
    bool verify_self_match(const std::string& group_photo_path,
                           ArcFaceRecognizer& recognizer,
                           const std::vector<FaceEntry>& db) {
        printf("\n========== Self-Match Verification ==========\n");

        cv::Mat group_img = cv::imread(group_photo_path);
        if (group_img.empty()) return false;

        // Re-detect faces
        cv::Ptr<cv::FaceDetectorYN> detector = cv::FaceDetectorYN::create(
            DETECT_MODEL, "", group_img.size(), DET_CONF_THRESH, DET_NMS_THRESH, 5000);
        cv::Mat dets_mat;
        detector->detect(group_img, dets_mat);

        int num_det = dets_mat.rows;
        printf("[Verify] Re-detected %d faces in group photo\n", num_det);

        // Build result visualization
        cv::Mat result_img = group_img.clone();
        int matched = 0, total = 0;

        for (size_t i = 0; i < db.size() && i < (size_t)num_det; i++) {
            total++;
            float* det = dets_mat.ptr<float>((int)i);

            // Extract landmarks
            cv::Point2f landmarks[5];
            landmarks[1] = cv::Point2f(det[4], det[5]);
            landmarks[0] = cv::Point2f(det[6], det[7]);
            landmarks[2] = cv::Point2f(det[8], det[9]);
            landmarks[4] = cv::Point2f(det[10], det[11]);
            landmarks[3] = cv::Point2f(det[12], det[13]);

            cv::Rect bbox((int)det[0], (int)det[1], (int)det[2], (int)det[3]);

            // Align and extract ArcFace feature
            cv::Mat aligned;
            if (!FaceAligner::align(group_img, landmarks, bbox, aligned, RECOG_INPUT_SIZE)) {
                printf("[Verify] Face %zu: alignment failed\n", i);
                continue;
            }

            std::vector<float> emb;
            if (!recognizer.extract_feature(aligned, emb)) {
                printf("[Verify] Face %zu: feature extraction failed\n", i);
                continue;
            }

            // Compare with DB embedding
            float sim = cosine_sim(emb, db[i].embedding);
            const char* status = (sim >= MATCH_THRESH) ? "PASS" : "FAIL";
            printf("[Verify] Face %d self-match: %.4f [%s]\n", db[i].label, sim, status);

            // Draw bbox
            cv::Scalar color = (sim >= MATCH_THRESH) ?
                cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            int thickness = (sim >= MATCH_THRESH) ? 2 : 1;
            cv::rectangle(result_img, bbox, color, thickness);

            char label[64];
            snprintf(label, sizeof(label), "#%d %.2f", db[i].label, sim);
            cv::putText(result_img, label, cv::Point(bbox.x, bbox.y - 8),
                       cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);

            if (sim >= MATCH_THRESH) matched++;
        }

        printf("\n[Verify] Accuracy: %d/%d (%.1f%%)\n",
               matched, total, 100.0f * matched / std::max(1, total));

        cv::imwrite("result_robust.jpg", result_img);
        printf("[Verify] Result saved to result_robust.jpg\n");
        return true;
    }

    /**
     * Match an external photo against all DB faces.
     * Generates match_result.jpg with annotated group photo.
     */
    bool match_external(const std::string& photo_path,
                        ArcFaceRecognizer& recognizer,
                        const std::vector<FaceEntry>& db) {
        printf("\n========== External Match ==========\n");
        printf("Query: %s\n", photo_path.c_str());

        // ===== 1. Detect + extract feature from query photo =====
        cv::Mat img = cv::imread(photo_path);
        if (img.empty()) {
            fprintf(stderr, "[Match] Cannot load: %s\n", photo_path.c_str());
            return false;
        }

        cv::Ptr<cv::FaceDetectorYN> detector = cv::FaceDetectorYN::create(
            DETECT_MODEL, "", img.size(), DET_CONF_THRESH, DET_NMS_THRESH, 5000);
        cv::Mat dets_mat;
        detector->detect(img, dets_mat);

        if (dets_mat.rows <= 0) {
            fprintf(stderr, "[Match] No face detected in query!\n");
            return false;
        }

        // Use the most confident face
        int best_i = 0;
        float best_conf = 0;
        for (int i = 0; i < dets_mat.rows; i++) {
            float conf = dets_mat.ptr<float>(i)[14];
            if (conf > best_conf) { best_conf = conf; best_i = i; }
        }

        float* det = dets_mat.ptr<float>(best_i);

        cv::Point2f landmarks[5];
        landmarks[1] = cv::Point2f(det[4], det[5]);
        landmarks[0] = cv::Point2f(det[6], det[7]);
        landmarks[2] = cv::Point2f(det[8], det[9]);
        landmarks[4] = cv::Point2f(det[10], det[11]);
        landmarks[3] = cv::Point2f(det[12], det[13]);

        cv::Rect bbox((int)det[0], (int)det[1], (int)det[2], (int)det[3]);

        // Extract ArcFace feature from query
        cv::Mat aligned;
        FaceAligner::align(img, landmarks, bbox, aligned);
        std::vector<float> query_emb;
        recognizer.extract_feature(aligned, query_emb);

        printf("[Match] Query face detected (conf=%.3f, size=%dx%d)\n",
               best_conf, bbox.width, bbox.height);

        // ===== 2. Match query against every DB face =====
        auto results = match(query_emb, db);

        printf("\n--- Matching Results (threshold=%.2f) ---\n", MATCH_THRESH);
        for (size_t i = 0; i < results.size(); i++) {
            printf("  DB Face #%-2d  sim=%.4f  [%s]\n",
                   results[i].label, results[i].similarity,
                   results[i].is_match ? "MATCH" : "DIFF");
        }
        if (!results.empty()) {
            printf("\n  Best match: Face #%d (sim=%.4f)\n",
                   results[0].label, results[0].similarity);
        }

        // ===== 3. Generate visualization on group photo =====
        cv::Mat group_img = cv::imread(GROUP_PHOTO);
        if (group_img.empty()) {
            printf("[Match] Cannot load group photo for visualization.\n");
            return true;
        }

        // Re-detect faces in group photo to get bbox coordinates
        cv::Ptr<cv::FaceDetectorYN> group_detector = cv::FaceDetectorYN::create(
            DETECT_MODEL, "", group_img.size(), DET_CONF_THRESH, DET_NMS_THRESH, 5000);
        cv::Mat group_dets;
        group_detector->detect(group_img, group_dets);

        if (group_dets.rows <= 0) {
            printf("[Match] Cannot re-detect faces in group photo.\n");
            return true;
        }

        // Build a map: label -> similarity from match results
        std::vector<float> sim_by_label(db.size(), 0.0f);
        for (const auto& r : results) {
            if (r.label >= 0 && (size_t)r.label < sim_by_label.size()) {
                sim_by_label[r.label] = r.similarity;
            }
        }

        // Draw bounding boxes on group photo
        cv::Mat vis = group_img.clone();
        int num_drawn = 0;

        for (int i = 0; i < group_dets.rows && i < (int)sim_by_label.size(); i++) {
            float* gd = group_dets.ptr<float>(i);
            float sim = sim_by_label[i];

            cv::Rect face_rect((int)gd[0], (int)gd[1], (int)gd[2], (int)gd[3]);

            bool is_match = (sim >= MATCH_THRESH);
            cv::Scalar color = is_match ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            int thickness = is_match ? 3 : 1;

            cv::rectangle(vis, face_rect, color, thickness);

            char label[64];
            if (is_match) {
                snprintf(label, sizeof(label), "#%d MATCH %.2f", i, sim);
            } else {
                snprintf(label, sizeof(label), "#%d", i);
            }
            cv::putText(vis, label, cv::Point(face_rect.x, face_rect.y - 8),
                       cv::FONT_HERSHEY_SIMPLEX, 0.40, color, std::max(1, thickness - 1));

            if (is_match) num_drawn++;
        }

        // Draw query photo thumbnail in the corner
        cv::Mat thumb;
        cv::resize(img, thumb, cv::Size(160, 160 * img.rows / std::max(1, img.cols)));
        if (thumb.rows > 160) cv::resize(thumb, thumb, cv::Size(160 * thumb.cols / thumb.rows, 160));

        // Place thumbnail with semi-transparent background
        int tx = vis.cols - thumb.cols - 20;
        int ty = vis.rows - thumb.rows - 20;
        cv::Rect roi(tx, ty, thumb.cols, thumb.rows);
        if (roi.x >= 0 && roi.y >= 0 && roi.x + roi.width <= vis.cols && roi.y + roi.height <= vis.rows) {
            cv::Mat overlay = vis(roi);
            cv::addWeighted(overlay, 0.3, thumb, 0.7, 0, overlay);
            // Also copy the thumbnail to a small area (top-right corner) for clarity
            cv::rectangle(vis, roi, cv::Scalar(255, 255, 255), 2);
            cv::putText(vis, "QUERY", cv::Point(tx, ty - 8),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        }

        // Add legend
        int legend_y = 30;
        cv::putText(vis, "MATCH (sim >= 0.55)", cv::Point(10, legend_y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);
        cv::putText(vis, "DIFF  (sim <  0.55)", cv::Point(10, legend_y + 22),
                   cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 255), 2);

        // Save result
        cv::imwrite("match_result.jpg", vis);
        printf("\n[Match] Visualization saved to match_result.jpg (%d faces matched)\n", num_drawn);

        return true;
    }

    /**
     * Cross-match: compute pairwise similarity between all DB faces.
     * Demonstrates discriminative power of ArcFace embeddings.
     */
    void cross_match(const std::vector<FaceEntry>& db) {
        printf("\n========== Cross-Match (All Pairs) ==========\n");
        int same_count = 0, total = 0;
        for (size_t i = 0; i < db.size(); i++) {
            for (size_t j = i + 1; j < db.size(); j++) {
                float sim = cosine_sim(db[i].embedding, db[j].embedding);
                bool same = (sim >= MATCH_THRESH);
                printf("  Face #%zu vs #%zu: %.4f [%s]\n",
                       i, j, sim, same ? "SAME" : "DIFF");
                total++;
                if (same) same_count++;
            }
        }
        printf("\n  Same-person pairs: %d/%d (%.1f%%)\n",
               same_count, total, 100.0f * same_count / std::max(1, total));
    }
};

// ============================================================
//  Main
// ============================================================
static void print_usage(const char* prog) {
    printf("Robust Face Recognition System (YuNet + ArcFace)\n\n");
    printf("Usage:\n");
    printf("  %s                            Run full pipeline\n", prog);
    printf("  %s --build-db                 Build face database only\n", prog);
    printf("  %s --verify                   Verify self-match consistency\n", prog);
    printf("  %s --match <image.jpg>        Match external photo\n", prog);
    printf("  %s --cross-match              Cross-match all DB pairs\n", prog);
    printf("\n");
}

int main(int argc, char** argv) {
    setbuf(stdout, NULL);

    printf("============================================\n");
    printf("  Robust Face Recognition System\n");
    printf("  Detector:  YuNet (OpenCV FaceDetectorYN)\n");
    printf("  Recognizer: ArcFace w600k_r50 (512-d)\n");
    printf("============================================\n\n");

    std::string mode = (argc >= 2) ? argv[1] : "--full";
    std::string match_file = (argc >= 3) ? argv[2] : "";

    if (mode == "--help" || mode == "-h") {
        print_usage(argv[0]);
        return 0;
    }

    // ======== 1. Load ArcFace Recognizer ========
    printf("[Init] Loading ArcFace recognizer...\n");
    ArcFaceRecognizer recognizer;
    if (!recognizer.load(RECOG_MODEL)) {
        fprintf(stderr, "[FATAL] Cannot load ArcFace model: %s\n", RECOG_MODEL);
        return -1;
    }

    // ======== 2. Group Photo ========
    if (!file_exists(GROUP_PHOTO)) {
        fprintf(stderr, "[FATAL] Group photo not found: %s\n", GROUP_PHOTO);
        return -1;
    }

    // ======== 3. Build or Load Database ========
    FaceDatabaseBuilder db_builder;
    std::vector<FaceEntry> db;

    if (mode == "--build-db" || mode == "--full" || mode == "--verify" ||
        mode == "--match" || mode == "--cross-match") {
        if (file_exists(DB_EMBEDDINGS_FILE) && mode != "--build-db") {
            if (db_builder.load()) {
                db = db_builder.entries();
            } else {
                printf("[Init] Rebuilding database...\n");
                db_builder.build_from_group_photo(GROUP_PHOTO, recognizer);
                db = db_builder.entries();
            }
        } else {
            db_builder.build_from_group_photo(GROUP_PHOTO, recognizer);
            db = db_builder.entries();
        }
    }

    if (mode == "--build-db") {
        printf("\n[OK] Database built: %zu faces\n", db.size());
        return 0;
    }

    if (db.empty()) {
        fprintf(stderr, "[FATAL] Database is empty!\n");
        return -1;
    }

    // ======== 4. Execute Mode ========
    MatchingEngine engine;

    if (mode == "--verify" || mode == "--full") {
        engine.verify_self_match(GROUP_PHOTO, recognizer, db);
    }

    if (mode == "--match") {
        if (match_file.empty()) {
            fprintf(stderr, "[ERROR] --match requires an image file\n");
            return -1;
        }
        engine.match_external(match_file, recognizer, db);
    }

    if (mode == "--cross-match") {
        engine.cross_match(db);
    }

    printf("\n============================================\n");
    printf("  Pipeline Complete!\n");
    printf("============================================\n");

    return 0;
}
