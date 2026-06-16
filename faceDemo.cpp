#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <stdio.h>

#define DETECT_MODEL    "face_detection_yunet_2023mar.onnx"
#define RECOG_MODEL     "face_recognition_sface_2021dec.onnx"
#define MY_PHOTO        "1.jpg"
#define GROUP_PHOTO     "group_photo.jpg"

// cosine similarity threshold (0.5 ~ 0.7 recommended)
#define THRESHOLD       0.5f

int main()
{
    setbuf(stdout, NULL);

    // 1. Load YuNet face detector
    cv::Ptr<cv::FaceDetectorYN> detector = cv::FaceDetectorYN::create(
        DETECT_MODEL, "", cv::Size(320, 320), 0.6f, 0.3f, 5000);
    if (detector.empty())
    {
        printf("Error: Load detector failed!\n");
        return -1;
    }

    // 2. Load SFace face recognizer
    cv::Ptr<cv::FaceRecognizerSF> recognizer = cv::FaceRecognizerSF::create(RECOG_MODEL, "");
    if (recognizer.empty())
    {
        printf("Error: Load recognizer failed!\n");
        return -1;
    }

    // ===================== Process reference photo =====================
    cv::Mat myImg = cv::imread(MY_PHOTO);
    if (myImg.empty())
    {
        printf("Error: Cannot load %s\n", MY_PHOTO);
        return -1;
    }

    cv::Mat myDets;
    detector->setInputSize(myImg.size());
    detector->detect(myImg, myDets);

    if (myDets.empty() || myDets.rows <= 0)
    {
        printf("Error: No face detected in my photo!\n");
        return -1;
    }
    printf("Detected 1 face in my photo\n");

    // Align and crop face using 5-point landmarks
    cv::Mat myAlignedFace;
    recognizer->alignCrop(myImg, myDets.row(0), myAlignedFace);

    // Extract reference feature
    cv::Mat myFeature;
    try
    {
        recognizer->feature(myAlignedFace, myFeature);
        // CRITICAL: clone() to break data sharing with DNN internal output blob.
        // net.forward() -> OutputArray::assign() uses shallow Mat copy (*(Mat*)obj = m),
        // so the returned feature shares data with the network's internal buffer.
        // Without clone(), subsequent forward() calls will overwrite this data.
        myFeature = myFeature.clone();
    }
    catch (cv::Exception& e)
    {
        printf("Error: Extract feature failed: %s\n", e.what());
        return -1;
    }
    printf("Reference feature extracted (norm=%.4f)\n", cv::norm(myFeature));

    // ===================== Process group photo =====================
    cv::Mat groupImg = cv::imread(GROUP_PHOTO);
    if (groupImg.empty())
    {
        printf("Error: Cannot load %s\n", GROUP_PHOTO);
        return -1;
    }

    cv::Mat groupDets;
    detector->setInputSize(groupImg.size());
    detector->detect(groupImg, groupDets);

    if (groupDets.empty() || groupDets.rows <= 0)
    {
        printf("Warning: No face in group photo\n");
        cv::imshow("Result", groupImg);
        cv::waitKey(0);
        return 0;
    }

    int faceNum = groupDets.rows;
    printf("Detected %d faces in group photo\n", faceNum);

    double bestSim = -1.0;
    int bestIdx = -1;

    for (int i = 0; i < faceNum; i++)
    {
        float* gFace = groupDets.ptr<float>(i);
        float fx = gFace[0];
        float fy = gFace[1];
        float fw = gFace[2];
        float fh = gFace[3];

        // Align and crop current face
        cv::Mat alignedFace;
        cv::Mat currFeature;
        double sim = 0.0;
        try
        {
            recognizer->alignCrop(groupImg, groupDets.row(i), alignedFace);
            recognizer->feature(alignedFace, currFeature);
            // Clone to prevent data sharing with DNN internal buffer
            // (same reason as above; also prevents match()'s in-place normalize
            //  from modifying the shared buffer)
            currFeature = currFeature.clone();

            sim = recognizer->match(currFeature, myFeature,
                                    cv::FaceRecognizerSF::FR_COSINE);
        }
        catch (cv::Exception& e)
        {
            printf("Warning: Skip face %d, reason: %s\n", i + 1, e.what());
            continue;
        }

        printf("Face %2d  similarity: %.4f\n", i + 1, sim);

        if (sim > bestSim) { bestSim = sim; bestIdx = i; }

        // Draw bounding box
        cv::Rect drawRect((int)fx, (int)fy, (int)fw, (int)fh);
        if (sim >= THRESHOLD)
        {
            cv::rectangle(groupImg, drawRect, cv::Scalar(0, 255, 0), 2);
            char label[64];
            snprintf(label, sizeof(label), "MATCH %.2f", sim);
            cv::putText(groupImg, label, cv::Point(drawRect.x, drawRect.y - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
        }
        else
        {
            cv::rectangle(groupImg, drawRect, cv::Scalar(0, 0, 255), 1);
        }
    }

    printf("\nBest match: Face %d (cosine similarity = %.4f)\n", bestIdx + 1, bestSim);

    // Save and display result
    cv::imwrite("result.jpg", groupImg);
    printf("Result saved to result.jpg\n");

    cv::namedWindow("Face Recognition", cv::WINDOW_NORMAL);
    cv::imshow("Face Recognition", groupImg);
    cv::waitKey(0);
    cv::destroyAllWindows();

    return 0;
}
