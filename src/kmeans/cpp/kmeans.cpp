#include <random>
#include <cmath>
#include <opencv2/opencv.hpp>
#include "kmeans.hpp"

using namespace std;
using namespace cv;

struct Centroid {
    Mat centroid;
    std::vector<Mat> assigned_points;

    Centroid(int descriptor_dim) {
        this->centroid = Mat(1, descriptor_dim, CV_32F);
        cv::randu(centroid, cv::Scalar::all(0), cv::Scalar::all(255));
    }

    Centroid(vector<Mat> descriptors) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis1(0, descriptors.size() - 1);
        int random_mat_idx = dis1(gen); // random Mat

        // random descriptor
        std::uniform_int_distribution<> dis2(0, descriptors[random_mat_idx].rows - 1);
        int descriptor_idx = dis2(gen);
        int rows =  descriptors[random_mat_idx].rows;
        this->centroid = descriptors[random_mat_idx].row(descriptor_idx);
    }

    ~Centroid() = default;

    void calculate_new_centroid() {
        int num_points = assigned_points.size();
        if (num_points > 0) {
            Mat sum_points = Mat::zeros(1, centroid.cols, centroid.type());
            for (auto &point: assigned_points) {
                sum_points += point;
            }
            sum_points /= num_points;
            centroid = sum_points;
        }
        assigned_points.clear();  // Removes all elements
    }
};

double euclidian_distance(Mat descriptor, Mat centroid) {
    /** 128 x 1 vector
     **
     **/
    double distance;
    double total_distance = 0;
    for (int col = 0; col < descriptor.cols; col++) {
        distance = centroid.at<float>(0, col) - descriptor.at<float>(0, col);
        total_distance += distance * distance;;
    }
    total_distance = sqrt(total_distance);
    return total_distance;
}

cv::Mat ipb::kMeans(const std::vector<cv::Mat> &descriptors, int k, int max_iter) {
    const int descriptor_dim = descriptors.front().cols;

    std::vector<Centroid> centroids;
    for (int i = 0; i < k; i++) {
        Centroid centroid = Centroid(descriptors);
        centroids.emplace_back(centroid);
    }

    for (int iter = 0; iter < max_iter; iter++) {
        for (auto &descriptor: descriptors) {
            for (int row_index = 0; row_index < descriptor.rows; row_index++) {
                Mat keypoint = descriptor.row(row_index);
                int smallest_centroid_index = 0;
                double smallest_distance = HUGE_VAL;
                for (int centroid_index = 0; centroid_index < centroids.size(); centroid_index++) {
                    double distance = euclidian_distance(keypoint, centroids[centroid_index].centroid);
                    if (distance < smallest_distance) {
                        smallest_distance = distance;
                        smallest_centroid_index = centroid_index;
                    }
                }
                centroids[smallest_centroid_index].assigned_points.push_back(keypoint);
            }
        }
    }

    Mat clusters(k, descriptor_dim, CV_32F);
    for (int i = 0; i < k; i++) {
        centroids[i].centroid.copyTo(clusters.row(i));
    }
    return clusters;
}

