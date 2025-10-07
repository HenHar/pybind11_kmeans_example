#include <random>
#include <cmath>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "kmeans.hpp"

// Helper function to convert numpy array to cv::Mat
cv::Mat numpy_to_mat(pybind11::array_t<float> input) {
    pybind11::buffer_info buf_info = input.request();
    cv::Mat mat(buf_info.shape[0], buf_info.shape[1], CV_32F, (float*)buf_info.ptr);
    return mat.clone(); // Make a copy to ensure memory safety
}

// Helper function to convert cv::Mat to numpy array
pybind11::array_t<float> mat_to_numpy(cv::Mat mat) {
    auto result = pybind11::array_t<float>(
            {mat.rows, mat.cols},  // shape
            {sizeof(float) * mat.cols, sizeof(float)}  // strides
        );

    pybind11::buffer_info buf = result.request();
    std::memcpy(buf.ptr, mat.data, sizeof(float) * mat.rows * mat.cols);
    return result;
}

// Wrapper function for Python that handles numpy arrays
pybind11::array_t<float> kmeans_wrapper(const std::vector<pybind11::array_t<float>>& descriptors_np, int k, int max_iter) {
    std::vector<cv::Mat> descriptors;
    // Convert numpy arrays to cv::Mat
    for (const auto& desc_np : descriptors_np) {
        descriptors.push_back(numpy_to_mat(desc_np));
    }
    // Call the actual kmeans function
    cv::Mat result = ipb::kMeans(descriptors, k, max_iter);
    // Convert result back to numpy array
    return mat_to_numpy(result);
}

pybind11::array_t<float> kmeans_opencv(const pybind11::array_t<float>& descriptors_np, int k, int max_iter) {
    cv::Mat descriptors = numpy_to_mat(descriptors_np);
    cv::Mat bestLabels;
    cv::TermCriteria criteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, max_iter, 0.1);
    int attempts = 1;
    int flags = cv::KMEANS_RANDOM_CENTERS;
    cv::Mat centers; // To store the cluster centers
    cv::kmeans(descriptors, k, bestLabels, criteria, attempts, flags, centers);
    return mat_to_numpy(centers);
}

// pybind11 module definition
PYBIND11_MODULE(cppKMeans, m) {
    m.doc() = "pybind11 kmeans plugin";

    // Expose the kmeans function
    m.def("kmeans", &kmeans_wrapper, "K-means clustering function",
          pybind11::arg("descriptors"), pybind11::arg("k"), pybind11::arg("max_iter") = 50);

    m.def("kmeans_opencv", &kmeans_opencv, "K-means clustering function",
          pybind11::arg("descriptors"), pybind11::arg("k"), pybind11::arg("max_iter") = 50);
}