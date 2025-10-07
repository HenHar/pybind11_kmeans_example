## Pybind11: C++ code in Python on the example of k-means

This repository explores the use of pybind11 to include C++ code as a Python module.  
It compares the runtimes of a naive custom k-means implementation python code and C++ version included with pybind11 as a python module (cppKMeans.cpython-313-x86_64-linux-gnu.so (compiled for linux)).  
The k-means implementations is based on assignment 7 of the [Modern C++ Course for Computer Vision](https://github.com/HenHar/Modern-Cpp-For-Computer-Vision).  
Additionally, different kmeans implementations from scikit-learn, OpenCV, or optimized version with numba or numpy are compared.

Included kmeans implementations:
- custom_pybind_cpp: A custom kmeans implementation in C++ exposed to Python via pybind11
- custom_python: Same implementation in python
- numba: A JIT-compiled, loop-optimized version using Numba for speed.
- sklearn: scikit-learn’s highly optimized KMeans.
- vectorized: A NumPy broadcasting/vectorized implementation in python
- opencv_python: OpenCV’s K-Means via the cv2 Python API.
- opencv_pybind_cpp: OpenCV’s C++ kmeans called through the pybind11

![screenshot](images/benchmark_results_k32_factors_fastest.png)


![screenshot](images/benchmark_results.png)


Pybind11 Module:
Compiled for linux.
cppKMeans.cpython-313-x86_64-linux-gnu.so
