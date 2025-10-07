import time
import numpy as np
import matplotlib.pyplot as plt
import csv
from typing import List, Dict

try:
    import cppKMeans
    HAS_CPP = True
except Exception:
    HAS_CPP = False
from src.kmeans.python.custom_kmeans import k_means
from src.kmeans.python.kmeans_libaries import (
    k_means_numba,
    k_means_sklearn,
    k_means_vectorized,
    k_means_opencv,
)


def make_data(k: int, points_per_cluster: int = 200, dim: int = 2, seed: int = 42) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    descriptors = []
    for i in range(k):
        loc = i * 10
        descriptor = rng.normal(loc=loc, scale=1.0, size=(points_per_cluster, dim)).astype(np.float32)
        descriptors.append(descriptor)
    return descriptors

def to_flat(descriptors: List[np.ndarray]) -> np.ndarray:
    return np.concatenate(descriptors, axis=0)

def time_call(fn, *args, repeats: int = 3, warmup: int = 1, **kwargs) -> float:
    # warmup
    for _ in range(warmup):
        try:
            fn(*args, **kwargs)
        except Exception:
            pass
    times = []
    for _ in range(repeats):
        start = time.time()
        fn(*args, **kwargs)
        times.append(time.time() - start)
    return float(np.median(times))

def benchmark(ks: List[int], max_iter: int = 50, points_per_cluster: int = 200) -> Dict[str, List[float]]:
    results = {
        'k': ks,
        'custom_pybind_cpp': [],
        'custom_python': [],
        'numba': [],
        'sklearn': [],
        'vectorized': [],
        'opencv_python': [],
        'opencv_pybind_cpp': [],
    }

    for k in ks:
        print(k)
        descriptors = make_data(k, points_per_cluster=points_per_cluster)
        flat = to_flat(descriptors)

        # cpp pybind expects list of matrices similar to python implementation
        if HAS_CPP:
            try:
                t = time_call(cppKMeans.kmeans, descriptors, k=k, max_iter=max_iter)
            except Exception:
                t = float('nan')
        else:
            t = float('nan')
        results['custom_pybind_cpp'].append(t)

        try:
            t = time_call(k_means, descriptors, k=k, max_iter=max_iter)
        except Exception:
            t = float('nan')
        results['custom_python'].append(t)

        try:
            t = time_call(k_means_numba, flat, k=k, max_iter=max_iter)
        except Exception:
            t = float('nan')
        results['numba'].append(t)

        try:
            t = time_call(k_means_sklearn, flat, k=k, max_iter=max_iter)
        except Exception:
            t = float('nan')
        results['sklearn'].append(t)

        try:
            t = time_call(k_means_vectorized, flat, k=k, max_iter=max_iter)
        except Exception:
            t = float('nan')
        results['vectorized'].append(t)

        try:
            t = time_call(k_means_opencv, flat, k=k, max_iter=max_iter)
        except Exception:
            t = float('nan')
        results['opencv_python'].append(t)

        try:
            t = time_call(cppKMeans.kmeans_opencv, flat, k=k, max_iter=max_iter)
        except Exception:
            t = float('nan')
        results['opencv_pybind_cpp'].append(t)
    return results

def save_csv(results: Dict[str, List[float]], path: str):
    keys = list(results.keys())
    # ensure 'k' first
    keys.remove('k')
    keys = ['k'] + keys
    rows = zip(*[results[k] for k in keys])
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(keys)
        for row in rows:
            w.writerow(row)

def read_csv(path: str) -> Dict[str, List[float]]:
    """
    Read a benchmark CSV produced by save_csv and return a results dict
    compatible with plot_results/benchmark output.
    - 'k' column is parsed as integers
    - other columns are parsed as floats
    - empty cells are converted to NaN
    """
    with open(path, 'r', newline='') as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError(f"Empty CSV file: {path}")

        results: Dict[str, List[float]] = {h: [] for h in headers}
        for row in reader:
            if not row or all(cell.strip() == '' for cell in row):
                continue
            for i, h in enumerate(headers):
                if i >= len(row):
                    val = float('nan')
                else:
                    cell = row[i].strip()
                    if cell == '':
                        val = float('nan')
                    else:
                        try:
                            if h == 'k':
                                # support integer-like floats in CSV
                                val = int(float(cell))
                            else:
                                val = float(cell)
                        except ValueError:
                            val = float('nan')
                results[h].append(val)

    return results

def plot_results(results: Dict[str, List[float]], out_png: str):
    ks = results['k']
    plt.figure(figsize=(10, 6))
    for key, series in results.items():
        if key == 'k':
            continue
        plt.plot(ks, series, marker='o', label=key)
    plt.xlabel('Number of centroids (k)')
    plt.ylabel('Median runtime (s, log scale)')
    plt.yscale('log')
    plt.title('KMeans runtime vs number of centroids across implementations')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    # Do not plt.show() in script mode

def plot_relative_factors(results: Dict[str, List[float]], k_value: int, out_png: str, baseline: str = 'fastest'):
    """
    Create a bar plot of slowdown factors for all methods at a single k.
    - baseline='fastest' uses the minimum non-NaN time as baseline.
    - baseline can also be set to a method key (e.g., 'custom_python') to compare against that method.
    Order bars from smallest factor (fastest relative) to largest and color them distinctly.
    """
    if 'k' not in results:
        raise ValueError("results must contain a 'k' key")

    ks = results['k']
    try:
        idx = ks.index(k_value)
    except ValueError:
        raise ValueError(f"k={k_value} not found in results. Available: {ks}")

    methods = [key for key in results.keys() if key != 'k']
    times = [results[m][idx] for m in methods]

    # Determine baseline time
    if baseline == 'fastest':
        valid_times = [t for t in times if isinstance(t, float) and not np.isnan(t) and t > 0]
        if not valid_times:
            raise ValueError(f"No valid times available at k={k_value} to determine fastest baseline")
        base_time = min(valid_times)
        baseline_label = 'fastest'
    else:
        if baseline not in methods:
            raise ValueError(f"Baseline '{baseline}' is not a valid method. Available: {methods}")
        bt = results[baseline][idx]
        if not (isinstance(bt, float) and not np.isnan(bt) and bt > 0):
            raise ValueError(f"Baseline '{baseline}' has no valid time at k={k_value}")
        base_time = bt
        baseline_label = baseline

    factors = []
    for t in times:
        if isinstance(t, float) and not np.isnan(t) and t > 0:
            factors.append(t / base_time)
        else:
            factors.append(float('nan'))

    # Sort by factor ascending, NaNs last
    pairs = list(zip(methods, factors))
    def sort_key(item):
        m, v = item
        invalid = not (isinstance(v, float) and not np.isnan(v) and v > 0)
        return (1 if invalid else 0, float('inf') if invalid else v)
    pairs.sort(key=sort_key)
    methods_sorted = [m for m, _ in pairs]
    factors_sorted = [v for _, v in pairs]
    # Align absolute times to the sorted methods for annotation
    times_sorted = [results[m][idx] for m in methods_sorted]

    # Use a qualitative colormap to color bars differently
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i % cmap.N) for i in range(len(methods_sorted))]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(methods_sorted, factors_sorted, color=colors)
    plt.ylabel('Slowdown factor (×, log scale)')
    plt.yscale('log')
    plt.title(f'Slowdown vs {baseline_label} for k={k_value}')
    #plt.grid(True, axis='y', which='both', alpha=0.3)
    plt.xticks(rotation=30, ha='right')

    # Annotate bars with factor values and absolute times where valid
    for bar, val, t in zip(bars, factors_sorted, times_sorted):
        if isinstance(val, float) and not np.isnan(val) and isinstance(t, float) and not np.isnan(t):
            plt.annotate(f"{val:.0f}× ({t:.3g}s)",
                         xy=(bar.get_x() + bar.get_width() / 2, val),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png)

