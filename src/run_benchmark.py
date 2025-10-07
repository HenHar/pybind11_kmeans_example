from src.benchmark import benchmark, save_csv, plot_results, plot_relative_factors, read_csv

if __name__ == '__main__':
    ks = [2, 4, 8, 16, 32]
    #results = benchmark(ks, max_iter=50, points_per_cluster=300)
    #save_csv(results, '../benchmark_results.csv')
    results = read_csv('benchmark_results.csv')
    # Line plot over all k values
    plot_results(results, 'benchmark_results.png')
    # Bar plot for a single k (use the first k by default)
    chosen_k = ks[-1]
    plot_relative_factors(results, chosen_k, f'benchmark_results_k{chosen_k}_factors_fastest.png', baseline='fastest')
