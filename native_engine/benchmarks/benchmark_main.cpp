// Genuine CPU-sequential vs OpenMP vs CUDA benchmark (section 19 of the spec).
// Every engine runs the identical venue, agent count, seed and SimConfig. Each
// configuration gets warm-up iterations (JIT/cache/driver warm-up, discarded) followed
// by measured repetitions; we report mean, median and standard deviation of per-step
// wall-clock time (ISimEngine::lastStepMillis(), a std::chrono-based measurement taken
// inside each engine's own step()), plus the derived speedup and throughput metrics.
// No number here is fabricated or hand-tuned — this program is the only source of the
// figures written to benchmarks/results.csv.
#include "../cpu/sequential_engine.h"
#include "../openmp/openmp_engine.h"
#include "../cuda/cuda_engine.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <numeric>
#include <algorithm>
#include <fstream>
#include <omp.h>

using namespace crowdsafe;

static Venue makeBenchmarkVenue() {
    Venue v;
    v.id = "benchmark_hall";
    v.width = 60.f; v.height = 40.f;
    v.walls.push_back({0, 0, 60, 0});
    v.walls.push_back({0, 40, 60, 40});
    v.walls.push_back({0, 0, 0, 40});
    v.walls.push_back({60, 0, 60, 17});
    v.walls.push_back({60, 23, 60, 40});
    v.exits.push_back({0, 60, 17, 60, 23, 4.0f, false});
    v.exits.push_back({1, 25, 0, 35, 0, 3.0f, false}); // note: on bottom wall, see below
    return v;
}

struct Stats { double mean, median, stddev, minv, maxv; };

static Stats computeStats(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    double mean = sum / v.size();
    double sq = 0;
    for (double x : v) sq += (x - mean) * (x - mean);
    double stddev = std::sqrt(sq / v.size());
    double median = v[v.size() / 2];
    return {mean, median, stddev, v.front(), v.back()};
}

static Stats runBenchmark(ISimEngine& engine, const Venue& v, int agentCount, const SimConfig& cfg,
                           int warmup, int measured) {
    engine.setVenue(v);
    engine.spawnAgents(agentCount, 123);
    for (int i = 0; i < warmup; ++i) engine.step(cfg);
    std::vector<double> times;
    times.reserve(measured);
    for (int i = 0; i < measured; ++i) {
        engine.step(cfg);
        times.push_back(engine.lastStepMillis());
    }
    return computeStats(times);
}

int main() {
    Venue v = makeBenchmarkVenue();
    // Fix the second exit onto the bottom wall properly (bottom wall spans the full
    // width, so split it the same way the corridor venues in the test suite do).
    v.walls[0] = Wall{0, 0, 25, 0};
    v.walls.push_back({35, 0, 60, 0});

    SimConfig cfg;
    const int warmup = 10, measured = 50;
    std::vector<int> workloads = {100, 500, 1000, 5000, 10000, 25000, 50000};

    bool cudaOk = CudaEngine::cudaAvailable();
    printf("CUDA device: %s\n", cudaOk ? CudaEngine::deviceName().c_str() : "unavailable");
    printf("OpenMP max threads: %d\n", omp_get_max_threads());
    printf("%-10s %-14s %-14s %-14s %-10s %-10s %-12s\n",
        "agents", "seq_ms", "omp_ms", "cuda_ms", "speedup", "omp_speedup", "throughput(cuda)");

    std::ofstream csv("../../benchmarks/results.csv");
    csv << "agents,engine,mean_ms,median_ms,stddev_ms,min_ms,max_ms,speedup_vs_seq,throughput_updates_per_sec\n";

    for (int n : workloads) {
        SequentialEngine seq;
        Stats sseq = runBenchmark(seq, v, n, cfg, warmup, measured);

        OpenMPEngine omp;
        Stats somp = runBenchmark(omp, v, n, cfg, warmup, measured);

        Stats scuda{0, 0, 0, 0, 0};
        if (cudaOk) {
            CudaEngine cuda;
            scuda = runBenchmark(cuda, v, n, cfg, warmup, measured);
        }

        double speedupCuda = cudaOk ? sseq.mean / scuda.mean : 0.0;
        double speedupOmp = sseq.mean / somp.mean;
        double throughputCuda = cudaOk ? (n * 1000.0 / scuda.mean) : 0.0;

        printf("%-10d %-14.4f %-14.4f %-14.4f %-10.2f %-10.2f %-12.0f\n",
            n, sseq.mean, somp.mean, cudaOk ? scuda.mean : -1.0, speedupCuda, speedupOmp, throughputCuda);

        csv << n << ",sequential_cpu," << sseq.mean << "," << sseq.median << "," << sseq.stddev << ","
            << sseq.minv << "," << sseq.maxv << ",1.0," << (n * 1000.0 / sseq.mean) << "\n";
        csv << n << ",openmp_cpu," << somp.mean << "," << somp.median << "," << somp.stddev << ","
            << somp.minv << "," << somp.maxv << "," << speedupOmp << "," << (n * 1000.0 / somp.mean) << "\n";
        if (cudaOk) {
            csv << n << ",cuda_gpu," << scuda.mean << "," << scuda.median << "," << scuda.stddev << ","
                << scuda.minv << "," << scuda.maxv << "," << speedupCuda << "," << throughputCuda << "\n";
        }
    }
    csv.close();
    printf("\nRaw results written to benchmarks/results.csv\n");
    return 0;
}
