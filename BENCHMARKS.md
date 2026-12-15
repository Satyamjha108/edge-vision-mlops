# Edge Vision Profiler Benchmarks (FP32 vs INT8)

- **Sample Frames:** `400`
- **Memory Reduction:** `75.0%` (`3.0 KB` -> `0.75 KB`)
- **Top-1 Label Agreement:** `100.0%`

| Precision | Memory (KB) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (FPS) |
|---|---:|---:|---:|---:|---:|
| FP32 | 3.0 | 0.0034 | 0.0046 | 0.0079 | 266116.7 |
| INT8 | 0.75 | 0.0041 | 0.0056 | 0.0103 | 222655.2 |
