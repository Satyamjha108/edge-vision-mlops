from __future__ import annotations

from pathlib import Path

from app.vision import benchmark_fp32_vs_int8


def generate_benchmarks_markdown(output_path: Path | None = None) -> str:
    stats = benchmark_fp32_vs_int8(num_frames=400, feature_dim=256)
    fp32 = stats["fp32"]
    int8 = stats["int8"]
    md = (
        "# Edge Vision Profiler Benchmarks (FP32 vs INT8)\n\n"
        f"- **Sample Frames:** `{stats['num_frames']}`\n"
        f"- **Memory Reduction:** `{stats['memory_reduction_pct']}%` "
        f"(`{stats['fp32_memory_kb']} KB` -> `{stats['int8_memory_kb']} KB`)\n"
        f"- **Top-1 Label Agreement:** `{stats['top1_agreement_pct']}%`\n\n"
        "| Precision | Memory (KB) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (FPS) |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        f"| FP32 | {stats['fp32_memory_kb']} | {fp32['p50_ms']} | {fp32['p95_ms']} | {fp32['p99_ms']} | {fp32['fps']} |\n"
        f"| INT8 | {stats['int8_memory_kb']} | {int8['p50_ms']} | {int8['p95_ms']} | {int8['p99_ms']} | {int8['fps']} |\n"
    )
    target = output_path or Path(__file__).resolve().parents[1] / "BENCHMARKS.md"
    target.write_text(md, encoding="utf-8")
    return md


if __name__ == "__main__":
    print(generate_benchmarks_markdown())
