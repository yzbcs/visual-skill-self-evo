#!/bin/bash
# run_vstarbench_3iter.sh - vstarbench 39题，3轮迭代，从零开始

set -e

BENCHMARK="vstarbench"
MAX_ITERATIONS=3
MAX_WORKERS=2

echo "============================================================"
echo "vstarbench Evo 迭代运行"
echo "============================================================"
echo "Benchmark: $BENCHMARK"
echo "任务数: 39"
echo "迭代轮次: $MAX_ITERATIONS"
echo "并发数: $MAX_WORKERS"
echo "============================================================"

# 清除旧数据（从零开始）
echo ""
echo "[清理] 清除旧技能和进度数据..."
rm -rf /home/sun/skillthinker/data/skill_memory/$BENCHMARK/*.json
rm -rf /home/sun/skillthinker/data/traces/$BENCHMARK/*
rm -rf /home/sun/skillthinker/data/batch_progress/$BENCHMARK/*
echo "[清理] 完成"

# 重置所有单例
echo "[重置] 重置所有单例..."
python3 << EOF
from moa_visual.memory import MemoryStore
from moa_visual.batch.progress import ProgressManager
from moa_visual.trace.collector import TraceCollector

MemoryStore.reset_instance("$BENCHMARK")
ProgressManager.reset_instance("$BENCHMARK")
TraceCollector.reset_instance("$BENCHMARK")
print('[重置] 所有单例已重置')
EOF

# 运行迭代
echo ""
echo "[开始] 运行 EvoBenchmarkRunner..."
cd /home/sun/skillthinker

python3 << EOF
from moa_visual.benchmark_runner import run_evolution_from_wrong_answers

report = run_evolution_from_wrong_answers(
    benchmark="$BENCHMARK",
    task_ids=None,  # 全部39题
    max_iterations=$MAX_ITERATIONS,
    model="qwen-vl-max",
    verbose=True,
    resume=False,
    force_rerun=True,
    max_workers=$MAX_WORKERS,
)

print('\n\n============================================================')
print('最终结果汇总')
print('============================================================')
print(report.print_summary())

comparison = None
if report:
    from moa_visual.benchmark_runner import EvoBenchmarkRunner
    runner = EvoBenchmarkRunner(benchmark="$BENCHMARK")
    comparison = runner.compare_rounds(report)
    print(comparison.print_table())

    if comparison and comparison.best_task_improvements:
        print(f'\n改进的任务 ({len(comparison.best_task_improvements)} 个):')
        for imp in comparison.best_task_improvements[:15]:
            print(f"  - {imp['task_id']}: {imp['first_answer']} -> {imp['last_answer']}")
EOF
