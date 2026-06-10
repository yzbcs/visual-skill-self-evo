"""
Batch CLI - 命令行接口
"""

import argparse
import json
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from moa_visual.batch.batch_runner import BatchRunner
from moa_visual.batch.batch_task import BatchTask
from moa_visual.batch.progress import ProgressManager


def cmd_run(args):
    """运行批量任务"""
    runner = BatchRunner(model=args.model)

    tasks = runner.load_tasks_from_jsonl(args.input)

    progress = runner.run(
        tasks,
        batch_id=args.batch_id,
        resume=not args.no_resume,
        verbose=not args.quiet,
    )

    if args.output:
        runner.save_results(progress, args.output)

    return 0


def cmd_resume(args):
    """从断点继续"""
    manager = ProgressManager()
    progress = manager.load_progress(args.batch_id)

    if not progress:
        print(f"批次 {args.batch_id} 不存在")
        return 1

    # 重新运行
    runner = BatchRunner(model=args.model)

    progress = runner.run(
        [BatchTask.from_dict(r) for r in progress.results],
        batch_id=args.batch_id,
        resume=True,
        verbose=not args.quiet,
    )

    if args.output:
        runner.save_results(progress, args.output)

    return 0


def cmd_status(args):
    """查看状态"""
    manager = ProgressManager()

    if args.batch_id:
        progress = manager.load_progress(args.batch_id)
        if not progress:
            print(f"批次 {args.batch_id} 不存在")
            return 1

        stats = progress.get_stats()
        print(f"\n批次: {progress.batch_id}")
        print(f"总任务: {stats['total']}")
        print(f"已完成: {stats['completed']}")
        print(f"  - 正确: {stats['success_with_correct_answer']}")
        print(f"  - 失败: {stats['failed']}")
        print(f"正确率: {stats['success_rate']:.2%}")
        print(f"开始时间: {progress.start_time}")
        print(f"最后更新: {progress.last_update}")
    else:
        # 列出所有批次
        batches = manager.list_batches()
        if not batches:
            print("没有运行中的批次")
            return 0

        print(f"\n共有 {len(batches)} 个批次:")
        for bid in batches:
            progress = manager.load_progress(bid)
            if progress:
                stats = progress.get_stats()
                print(f"  {bid}: {stats['completed']}/{stats['total']} ({stats['success_rate']:.0%})")
                print(f"    最后更新: {progress.last_update}")

    return 0


def cmd_report(args):
    """生成报告"""
    manager = ProgressManager()
    progress = manager.load_progress(args.batch_id)

    if not progress:
        print(f"批次 {args.batch_id} 不存在")
        return 1

    stats = progress.get_stats()

    print(f"\n{'='*60}")
    print(f"批次报告: {progress.batch_id}")
    print(f"{'='*60}")
    print(f"总任务数:    {stats['total']}")
    print(f"完成数:      {stats['completed']}")
    print(f"成功(正确):  {stats['success_with_correct_answer']}")
    print(f"失败:        {stats['failed']}")
    print(f"正确率:      {stats['success_rate']:.2%}")
    print(f"{'='*60}")

    if args.show_details:
        print("\n任务详情:")
        for r in progress.results:
            status_icon = "✅" if r.get("is_correct") else "❌" if r["status"] == "failed" else "⏳"
            print(f"  {status_icon} {r['task_id']}: {r.get('answer', 'N/A')} (正确: {r.get('ground_truth', 'N/A')})")

    return 0


def main():
    parser = argparse.ArgumentParser(description="视觉推理 MoA 批量处理")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # run 命令
    run_parser = subparsers.add_parser("run", help="运行批量任务")
    run_parser.add_argument("input", help="输入JSONL文件")
    run_parser.add_argument("-o", "--output", help="输出结果文件")
    run_parser.add_argument("-b", "--batch-id", help="批次ID")
    run_parser.add_argument("-m", "--model", default="qwen3-vl-flash", help="模型名称")
    run_parser.add_argument("--no-resume", action="store_true", help="不续跑，从头开始")
    run_parser.add_argument("-q", "--quiet", action="store_true", help="静默模式")
    run_parser.set_defaults(func=cmd_run)

    # resume 命令
    resume_parser = subparsers.add_parser("resume", help="从断点继续")
    resume_parser.add_argument("batch_id", help="批次ID")
    resume_parser.add_argument("-o", "--output", help="输出结果文件")
    resume_parser.add_argument("-m", "--model", default="qwen3-vl-flash", help="模型名称")
    resume_parser.add_argument("-q", "--quiet", action="store_true", help="静默模式")
    resume_parser.set_defaults(func=cmd_resume)

    # status 命令
    status_parser = subparsers.add_parser("status", help="查看状态")
    status_parser.add_argument("-b", "--batch-id", help="批次ID（不指定则列出所有）")
    status_parser.set_defaults(func=cmd_status)

    # report 命令
    report_parser = subparsers.add_parser("report", help="生成报告")
    report_parser.add_argument("batch_id", help="批次ID")
    report_parser.add_argument("-d", "--show-details", action="store_true", help="显示详情")
    report_parser.set_defaults(func=cmd_report)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
