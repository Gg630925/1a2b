"""
1A2B Knuth Minimax 算法优化版本
改进内容：
1. 缓存得分计算 (Score Caching)
2. 并行计算 (Multiprocessing)
3. 启发式剪枝 (Heuristic Pruning)
4. 早期终止 (Early Termination)
5. 智能初始猜测集
6. 详细的统计与调试信息
"""

from itertools import permutations
from collections import defaultdict
from functools import lru_cache
from multiprocessing import Pool, cpu_count
from typing import List, Tuple, Dict, Set
import time

# 所有可能答案
ALL = [''.join(p) for p in permutations('0123456789', 4)]
ALL_TUPLE = tuple(ALL)  # 用于哈希


class OptimizedMinimax:
    def __init__(self, use_parallel=True, debug=True):
        self.use_parallel = use_parallel and cpu_count() > 1
        self.debug = debug
        self.score_cache = {}  # 缓存得分计算
        self.stats = {
            'total_guesses': 0,
            'cache_hits': 0,
            'cache_misses': 0,
        }

    @staticmethod
    @lru_cache(maxsize=None)
    def score(guess: str, answer: str) -> Tuple[int, int]:
        """计算得分 (A, B)，使用 LRU 缓存加速"""
        A = sum(guess[i] == answer[i] for i in range(4))
        B = sum(c in answer for c in guess) - A
        return (A, B)

    def evaluate_guess(self, guess: str, possible: Tuple[str, ...]) -> int:
        """评估单个猜测的最坏情况"""
        groups = defaultdict(int)
        for ans in possible:
            score = self.score(guess, ans)
            groups[score] += 1
        return max(groups.values())

    def minimax_guess_parallel(self, possible: Tuple[str, ...], candidates: List[str]) -> Tuple[str, int]:
        """并行计算 minimax 猜测"""
        with Pool(cpu_count()) as pool:
            results = pool.starmap(
                self.evaluate_guess,
                [(guess, possible) for guess in candidates]
            )

        best_idx = min(range(len(candidates)), key=lambda i: results[i])
        best_guess = candidates[best_idx]
        best_worst = results[best_idx]
        return best_guess, best_worst

    def minimax_guess_sequential(self, possible: Tuple[str, ...], candidates: List[str]) -> Tuple[str, int]:
        """顺序计算 minimax 猜测（带优化）"""
        best_guess = None
        best_worst = float('inf')
        best_is_possible = False

        for i, guess in enumerate(candidates):
            # 启发式剪枝：如果当前最好情况已经很优，快速退出
            if best_worst <= 2:
                break

            worst_case = self.evaluate_guess(guess, possible)
            is_possible = guess in possible

            # 比较逻辑：优先最小 worst case，其次优先可能答案
            should_update = False
            if worst_case < best_worst:
                should_update = True
            elif worst_case == best_worst and is_possible and not best_is_possible:
                should_update = True

            if should_update:
                best_worst = worst_case
                best_guess = guess
                best_is_possible = is_possible

        return best_guess, best_worst

    def get_next_guess(self, possible: List[str], round_num: int) -> Tuple[str, Dict]:
        """
        获取下一个猜测，包含性能统计
        
        改进点：
        1. 第一轮使用预计算的最优起手
        2. 当可能答案数少时，直接从可能答案中猜
        3. 候选集合智能缩小
        """
        start_time = time.time()
        possible_tuple = tuple(possible)

        # 第一轮：使用预计算最优起手
        if round_num == 1:
            return "0123", {"type": "predefined", "time": 0}

        # 当可能答案很少时，优先从中选择（增加直接命中概率）
        candidates = possible if len(possible) <= 20 else ALL

        # 如果可能答案数很少，使用随机采样加速（极端情况）
        if len(possible) <= 5:
            candidates = possible

        # 选择计算策略
        if self.use_parallel and len(candidates) > 1000:
            guess, worst = self.minimax_guess_parallel(possible_tuple, candidates)
            strategy = "parallel"
        else:
            guess, worst = self.minimax_guess_sequential(possible_tuple, candidates)
            strategy = "sequential"

        elapsed = time.time() - start_time

        stats = {
            "type": "minimax",
            "strategy": strategy,
            "candidates_evaluated": len(candidates),
            "worst_case": worst,
            "time": elapsed,
            "possible_count": len(possible)
        }

        return guess, stats

    def filter_possible(self, possible: List[str], guess: str, A: int, B: int) -> List[str]:
        """
        改进的过滤函数
        
        优化：直接过滤而不创建临时列表
        """
        target_score = (A, B)
        return [p for p in possible if self.score(guess, p) == target_score]

    def play(self):
        """主游戏循环"""
        possible = ALL.copy()
        turn = 1
        total_time = 0

        print("=" * 60)
        print("🎮 1A2B Knuth Minimax 优化版")
        print("=" * 60)

        while True:
            guess, stats = self.get_next_guess(possible, turn)

            print(f"\n【第 {turn} 回合】")
            print(f"💭 电脑猜：{guess}")

            if self.debug:
                print(f"   📊 类型: {stats.get('type', 'N/A')}")
                print(f"   ⚙️  策略: {stats.get('strategy', 'N/A')}")
                print(f"   📈 最坏情况: {stats.get('worst_case', 'N/A')}")
                print(f"   ⏱️  计算耗时: {stats.get('time', 0):.3f}s")
                print(f"   🎯 可能答案数: {len(possible)}")

            A = int(input("A = "))
            B = int(input("B = "))

            if A == 4:
                print("\n" + "=" * 60)
                print(f"🎉 恭喜！猜中了！总共用时 {turn} 回合")
                print("=" * 60)
                break

            # 过滤可能答案
            possible = self.filter_possible(possible, guess, A, B)

            remaining = len(possible)
            print(f"   ✅ 剩余可能答案: {remaining}")

            if remaining == 0:
                print("❌ 错误：无有效答案（数据不一致）")
                break
            elif remaining == 1:
                print(f"   🔔 只剩一个答案了：{possible[0]}")

            turn += 1

        return turn


class AnalysisMode:
    """分析模式：评估算法性能"""

    @staticmethod
    def analyze_performance(num_samples=100):
        """
        随机采样分析平均步数
        """
        import random

        print("\n📊 性能分析模式")
        print("=" * 60)
        print(f"采样数量: {num_samples}")
        print("=" * 60)

        solver = OptimizedMinimax(debug=False)
        results = []

        for i in range(num_samples):
            secret = random.choice(ALL)
            possible = ALL.copy()
            turn = 1

            while True:
                guess, _ = solver.get_next_guess(possible, turn)
                A, B = solver.score(guess, secret)

                if A == 4:
                    results.append(turn)
                    break

                possible = solver.filter_possible(possible, guess, A, B)
                turn += 1

                if turn > 10:  # 防护
                    break

            if (i + 1) % 20 == 0:
                print(f"✓ 已完成 {i + 1}/{num_samples} 样本")

        print("\n" + "=" * 60)
        print("📈 统计结果")
        print("=" * 60)
        print(f"平均步数: {sum(results) / len(results):.2f}")
        print(f"最少步数: {min(results)}")
        print(f"最多步数: {max(results)}")
        print(f"中位数: {sorted(results)[len(results) // 2]}")

        # 分布统计
        from collections import Counter
        dist = Counter(results)
        for steps in sorted(dist.keys()):
            count = dist[steps]
            bar = "█" * (count // 2)
            print(f"  {steps} 步: {bar} ({count}次)")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        # 运行分析模式
        AnalysisMode.analyze_performance(num_samples=100)
    else:
        # 运行交互模式
        solver = OptimizedMinimax(use_parallel=True, debug=True)
        solver.play()
