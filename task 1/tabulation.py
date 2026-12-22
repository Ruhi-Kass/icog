def climb_stairs_recursion(n: int) -> int:
    if n < 0:
        return 0
    if n <= 1:
        return 1
    return climb_stairs_recursion(n - 1) + climb_stairs_recursion(n - 2)


def climb_stairs_memoization(n: int, memo: dict[int, int] | None = None) -> int:
    if n < 0:
        return 0
    if n <= 1:
        return 1
    if n in memo:
        return memo[n]

    memo[n] = climb_stairs_memoization(n - 1, memo) + climb_stairs_memoization(n - 2, memo)
    return memo[n]


def climb_stairs_tabulation(n: int) -> int:
    
    if n < 0:
        return 0
    if n <= 1:
        return 1

    dp = [0] * (n + 1)
    dp[0] = 1
    dp[1] = 1

    for i in range(2, n + 1):
        dp[i] = dp[i - 1] + dp[i - 2]

    return dp[n]


if __name__ == "__main__":
    test_values = [0, 1, 2, 3, 4, 5, 10]
    print(f"{'n':>3} | {'Recursion':>10} | {'Memoization':>12} | {'Tabulation':>10}")
    print("-" * 44)
    for n in test_values:
        rec = climb_stairs_recursion(n)
        memo = climb_stairs_memoization(n)
        tab = climb_stairs_tabulation(n)
        assert rec == memo == tab, f"Mismatch for n={n}: {rec}, {memo}, {tab}"
        print(f"{n:>3} | {rec:>10} | {memo:>12} | {tab:>10}")

    # Larger value to show memoization and tabulation handle it efficiently
    large_n = 35
    print(f"\nFor n = {large_n}:")
    print(f"  Memoization: {climb_stairs_memoization(large_n)}")
    print(f"  Tabulation:  {climb_stairs_tabulation(large_n)}")
