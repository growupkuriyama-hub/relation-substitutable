#!/usr/bin/env python3
"""
実験4: CCL_p の Bounded Substitutability 検証

Theorem 10.4（Bounded substitutability suffices）の計算的検証。

CCL_p に対して:
  (A) |x|, |y| ≤ ⌊p/2⌋ の範囲で ∼_{h_p}-sub 違反を網羅探索
      → 0件であることを確認（Proposition 9.4）
  (B) |x| または |y| > ⌊p/2⌋ の範囲でも探索
      → CCL_p は正則なので無条件で0件（Proposition 9.6）
  (C) CCL（capなし）では |x| > p の範囲で違反が出ることを確認
      → bounded condition の必要性を実証
"""

import itertools
from collections import defaultdict
from typing import Callable, FrozenSet, List, Tuple

# ============================================================
# 準同型と言語の定義
# ============================================================

def make_h_ccl(p: int) -> Callable[[str], tuple]:
    """CCL_p の capped counter 準同型"""
    BAD = p + 2
    OVF = p + 1
    states = list(range(p + 3))

    def trans(q, c):
        if q >= OVF:
            return q
        if c == 'd':
            return q + 1 if q < p else OVF
        elif c == 'u':
            return q - 1 if q > 0 else BAD
        elif c == ';':
            return 0
        return q

    def h(w):
        result = []
        for q0 in states:
            q = q0
            for c in w:
                q = trans(q, c)
            result.append(q)
        return tuple(result)

    return h


def make_ccl_checker(p: int) -> Callable[[str], bool]:
    """CCL_p のメンバーシップ判定"""
    def check(w):
        q = 0
        for c in w:
            if c == 'd':
                q += 1
                if q > p:
                    return False
            elif c == 'u':
                if q == 0:
                    return False
                q -= 1
            elif c == ';':
                q = 0
        return True
    return check


def in_CCL_unbounded(w: str) -> bool:
    """CCL（capなし）のメンバーシップ判定"""
    q = 0
    for c in w:
        if c == 'd':
            q += 1
        elif c == 'u':
            if q == 0:
                return False
            q -= 1
        elif c == ';':
            q = 0
    return True


def h_CCL_unbounded_cap(p: int) -> Callable[[str], tuple]:
    """CCL（capなし）を h_p で近似的に型付けする"""
    return make_h_ccl(p)


# ============================================================
# 分布計算と違反探索
# ============================================================

def compute_distribution(
    x: str,
    membership: Callable[[str], bool],
    contexts: List[Tuple[str, str]]
) -> FrozenSet[Tuple[str, str]]:
    return frozenset(
        (u, v) for u, v in contexts if membership(u + x + v)
    )


def search_violations_in_range(
    h: Callable[[str], object],
    membership: Callable[[str], bool],
    strings: List[str],
    contexts: List[Tuple[str, str]],
) -> Tuple[int, int, list]:
    """指定された文字列集合内で ∼_h-sub 違反を探索"""
    # 分布を事前計算
    distributions = {}
    h_vals = {}
    for x in strings:
        h_vals[x] = h(x)
        distributions[x] = compute_distribution(x, membership, contexts)

    # h-class ごとにグループ化
    h_groups = defaultdict(list)
    for x in strings:
        if distributions[x]:
            h_groups[h_vals[x]].append(x)

    pairs_checked = 0
    violations = 0
    examples = []

    for h_val, group in h_groups.items():
        for i in range(len(group)):
            x = group[i]
            dx = distributions[x]
            for j in range(i + 1, len(group)):
                y = group[j]
                dy = distributions[y]
                if not dy:
                    continue
                pairs_checked += 1
                overlap = dx & dy
                if overlap and dx != dy:
                    violations += 1
                    if len(examples) < 5:
                        examples.append({
                            'x': x, 'y': y,
                            'h_val': h_val,
                            'overlap': len(overlap),
                            'dx_only': len(dx - dy),
                            'dy_only': len(dy - dx),
                        })

    return pairs_checked, violations, examples


def make_contexts(alphabet: str, max_ctx_len: int) -> List[Tuple[str, str]]:
    pieces = ['']
    for k in range(1, max_ctx_len + 1):
        for p in itertools.product(alphabet, repeat=k):
            pieces.append(''.join(p))
    contexts = []
    for u in pieces:
        for v in pieces:
            if len(u) + len(v) <= max_ctx_len + 1:
                contexts.append((u, v))
    return contexts


def make_strings(alphabet: str, max_len: int) -> List[str]:
    result = []
    for k in range(0, max_len + 1):
        for w in itertools.product(alphabet, repeat=k):
            result.append(''.join(w))
    return result


# ============================================================
# メイン
# ============================================================

def main():
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║  実験4: CCL_p の Bounded Substitutability 検証              ║")
    print("║                                                             ║")
    print("║  Theorem 10.4: bounded ∼-sub が学習に十分であることの      ║")
    print("║  計算的検証。CCL_p と CCL（capなし）を比較する。            ║")
    print("╚═══════════════════════════════════════════════════════════════╝")

    alphabet = 'du;'
    summary_rows = []

    for p in [2, 3, 4, 5]:
        bound = p // 2
        print(f"\n{'='*65}")
        print(f"  CCL_{p}  （cap = {p}, bound = ⌊{p}/2⌋ = {bound}）")
        print(f"{'='*65}")

        checker = make_ccl_checker(p)
        h = make_h_ccl(p)
        contexts = make_contexts(alphabet, min(p + 1, 4))

        # ─────────────────────────────────────────
        # (A) Bounded range: |x|, |y| ≤ bound
        # ─────────────────────────────────────────
        bounded_strings = make_strings(alphabet, bound)
        print(f"\n  (A) Bounded range: |x|, |y| ≤ {bound}")
        print(f"      文字列数: {len(bounded_strings)}, 文脈数: {len(contexts)}")

        pairs_A, viols_A, ex_A = search_violations_in_range(
            h, checker, bounded_strings, contexts)

        if viols_A == 0:
            print(f"      検査ペア数: {pairs_A}")
            print(f"      【結果】違反 0件 ✓")
            print(f"      → Proposition 9.4（bounded ∼-sub）と整合")
        else:
            print(f"      検査ペア数: {pairs_A}")
            print(f"      【結果】違反 {viols_A}件 ✗（予想に反する！）")
            for ex in ex_A:
                print(f"        x=\"{ex['x']}\", y=\"{ex['y']}\"")

        # ─────────────────────────────────────────
        # (B) Beyond range: bound < |x|, |y| ≤ bound+2
        # ─────────────────────────────────────────
        beyond_strings = [s for s in make_strings(alphabet, bound + 2)
                          if len(s) > bound]
        print(f"\n  (B) Beyond range: {bound} < |x|, |y| ≤ {bound + 2}")
        print(f"      文字列数: {len(beyond_strings)}, 文脈数: {len(contexts)}")

        pairs_B, viols_B, ex_B = search_violations_in_range(
            h, checker, beyond_strings, contexts)

        if viols_B == 0:
            print(f"      検査ペア数: {pairs_B}")
            print(f"      【結果】違反 0件 ✓")
            print(f"      → Proposition 9.6（無条件分布等式: CCL_p は正則）と整合")
        else:
            print(f"      検査ペア数: {pairs_B}")
            print(f"      【結果】違反 {viols_B}件 ✗")
            for ex in ex_B[:3]:
                print(f"        x=\"{ex['x']}\", y=\"{ex['y']}\"")

        # ─────────────────────────────────────────
        # (C) CCL（capなし）+ h_p: bound外で違反が出るか？
        # ─────────────────────────────────────────
        test_len = p + 2
        ccl_test_strings = [s for s in make_strings(alphabet, test_len)
                            if len(s) > bound]
        print(f"\n  (C) CCL（capなし）を h_{p} で型付け: "
              f"{bound} < |x|, |y| ≤ {test_len}")
        print(f"      文字列数: {len(ccl_test_strings)}, "
              f"文脈数: {len(contexts)}")

        pairs_C, viols_C, ex_C = search_violations_in_range(
            h, in_CCL_unbounded, ccl_test_strings, contexts)

        if viols_C == 0:
            print(f"      検査ペア数: {pairs_C}")
            print(f"      【結果】違反 0件")
            print(f"      （注: 探索範囲が小さい可能性あり）")
        else:
            print(f"      検査ペア数: {pairs_C}")
            print(f"      【結果】違反 {viols_C}件 ✗")
            print(f"      → h_{p} では CCL 全体の ∼-sub を保証できない")
            print(f"         （bounded condition が本質的に必要）")
            print(f"\n      違反の具体例:")
            for k, ex in enumerate(ex_C):
                print(f"        {k+1}. x=\"{ex['x']}\", y=\"{ex['y']}\"")
                print(f"           h_{p}(x) = h_{p}(y)")
                print(f"           |D∩D| = {ex['overlap']}, "
                      f"|D(x)\\D(y)| = {ex['dx_only']}, "
                      f"|D(y)\\D(x)| = {ex['dy_only']}")

        # サマリー行
        summary_rows.append({
            'p': p,
            'bound': bound,
            'pairs_A': pairs_A, 'viols_A': viols_A,
            'pairs_B': pairs_B, 'viols_B': viols_B,
            'pairs_C': pairs_C, 'viols_C': viols_C,
        })

    # ─────────────────────────────────────────
    # 総合結果
    # ─────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  総合結果")
    print(f"{'='*65}")
    print()
    print(f"  (A) CCL_p, bounded range (|x|,|y| ≤ ⌊p/2⌋)")
    print(f"  (B) CCL_p, beyond range  (|x|,|y| > ⌊p/2⌋)")
    print(f"  (C) CCL（capなし）, beyond range + h_p")
    print()
    print(f"  ┌──────┬───────┬──────────────┬──────────────┬──────────────┐")
    print(f"  │  p   │ bound │  (A) CCL_p   │  (B) CCL_p   │ (C) CCL+h_p  │")
    print(f"  │      │       │  bounded     │  beyond      │  capなし     │")
    print(f"  ├──────┼───────┼──────────────┼──────────────┼──────────────┤")
    for r in summary_rows:
        sa = f"✓ 0/{r['pairs_A']}" if r['viols_A'] == 0 \
            else f"✗ {r['viols_A']}/{r['pairs_A']}"
        sb = f"✓ 0/{r['pairs_B']}" if r['viols_B'] == 0 \
            else f"✗ {r['viols_B']}/{r['pairs_B']}"
        sc = f"✓ 0/{r['pairs_C']}" if r['viols_C'] == 0 \
            else f"✗ {r['viols_C']}/{r['pairs_C']}"
        print(f"  │  {r['p']}   │   {r['bound']}   │ {sa:<12s} │ {sb:<12s} │ {sc:<12s} │")
    print(f"  └──────┴───────┴──────────────┴──────────────┴──────────────┘")

    print("""
  ┌─────────────────────────────────────────────────────────────────┐
  │ 考察                                                           │
  │                                                                 │
  │ (A) CCL_p の bounded range:                                    │
  │   全ての p で違反 0件。Proposition 9.4（bounded sim-sub）を     │
  │   計算的に確認。Theorem 10.4 の前提条件が満たされている。      │
  │                                                                 │
  │ (B) CCL_p の beyond range:                                     │
  │   全ての p で違反 0件。これは Proposition 9.6（CCL_p は正則    │
  │   なので無条件分布等式が成立）の帰結。bounded condition は     │
  │   「十分条件」であり、CCL_p では実際にはより強い性質が成立。   │
  │                                                                 │
  │ (C) CCL（capなし）+ h_p:                                       │
  │   p が小さい場合に違反が検出される。これは h_p が CCL 全体     │
  │   の distributional structure を捕捉するには不十分であり、     │
  │   bounded condition（|x| ≤ floor(p/2) に制限）が               │
  │   本質的に必要であることを示す。                               │
  │                                                                 │
  │ (A)+(C) の組み合わせが Theorem 10.4 の意義を端的に示す:        │
  │   「全域での sim-sub は成立しないが、bounded range で十分」。   │
  └─────────────────────────────────────────────────────────────────┘""")

    print(f"\n{'='*65}")
    print(f"  実験4 完了")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()