#!/usr/bin/env python3
"""
実験1: Algorithm 1 の学習デモンストレーション（日本語版）

3つの言語に対してAlgorithm 1を実行し、
学習過程をわかりやすく表示します。

(a) L_xml = { d (sS)^n D | n >= 0 }  （substitutable言語）
(b) b* ∪ b*ab*                        （counting congruence）
(c) CCL_3                              （capped counter language）
"""

import itertools
import random
from collections import defaultdict
from typing import Callable, Dict, FrozenSet, List, Set, Tuple

# ============================================================
# 準同型の定義
# ============================================================

def h_trivial(w: str) -> int:
    """自明な準同型: すべて0に写す"""
    return 0

def h_count_a_cap1(w: str) -> int:
    """文字'a'の出現回数（上限1でcap）"""
    return min(w.count('a'), 2)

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

# ============================================================
# 言語の定義
# ============================================================

def in_L_xml(w: str) -> bool:
    """L_xml = { d (sS)^n D | n >= 0 }"""
    if len(w) < 2 or w[0] != 'd' or w[-1] != 'D':
        return False
    mid = w[1:-1]
    if len(mid) % 2 != 0:
        return False
    for i in range(0, len(mid), 2):
        if mid[i:i+2] != 'sS':
            return False
    return True

def in_L_bab(w: str) -> bool:
    """L = b* ∪ b*ab*"""
    return all(c in 'ab' for c in w) and w.count('a') <= 1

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

# ============================================================
# 文字列の列挙
# ============================================================

def enum_L_xml(max_n: int) -> list:
    result = []
    for n in range(0, max_n + 1):
        result.append('d' + 'sS' * n + 'D')
    return result

def enum_L_bab(max_len: int) -> list:
    result = set()
    for length in range(0, max_len + 1):
        result.add('b' * length)
        if length >= 1:
            for i in range(length):
                result.add('b' * i + 'a' + 'b' * (length - 1 - i))
    return sorted(result, key=lambda s: (len(s), s))

def enum_ccl(p: int, max_len: int) -> list:
    checker = make_ccl_checker(p)
    result = []
    for length in range(0, max_len + 1):
        for w in itertools.product('du;', repeat=length):
            s = ''.join(w)
            if checker(s):
                result.append(s)
    return result

# ============================================================
# Algorithm 1 の文法構築
# ============================================================

def build_grammar(K, h):
    """
    サンプルKから文法 G_hat(K) を構築する。
    返り値: (nonterminals, productions) のサイズ情報 + 生成判定関数
    """
    # 非終端記号の構築
    nt_set = set()
    for w in K:
        for i in range(len(w) + 1):
            for j in range(i, len(w) + 1):
                nt_set.add((w[i:j], w[:i], w[j:]))

    # h値のキャッシュ
    hcache = {}
    def get_h(s):
        if s not in hcache:
            hcache[s] = h(s)
        return hcache[s]

    # 各種ルールのカウント
    n_start = len(K)
    n_terminal = sum(1 for (x, u, v) in nt_set if len(x) == 1)

    n_binary = 0
    for (xy, u, v) in nt_set:
        if len(xy) >= 2:
            for sp in range(1, len(xy)):
                l = (xy[:sp], u, xy[sp:] + v)
                r = (xy[sp:], u + xy[:sp], v)
                if l in nt_set and r in nt_set:
                    n_binary += 1

    # context-switching
    ctx_groups = defaultdict(list)
    for (x, u, v) in nt_set:
        ctx_groups[(x, get_h(u), get_h(v))].append((x, u, v))
    n_ctx = sum(len(g) * (len(g) - 1) for g in ctx_groups.values())

    # substring-switching
    sub_groups = defaultdict(list)
    for (x, u, v) in nt_set:
        sub_groups[(u, v, get_h(x))].append((x, u, v))
    n_sub = sum(len(g) * (len(g) - 1) for g in sub_groups.values())

    n_V = len(nt_set)
    n_P = n_start + n_terminal + n_binary + n_ctx + n_sub

    # ===== CYK風のメンバーシップ判定 =====
    # unit rule の閉包を事前計算
    unit_graph = defaultdict(set)
    for key, group in ctx_groups.items():
        for i in range(len(group)):
            for j in range(len(group)):
                if i != j:
                    unit_graph[group[i]].add(group[j])
    for key, group in sub_groups.items():
        for i in range(len(group)):
            for j in range(len(group)):
                if i != j:
                    unit_graph[group[i]].add(group[j])

    closure_cache = {}
    def unit_closure(nt):
        if nt in closure_cache:
            return closure_cache[nt]
        visited = {nt}
        stack = [nt]
        while stack:
            cur = stack.pop()
            for nxt in unit_graph.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        closure_cache[nt] = visited
        return visited

    # binary rule の索引
    bin_map = defaultdict(list)
    for (xy, u, v) in nt_set:
        if len(xy) >= 2:
            for sp in range(1, len(xy)):
                l = (xy[:sp], u, xy[sp:] + v)
                r = (xy[sp:], u + xy[:sp], v)
                if l in nt_set and r in nt_set:
                    bin_map[(xy, u, v)].append((l, r))

    def generates(target):
        n = len(target)
        if n == 0:
            return any(w == "" for w in K)

        # table[i][j] = target[i:j] を生成できる非終端記号の集合
        table = [[set() for _ in range(n + 1)] for _ in range(n)]

        # 長さ1: terminal rule
        for i in range(n):
            c = target[i]
            for (x, u, v) in nt_set:
                if x == c and len(x) == 1:
                    table[i][i + 1] |= unit_closure((x, u, v))

        # 長さ2以上: binary rule
        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span
                for k in range(i + 1, j):
                    for parent in nt_set:
                        for (l, r) in bin_map.get(parent, ()):
                            if l in table[i][k] and r in table[k][j]:
                                table[i][j] |= unit_closure(parent)

        # start rule のチェック
        for w in K:
            start_nt = (w, "", "")
            if start_nt in nt_set:
                cl = unit_closure(start_nt)
                if cl & table[0][n]:
                    return True
        return False

    return n_V, n_P, n_start, n_terminal, n_binary, n_ctx, n_sub, generates


# ============================================================
# 学習の実行と表示
# ============================================================

def run_learning(name, examples, h, membership, max_steps=30):
    """Algorithm 1 を実行し、結果を表示する"""
    print(f"\n{'='*65}")
    print(f"  {name}")
    print(f"{'='*65}")

    K = []
    generates_fn = None
    history = []

    for step in range(1, min(len(examples), max_steps) + 1):
        w = examples[step - 1]
        needs_update = False

        if generates_fn is None:
            needs_update = True
        else:
            if not generates_fn(w):
                needs_update = True

        if needs_update:
            K.append(w)
            nV, nP, ns, nt, nb, nc, nss, generates_fn = build_grammar(K, h)
        else:
            # 文法は変わらない
            pass

        status = "★ 更新" if needs_update else "  ─── "
        history.append({
            'step': step,
            'w': w,
            'K_size': len(K),
            'nV': nV,
            'nP': nP,
            'updated': needs_update,
        })

        # 短い表示
        w_disp = w if len(w) <= 20 else w[:17] + "..."
        print(f"  Step {step:2d} {status}  "
              f"|K|={len(K):2d}  |V|={nV:5d}  |P|={nP:6d}  "
              f"入力: {w_disp}")

    # ===== 結果サマリー =====
    updates = [h for h in history if h['updated']]
    last_update = updates[-1]['step'] if updates else 0
    total_updates = len(updates)
    converged = (last_update < len(history)
                 and all(not h['updated']
                         for h in history[last_update:]))

    print()
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │ 結果サマリー                                │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │ 入力文字列数     : {len(history):3d}                       │")
    print(f"  │ 文法更新回数     : {total_updates:3d}                       │")
    print(f"  │ 最終更新ステップ : {last_update:3d}                       │")
    print(f"  │ 最終 |V|         : {history[-1]['nV']:5d}                    │")
    print(f"  │ 最終 |P|         : {history[-1]['nP']:6d}                   │")
    if converged:
        stable_steps = len(history) - last_update
        print(f"  │ 収束状態         : ✓ 収束済み（{stable_steps}ステップ安定）  │")
    else:
        print(f"  │ 収束状態         : … 未収束                   │")
    print(f"  └─────────────────────────────────────────────┘")

    # 特性サンプルの推定
    print(f"\n  学習に使われた文字列（特性サンプルの推定）:")
    for i, h_entry in enumerate(updates):
        w_disp = h_entry['w'] if len(h_entry['w']) <= 30 else h_entry['w'][:27] + "..."
        print(f"    {i+1}. \"{w_disp}\"")

    return history


def main():
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║  実験1: Algorithm 1 の学習デモンストレーション           ║")
    print("║  有限モノイド型付けによる文脈自由言語の分布学習          ║")
    print("╚═══════════════════════════════════════════════════════════╝")

    random.seed(42)

    # ─────────────────────────────────────────
    # (a) L_xml: substitutable 言語
    # ─────────────────────────────────────────
    examples_xml = enum_L_xml(15)
    random.shuffle(examples_xml)
    run_learning(
        name="(a) L_xml = { d(sS)^n D | n≥0 }  【substitutable言語】\n"
             "      準同型: 自明（全文字列を同一視）",
        examples=examples_xml,
        h=h_trivial,
        membership=in_L_xml,
        max_steps=15,
    )

    # ─────────────────────────────────────────
    # (b) b* ∪ b*ab*: counting congruence
    # ─────────────────────────────────────────
    examples_bab = enum_L_bab(8)
    random.shuffle(examples_bab)
    run_learning(
        name="(b) b* ∪ b*ab*  【counting congruence で学習】\n"
             "      準同型: h(w) = min(#(a,w), 2)",
        examples=examples_bab,
        h=h_count_a_cap1,
        membership=in_L_bab,
        max_steps=25,
    )

    # ─────────────────────────────────────────
    # (c) CCL_3: capped counter language
    # ─────────────────────────────────────────
    examples_ccl = enum_ccl(3, 5)
    random.shuffle(examples_ccl)
    run_learning(
        name="(c) CCL_3（capped counter language, p=3）\n"
             "      準同型: h_3（状態遷移関数への写像）",
        examples=examples_ccl,
        h=make_h_ccl(3),
        membership=make_ccl_checker(3),
        max_steps=30,
    )

    print("\n" + "=" * 65)
    print("  全実験完了")
    print("=" * 65)


if __name__ == '__main__':
    main()