#!/usr/bin/env python3
"""
実験2: 非∼-substitutable言語での非収束デモンストレーション

L(S → aSS | b) に対して、3種類の準同型でAlgorithm 1を実行し、
いずれも収束しないことを確認する。

対照実験として、substitutable言語 L_xml も同時に表示し、
「学習可能な言語は収束する」「学習不可能な言語は収束しない」
の対比を明確にする。
"""

import itertools
import random
from collections import defaultdict
from typing import Callable, List, Set, Tuple

# ============================================================
# 準同型の定義
# ============================================================

def h_trivial(w: str) -> int:
    return 0

def h_Z2(w: str) -> int:
    """Z_2: 文字列長 mod 2"""
    return len(w) % 2

def h_Z3(w: str) -> int:
    """Z_3: 'a'の出現回数 mod 3"""
    return w.count('a') % 3

# ============================================================
# 言語の定義
# ============================================================

def in_L_aSS_b(w: str) -> bool:
    """L(S → aSS | b): Łukasiewicz言語
    条件: #b = #a + 1 かつ全proper prefixで #a >= #b"""
    if not all(c in 'ab' for c in w):
        return False
    if len(w) == 0:
        return False
    if w.count('b') != w.count('a') + 1:
        return False
    count = 0
    for i, c in enumerate(w):
        if c == 'a':
            count += 1
        else:
            count -= 1
        if count < 0 and i < len(w) - 1:
            return False
    return count == -1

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

# ============================================================
# 文字列の列挙
# ============================================================

def enum_L_aSS_b(max_len: int) -> list:
    result = []
    for length in range(1, max_len + 1):
        for w in itertools.product('ab', repeat=length):
            s = ''.join(w)
            if in_L_aSS_b(s):
                result.append(s)
    return result

def enum_L_xml(max_n: int) -> list:
    return ['d' + 'sS' * n + 'D' for n in range(0, max_n + 1)]

# ============================================================
# Algorithm 1 の文法構築（簡易版）
# ============================================================

def build_grammar(K, h):
    """文法 G_hat(K) を構築し、(|V|, |P|, generates関数) を返す"""
    nt_set = set()
    for w in K:
        for i in range(len(w) + 1):
            for j in range(i, len(w) + 1):
                nt_set.add((w[i:j], w[:i], w[j:]))

    hcache = {}
    def get_h(s):
        if s not in hcache:
            hcache[s] = h(s)
        return hcache[s]

    # ルール数のカウント
    n_start = len(K)
    n_terminal = sum(1 for (x, u, v) in nt_set if len(x) == 1)

    n_binary = 0
    bin_map = defaultdict(list)
    for (xy, u, v) in nt_set:
        if len(xy) >= 2:
            for sp in range(1, len(xy)):
                l = (xy[:sp], u, xy[sp:] + v)
                r = (xy[sp:], u + xy[:sp], v)
                if l in nt_set and r in nt_set:
                    n_binary += 1
                    bin_map[(xy, u, v)].append((l, r))

    ctx_groups = defaultdict(list)
    for (x, u, v) in nt_set:
        ctx_groups[(x, get_h(u), get_h(v))].append((x, u, v))
    n_ctx = sum(len(g) * (len(g) - 1) for g in ctx_groups.values())

    sub_groups = defaultdict(list)
    for (x, u, v) in nt_set:
        sub_groups[(u, v, get_h(x))].append((x, u, v))
    n_sub = sum(len(g) * (len(g) - 1) for g in sub_groups.values())

    nV = len(nt_set)
    nP = n_start + n_terminal + n_binary + n_ctx + n_sub

    # unit rule の閉包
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

    def generates(target):
        n = len(target)
        if n == 0:
            return any(w == "" for w in K)
        table = [[set() for _ in range(n + 1)] for _ in range(n)]
        for i in range(n):
            c = target[i]
            for (x, u, v) in nt_set:
                if x == c and len(x) == 1:
                    table[i][i + 1] |= unit_closure((x, u, v))
        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span
                for k in range(i + 1, j):
                    for parent in nt_set:
                        for (l, r) in bin_map.get(parent, ()):
                            if l in table[i][k] and r in table[k][j]:
                                table[i][j] |= unit_closure(parent)
        for w in K:
            start_nt = (w, "", "")
            if start_nt in nt_set:
                if unit_closure(start_nt) & table[0][n]:
                    return True
        return False

    return nV, nP, generates


def run_learning(name, examples, h, membership, max_steps):
    """Algorithm 1 を実行し、履歴を返す"""
    K = []
    gen_fn = None
    nV = 0
    nP = 0
    history = []

    for step in range(1, min(len(examples), max_steps) + 1):
        w = examples[step - 1]
        needs_update = False
        if gen_fn is None:
            needs_update = True
        elif not gen_fn(w):
            needs_update = True

        if needs_update:
            K.append(w)
            nV, nP, gen_fn = build_grammar(K, h)

        history.append({
            'step': step,
            'w': w,
            'K_size': len(K),
            'nV': nV,
            'nP': nP,
            'updated': needs_update,
        })

    return history


# ============================================================
# 表示関数
# ============================================================

def print_history(history, show_all=False, max_show=40):
    """履歴を表形式で表示"""
    for e in history[:max_show]:
        status = "★ 更新" if e['updated'] else "  ─── "
        w_disp = e['w'] if len(e['w']) <= 16 else e['w'][:13] + "..."
        print(f"  Step {e['step']:2d} {status}  "
              f"|K|={e['K_size']:2d}  "
              f"|V|={e['nV']:6d}  "
              f"|P|={e['nP']:7d}  "
              f"入力: {w_disp}")


def print_summary(name, history):
    """結果サマリーを表示"""
    updates = [e for e in history if e['updated']]
    last_update = updates[-1]['step'] if updates else 0
    total_updates = len(updates)
    total_steps = len(history)

    converged = (last_update < total_steps and
                 all(not e['updated'] for e in history[last_update:]))
    stable_steps = total_steps - last_update if converged else 0

    v_vals = [e['nV'] for e in history]
    p_vals = [e['nP'] for e in history]

    print()
    print(f"  ┌──────────────────────────────────────────────────┐")
    print(f"  │ {name:<49s}│")
    print(f"  ├──────────────────────────────────────────────────┤")
    print(f"  │ 入力文字列数         : {total_steps:5d}                     │")
    print(f"  │ 文法更新回数         : {total_updates:5d}                     │")
    print(f"  │ 最終更新ステップ     : {last_update:5d}                     │")
    print(f"  │ |V| の範囲           : {min(v_vals):5d} → {max(v_vals):5d}            │")
    print(f"  │ |P| の範囲           : {min(p_vals):5d} → {max(p_vals):5d}           │")
    if converged:
        print(f"  │ 収束状態  : ✓ 収束済み（{stable_steps}ステップ安定）         │")
    else:
        growth = max(v_vals) - min(v_vals)
        print(f"  │ 収束状態  : ✗ 非収束（|V|が{growth}増加）            │")
    print(f"  └──────────────────────────────────────────────────┘")

    return converged


# ============================================================
# メイン
# ============================================================

def main():
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║  実験2: 非∼-substitutable言語での非収束デモンストレーション  ║")
    print("║                                                             ║")
    print("║  L(S → aSS | b) は非線形自己埋め込みを持ち、               ║")
    print("║  いかなる有限モノイド準同型に対しても                       ║")
    print("║  ∼-substitutable ではない（Section 8, Example 8.1）。        ║")
    print("║  Algorithm 1 はこの言語に対して収束しないはずである。       ║")
    print("╚═══════════════════════════════════════════════════════════════╝")

    random.seed(42)

    # ─────────────────────────────────────────────
    # 対照実験: L_xml（学習可能）
    # ─────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  【対照実験】L_xml = {{ d(sS)^n D }}（substitutable → 学習可能）")
    print(f"  準同型: 自明（全文字列を同一視）")
    print(f"{'='*65}")

    examples_xml = enum_L_xml(12)
    random.shuffle(examples_xml)
    hist_xml = run_learning("L_xml", examples_xml, h_trivial,
                            in_L_xml, max_steps=15)
    print_history(hist_xml)
    conv_xml = print_summary("L_xml（対照: 学習可能）", hist_xml)

    # ─────────────────────────────────────────────
    # 実験2a: L(S → aSS | b), 自明な準同型
    # ─────────────────────────────────────────────
    examples_aSS = enum_L_aSS_b(11)
    random.shuffle(examples_aSS)

    print(f"\n{'='*65}")
    print(f"  【実験2a】L(S → aSS | b), 準同型: 自明 (h ≡ 0)")
    print(f"  全文字列を同一視 → substitutability を仮定した学習")
    print(f"{'='*65}")

    hist_2a = run_learning("aSS|b trivial", examples_aSS, h_trivial,
                           in_L_aSS_b, max_steps=35)
    print_history(hist_2a)
    conv_2a = print_summary("L(S→aSS|b), h=trivial", hist_2a)

    # ─────────────────────────────────────────────
    # 実験2b: L(S → aSS | b), Z_2 準同型
    # ─────────────────────────────────────────────
    random.shuffle(examples_aSS)

    print(f"\n{'='*65}")
    print(f"  【実験2b】L(S → aSS | b), 準同型: Z₂ (文字列長 mod 2)")
    print(f"  偶数長/奇数長の区別を導入")
    print(f"{'='*65}")

    hist_2b = run_learning("aSS|b Z2", examples_aSS, h_Z2,
                           in_L_aSS_b, max_steps=35)
    print_history(hist_2b)
    conv_2b = print_summary("L(S→aSS|b), h=Z₂", hist_2b)

    # ─────────────────────────────────────────────
    # 実験2c: L(S → aSS | b), Z_3 準同型
    # ─────────────────────────────────────────────
    random.shuffle(examples_aSS)

    print(f"\n{'='*65}")
    print(f"  【実験2c】L(S → aSS | b), 準同型: Z₃ (#a mod 3)")
    print(f"  'a'の出現回数を3で割った余りで区別")
    print(f"{'='*65}")

    hist_2c = run_learning("aSS|b Z3", examples_aSS, h_Z3,
                           in_L_aSS_b, max_steps=35)
    print_history(hist_2c)
    conv_2c = print_summary("L(S→aSS|b), h=Z₃", hist_2c)

    # ─────────────────────────────────────────────
    # 総合比較
    # ─────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  総合比較")
    print(f"{'='*65}")
    print()
    print(f"  ┌───────────────────────┬────────┬────────┬──────────┐")
    print(f"  │ 言語 / 準同型         │更新回数│最終|V| │  収束？  │")
    print(f"  ├───────────────────────┼────────┼────────┼──────────┤")

    for name, hist, conv in [
        ("L_xml / trivial", hist_xml, conv_xml),
        ("L(S→aSS|b)/trivial", hist_2a, conv_2a),
        ("L(S→aSS|b)/Z₂", hist_2b, conv_2b),
        ("L(S→aSS|b)/Z₃", hist_2c, conv_2c),
    ]:
        updates = sum(1 for e in hist if e['updated'])
        last_v = hist[-1]['nV']
        status = " ✓ 収束" if conv else " ✗ 非収束"
        print(f"  │ {name:<21s} │ {updates:5d}  │ {last_v:5d}  │{status:>8s}  │")

    print(f"  └───────────────────────┴────────┴────────┴──────────┘")

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ 考察                                                       │
  │                                                             │
  │ L_xml は substitutable 言語であり、少数の例で収束する。     │
  │ 一方、L(S → aSS | b) はいかなる準同型 h に対しても         │
  │ ∼_h-substitutable ではないため（Theorem 8.1）、            │
  │ Algorithm 1 は収束しない。                                  │
  │                                                             │
  │ 特徴的なのは |V| の挙動の違いである:                        │
  │   - 学習可能言語: |V| が安定化（特性サンプル到達後）       │
  │   - 学習不可能言語: |V| が単調増加（新しい例ごとに拡大）   │
  │                                                             │
  │ この |V| の増加パターンは、Section 11 で議論した            │
  │ 適応的合同発見の手がかりとなる可能性がある。               │
  └─────────────────────────────────────────────────────────────┘""")

    print(f"\n{'='*65}")
    print(f"  実験2 完了")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()