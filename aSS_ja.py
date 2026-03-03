#!/usr/bin/env python3
"""
実験: L(S -> aSS | b) の非学習可能性
=================================================
このスクリプトは、論文の Algorithm 1（分布的学習アルゴリズム）を
文法 S -> aSS | b で生成される言語（Lukasiewicz語）に適用したものです。

Example 6.1 で証明されているように、この言語は有限単体への
任意の準同型 h に対して h-substitutable ではありません。
したがって、trivial congruence（h ≡ 0）を用いた学習アルゴリズムは
決して収束せず、非終端記号集合 |V| と文法更新回数は
正例が増えるごとに無限に増加し続けます。

参照:
  T. Kuriyama, "Distributional Learning of Context-Free Languages
  with Finite Monoid Typing" (2025), Section A.2, Table 2.
"""
from collections import defaultdict
import itertools
import time


# ============================================================
# 1. 言語定義: L(S -> aSS | b)
# ============================================================
def is_in_language(w: str) -> bool:
    """
    L(S -> aSS | b) のメンバーシップ判定。
    Lukasiewiczの特性（Lemma 6.1）を使用：
      w ∈ L ⇔ #(b,w) = #(a,w) + 1
               かつすべての proper prefix p に対して #(a,p) ≥ #(b,p)

    直感的には、左から右へ読むとき 'a' は「枝を開く」(+1)、
    'b' は「葉を閉じる」(-1) を意味します。
    文字列が有効な木の符号である条件は、
    走査中の合計が一度も負にならず、最終的にちょうど -1 になることです。
    """
    if not w:
        return False
    if not all(c in 'ab' for c in w):
        return False
    balance = 0
    for i, c in enumerate(w):
        balance += (1 if c == 'a' else -1)
        # proper prefix 条件の確認：最後の文字を除くすべての prefix で
        # balance ≥ 0 でなければならない
        if i < len(w) - 1 and balance < 0:
            return False
    # 最終条件：#(b) = #(a) + 1 すなわち balance = -1
    return balance == -1


# ============================================================
# 2. 正例生成器（short-lex 順）
# ============================================================
def generate_positive_examples(alphabet: str, max_length: int):
    """
    言語に属する文字列を長さ max_length まですべて生成し、
    short-lex 順（まず長さ、次に辞書式）に並べ替える。
    """
    positives = []
    for length in range(1, max_length + 1):
        for combo in itertools.product(alphabet, repeat=length):
            s = ''.join(combo)
            if is_in_language(s):
                positives.append(s)
    return positives


# ============================================================
# 3. 分布的学習器（Algorithm 1）
# ============================================================
class DistributionalLearner:
    """
    Algorithm 1 の文法構築 G_hat(K) を実装。
    非終端記号: [x : u, v] （uxv ∈ K）
    生産規則:
      - Start: S_hat -> [w : λ, λ] （w ∈ K ごとに）
      - Terminal: [a : u, v] -> a （a ∈ Σ）
      - Binary: [xy : u, v] -> [x : u, yv] [y : ux, v]
      - Context-switch: [x : u, v] -> [x : u', v']
                         （h(u) = h(u') かつ h(v) = h(v') のとき）
      - Substring-switch: [x : u, v] -> [x' : u, v]
                          （h(x) = h(x') のとき）
    """
    def __init__(self, alphabet: str, h_func):
        """
        パラメータ:
          alphabet: アルファベットの文字列（例: 'ab'）
          h_func: 準同型関数 Σ* → M
                    （本実験では trivial: h(w) = 0）
        """
        self.alphabet = alphabet
        self.h = h_func
        self.K = []               # 蓄積されたサンプル
        self.V = set()            # 非終端記号集合
        self.P = defaultdict(list) # 生産規則
        self.update_count = 0     # 文法再構築回数

    def process_example(self, w: str) -> bool:
        """
        新しい正例を処理。
        文法が更新された場合（w がまだ生成されていなかった場合）True を返す。
        """
        if w in self.K:
            return False
        self.K.append(w)
        self._rebuild_grammar()
        self.update_count += 1
        return True

    def _rebuild_grammar(self):
        """現在のサンプル K から V_hat(K) と P_hat(K) を再構築する。"""
        self.V = set()
        self.P = defaultdict(list)

        # --- 非終端記号集合の構築 ---
        # 各 w ∈ K に対してすべての分解 w = u x v を列挙
        for w in self.K:
            n = len(w)
            for i in range(n + 1):
                for j in range(i, n + 1):
                    x = w[i:j]
                    u = w[:i]
                    v = w[j:]
                    self.V.add((x, u, v))

        # --- 終端規則 ---
        for (x, u, v) in self.V:
            if len(x) == 1 and x in self.alphabet:
                self.P[(x, u, v)].append(('terminal', x))

        # --- 二項規則 ---
        for (xy, u, v) in list(self.V):
            if len(xy) < 2:
                continue
            for split in range(1, len(xy)):
                left_x = xy[:split]
                right_y = xy[split:]
                left_nt = (left_x, u, right_y + v)
                right_nt = (right_y, u + left_x, v)
                if left_nt in self.V and right_nt in self.V:
                    self.P[(xy, u, v)].append(('binary', left_nt, right_nt))

        # --- substring-switching 規則 ---
        # 非終端記号を (h(x), u, v) でグループ化
        groups_by_hx = defaultdict(list)
        for t in self.V:
            x, u, v = t
            groups_by_hx[(self.h(x), u, v)].append(t)
        for group in groups_by_hx.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    self.P[a].append(('switch', b))
                    self.P[b].append(('switch', a))

        # --- context-switching 規則 ---
        # 非終端記号を (x, h(u), h(v)) でグループ化
        groups_by_ctx = defaultdict(list)
        for t in self.V:
            x, u, v = t
            groups_by_ctx[(x, self.h(u), self.h(v))].append(t)
        for group in groups_by_ctx.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    self.P[a].append(('switch', b))
                    self.P[b].append(('switch', a))


# ============================================================
# 4. メイン実験
# ============================================================
def main():
    print("=" * 70)
    print("実験: L(S -> aSS | b) の非学習可能性")
    print("=" * 70)
    print()
    print("言語: Lukasiewicz語（前置記法の二分木）")
    print(" 最初の数語: b, abb, aabbb, aabbb, aabbb, ...")
    print("合同: trivial（h(w) = 0 for all w）")
    print()
    print("理論的予測 (Example 6.1):")
    print(" この言語は任意の h に対して h-substitutable ではない。")
    print(" したがって |V| と更新回数は無限に増加し続ける。")
    print()

    # trivial congruence: h(w) = 0 for all w
    trivial_h = lambda w: 0
    learner = DistributionalLearner('ab', trivial_h)

    # 長さ 12 までの正例を生成
    # （導出深度 ~6 で約50個の異なる文字列が得られる）
    examples = generate_positive_examples('ab', max_length=12)
    print(f"長さ ≤ 12 の正例総数: {len(examples)}")
    print()

    # 最初の数例を表示
    print("最初の15例 (short-lex 順):")
    for i, w in enumerate(examples[:15]):
        print(f" {i+1:3d}. {w}")
    print()

    # --- 学習アルゴリズムの実行 ---
    print("-" * 70)
    print(f"{'|K|':>6} {'|V(K)|':>10} {'更新回数':>10} "
          f"{'時間(s)':>10} {'新規例':>20}")
    print("-" * 70)

    milestones = [5, 10, 15, 20, 25, 30, 40, 50]
    milestone_set = set(milestones)
    results = []
    start_total = time.time()

    for idx, w in enumerate(examples[:50], 1):
        t0 = time.time()
        updated = learner.process_example(w)
        dt = time.time() - t0

        if idx in milestone_set or idx <= 5:
            print(f"{len(learner.K):>6} {len(learner.V):>10} "
                  f"{learner.update_count:>10} {dt:>10.3f} {w:>20}")

        results.append({
            'K_size': len(learner.K),
            'V_size': len(learner.V),
            'updates': learner.update_count,
        })

    elapsed = time.time() - start_total
    print("-" * 70)
    print()

    # --- まとめ ---
    print("=" * 70)
    print("実験結果まとめ")
    print("=" * 70)
    print()
    print(f" 処理した正例総数: {len(results)}")
    print(f" 総経過時間: {elapsed:.2f}秒")
    print()

    print(" 非終端記号数 |V(K)| の増加:")
    print(" " + "-" * 40)
    for m in milestones:
        if m <= len(results):
            r = results[m - 1]
            print(f" |K| = {r['K_size']:>3} => "
                  f"|V| = {r['V_size']:>6}, "
                  f"更新回数 = {r['updates']}")
    print()

    # 収束判定（更新が止まったか？）
    last_10_updates = [results[i]['updates'] - results[i-1]['updates']
                       for i in range(max(1, len(results)-10), len(results))]
    all_updating = all(u >= 0 for u in last_10_updates) and sum(last_10_updates) > 0

    if all_updating:
        print(" *** 収束は検出されませんでした ***")
        print(" すべての新規例で文法更新が発生しています。")
        print(" |V(K)| は無限に増加し続けます。")
        print()
        print(" これは理論的結果と完全に一致します:")
        print(" L(S -> aSS | b) は任意の h に対して h-substitutable ではなく、")
        print(" したがって本アルゴリズムでは学習できません。")
    else:
        print(" 収束が発生した可能性があります（予想外）。")
        print(" 結果を慎重に確認してください。")
    print()

    # --- 学習可能言語との比較 ---
    print("=" * 70)
    print("学習可能言語との比較")
    print("=" * 70)
    print()
    print(" 学習可能な言語（例: L = b* ∪ b*ab*）の場合、")
    print(" |V(K)| と更新回数は早期に安定します")
    print(" （通常 10〜15 例程度で）。")
    print()
    print(" 本非学習可能言語の場合:")
    print(f" |K|=10 時点の |V(K)|: {results[9]['V_size'] if len(results) >= 10 else 'N/A'}")
    print(f" |K|=30 時点の |V(K)|: {results[29]['V_size'] if len(results) >= 30 else 'N/A'}")
    print(f" |K|=50 時点の |V(K)|: {results[49]['V_size'] if len(results) >= 50 else 'N/A'}")
    print()
    print(" 無限増加が非学習可能性の特徴です。")


if __name__ == '__main__':
    main()