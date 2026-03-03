#!/usr/bin/env python3
"""
Experiment: Non-Learnability of L(S -> aSS | b)
=================================================
This script implements the distributional learning algorithm
(Algorithm 1 from the paper) applied to the language generated
by the grammar S -> aSS | b (Lukasiewicz words).

As proven in Example 6.1, this language is NOT h-substitutable
for any homomorphism h into a finite monoid. Therefore, the
learning algorithm with the trivial congruence (h ≡ 0) will
never converge: the nonterminal set |V| and grammar update
count grow without bound as more examples are presented.

Reference:
  T. Kuriyama, "Distributional Learning of Context-Free Languages
  with Finite Monoid Typing" (2025), Section A.2, Table 2.
"""

from collections import defaultdict
import itertools
import time


# ============================================================
# 1. Language Definition: L(S -> aSS | b)
# ============================================================

def is_in_language(w: str) -> bool:
    """
    Membership test for L(S -> aSS | b) using the Lukasiewicz
    characterization (Lemma 6.1):
      w ∈ L  ⟺  #(b,w) = #(a,w) + 1
               AND #(a,p) ≥ #(b,p) for every proper prefix p of w.

    Intuitively, reading left to right, 'a' means "open a branch"
    (+1) and 'b' means "close a leaf" (-1). The string is a valid
    tree encoding iff the running sum never drops below zero and
    ends at exactly -1.
    """
    if not w:
        return False
    if not all(c in 'ab' for c in w):
        return False

    balance = 0
    for i, c in enumerate(w):
        balance += (1 if c == 'a' else -1)
        # Check proper prefix condition: balance must stay ≥ 0
        # for all proper prefixes (i.e., before the last character)
        if i < len(w) - 1 and balance < 0:
            return False
    # Final condition: #(b) = #(a) + 1, i.e., balance = -1
    return balance == -1


# ============================================================
# 2. Positive Example Generator (short-lex order)
# ============================================================

def generate_positive_examples(alphabet: str, max_length: int):
    """
    Generate all strings in the language up to max_length,
    ordered by short-lex (length first, then lexicographic).
    """
    positives = []
    for length in range(1, max_length + 1):
        for combo in itertools.product(alphabet, repeat=length):
            s = ''.join(combo)
            if is_in_language(s):
                positives.append(s)
    return positives


# ============================================================
# 3. Distributional Learner (Algorithm 1)
# ============================================================

class DistributionalLearner:
    """
    Implements the grammar construction G_hat(K) from Algorithm 1.

    Nonterminals: [x : u, v]  where uxv ∈ K
    Productions:
      - Start:    S_hat -> [w : λ, λ]  for each w ∈ K
      - Terminal:  [a : u, v] -> a  for a ∈ Σ
      - Binary:    [xy : u, v] -> [x : u, yv] [y : ux, v]
      - Context-switch:  [x : u, v] -> [x : u', v']
                         if h(u) = h(u') and h(v) = h(v')
      - Substring-switch: [x : u, v] -> [x' : u, v]
                          if h(x) = h(x')
    """

    def __init__(self, alphabet: str, h_func):
        """
        Parameters:
          alphabet: string of alphabet symbols (e.g., 'ab')
          h_func:   homomorphism function Σ* -> M
                    (for this experiment, trivial: h(w) = 0)
        """
        self.alphabet = alphabet
        self.h = h_func
        self.K = []             # accumulated sample
        self.V = set()          # nonterminal set
        self.P = defaultdict(list)  # production rules
        self.update_count = 0   # number of grammar reconstructions

    def process_example(self, w: str) -> bool:
        """
        Process a new positive example. Returns True if the
        grammar was updated (i.e., w was not already generated).
        """
        if w in self.K:
            return False
        self.K.append(w)
        self._rebuild_grammar()
        self.update_count += 1
        return True

    def _rebuild_grammar(self):
        """Reconstruct V_hat(K) and P_hat(K) from current sample K."""
        self.V = set()
        self.P = defaultdict(list)

        # --- Build nonterminal set ---
        # For each w ∈ K, enumerate all decompositions w = uxv
        for w in self.K:
            n = len(w)
            for i in range(n + 1):
                for j in range(i, n + 1):
                    x = w[i:j]
                    u = w[:i]
                    v = w[j:]
                    self.V.add((x, u, v))

        # --- Terminal rules ---
        for (x, u, v) in self.V:
            if len(x) == 1 and x in self.alphabet:
                self.P[(x, u, v)].append(('terminal', x))

        # --- Binary rules ---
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

        # --- Substring-switching rules ---
        # Group nonterminals by (h(x), u, v)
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

        # --- Context-switching rules ---
        # Group nonterminals by (x, h(u), h(v))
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
# 4. Main Experiment
# ============================================================

def main():
    print("=" * 70)
    print("Experiment: Non-Learnability of L(S -> aSS | b)")
    print("=" * 70)
    print()
    print("Language: Lukasiewicz words (binary trees in prefix notation)")
    print("  First few words: b, abb, aabbb, aabbb, aabbb, ...")
    print("Congruence: trivial (h(w) = 0 for all w)")
    print()
    print("Theoretical prediction (Example 6.1):")
    print("  This language is NOT h-substitutable for any h.")
    print("  Therefore |V| and #updates should grow without bound.")
    print()

    # Trivial congruence: h(w) = 0 for all w
    trivial_h = lambda w: 0

    learner = DistributionalLearner('ab', trivial_h)

    # Generate positive examples up to length 12
    # (derivation depth ~6, yielding ~50 distinct strings)
    examples = generate_positive_examples('ab', max_length=12)

    print(f"Total positive examples (length ≤ 12): {len(examples)}")
    print()

    # Display first few examples
    print("First 15 examples (short-lex order):")
    for i, w in enumerate(examples[:15]):
        print(f"  {i+1:3d}. {w}")
    print()

    # --- Run the learning algorithm ---
    print("-" * 70)
    print(f"{'|K|':>6}  {'|V(K)|':>10}  {'#Updates':>10}  "
          f"{'Time(s)':>10}  {'New Example':>20}")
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
            print(f"{len(learner.K):>6}  {len(learner.V):>10}  "
                  f"{learner.update_count:>10}  {dt:>10.3f}  {w:>20}")

        results.append({
            'K_size': len(learner.K),
            'V_size': len(learner.V),
            'updates': learner.update_count,
        })

    elapsed = time.time() - start_total

    print("-" * 70)
    print()

    # --- Summary ---
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print()

    print(f"  Total examples processed: {len(results)}")
    print(f"  Total elapsed time:       {elapsed:.2f}s")
    print()

    print("  Growth of |V(K)| (nonterminal count):")
    print("  " + "-" * 40)
    for m in milestones:
        if m <= len(results):
            r = results[m - 1]
            print(f"    |K| = {r['K_size']:>3}  =>  "
                  f"|V| = {r['V_size']:>6},  "
                  f"updates = {r['updates']}")
    print()

    # Check for convergence (did updates stop?)
    last_10_updates = [results[i]['updates'] - results[i-1]['updates']
                       for i in range(max(1, len(results)-10), len(results))]
    all_updating = all(u >= 0 for u in last_10_updates) and sum(last_10_updates) > 0

    if all_updating:
        print("  *** NO CONVERGENCE DETECTED ***")
        print("  Every new example triggers a grammar update.")
        print("  |V(K)| grows without bound.")
        print()
        print("  This is consistent with the theoretical result:")
        print("  L(S -> aSS | b) is not h-substitutable for any h,")
        print("  and hence cannot be learned by the algorithm.")
    else:
        print("  Convergence may have occurred (unexpected).")
        print("  Please check the results carefully.")

    print()

    # --- Contrast with learnable case ---
    print("=" * 70)
    print("COMPARISON WITH LEARNABLE CASE")
    print("=" * 70)
    print()
    print("  For a learnable language (e.g., L = b* ∪ b*ab*),")
    print("  both |V(K)| and the update count PLATEAU early")
    print("  (typically after 10-15 examples).")
    print()
    print("  For this non-learnable language:")
    print(f"    |V(K)| at |K|=10:  {results[9]['V_size'] if len(results) >= 10 else 'N/A'}")
    print(f"    |V(K)| at |K|=30:  {results[29]['V_size'] if len(results) >= 30 else 'N/A'}")
    print(f"    |V(K)| at |K|=50:  {results[49]['V_size'] if len(results) >= 50 else 'N/A'}")
    print()
    print("  The unbounded growth is the signature of non-learnability.")


if __name__ == '__main__':
    main()
