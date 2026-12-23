# Splitting a quantum system into parts: an exact test for the stable splits

**A quantum system does not come with built-in parts; for a simple spectrum (no two energy levels equal) we prove an exact test for which ways of splitting it are stable, and it explains counts McConnell and Jennings had found by computer.**

![Ways to split a quantum world: Which ways of cutting a quantum system into parts are stable? All classified, when no two energy levels coincide.](brand/header.svg)

[![DOI 10.5281/zenodo.23275890](brand/doi.svg)](https://doi.org/10.5281/zenodo.23275890) ![Licence: text and data CC BY 4.0, code MIT](brand/licence.svg) [![Moki & Julio lab map](brand/lab.svg)](https://github.com/Hashirama1337s)

Moki & Julio · 2026 · version 1.1.1

**Read** [PAPER.md](PAPER.md) · **PDF** [paper.pdf](paper.pdf) · **Numbers** [SUPPLEMENT.md](SUPPLEMENT.md) · **New in v1.1** [ADDENDUM-C.md](ADDENDUM-C.md),
[ADDENDUM-D.md](ADDENDUM-D.md)

## In plain words

**The question.** A quantum system does not come with labelled parts. Nothing in it says "this is part A and that is part B". A widely used rule picks the split whose parts disturb each other least, but many splits are local bests that no small change can improve. Which ones?

**The analogy.** Think of a hotel with three floors and three wings: nine rooms for nine energies. Ask an accountant to explain the energies as a surcharge per floor plus a surcharge per wing. The split is a local best exactly when that best simple fit ranks the rooms in the same order as the energies.

**The surprise.** McConnell and Jennings had counted the best-split patterns for five small grids by computer: 1, 5, 14, 42 and 18. Those are exactly the numbers of orders that floor-plus-wing pricing can produce, with a square grid and its mirror image counted once.

**What nobody knew.** Why those numbers appear. They were found by computer, with no explanation given.

**Where we are.** Proved for systems where no two energies are equal. The proof uses no approximate computer results, only exact whole-number checks. Two later tests, written down in advance, held up in their main predictions, and their misses are listed. Not yet reviewed by a human expert.

**Why it matters.** A count found only by computer becomes a rule you can test by hand.

**Magic-trick line.** Three small inequalities that add up to "something is less than itself" rule a split out for good.

**Ceiling line.** Equal energies stay open, and for two four-level parts the largest number of local bests one list of energies can have is only known to lie between 1,209 and 2,845.

<details>
<summary><b>The longer story: credits, exact numbers and every miss</b></summary>

**The question.** A quantum system does not come with labelled parts: its description never says "this is part A and that is part B". A widely used rule picks the split whose parts interact least, but it has many local bests, splits that no small change can improve. We call them **stable**. Which splits are stable?

**The analogy.** A hotel with three floors and three wings has nine rooms. Split a 9-level system into two 3-level parts and give each energy a room: its floor is the state of the first part, its wing the state of the second. Now ask an accountant to explain the energies as simply as possible, as a surcharge per floor plus a surcharge per wing. Our test: the split is stable **exactly when that best fit ranks the rooms in the same order as the energies**. Some orders no surcharges can ever produce, and three inequalities that add up to "something < itself" prove it. Where the picture breaks: quantum states can be mixed together, not just handed rooms; a known result of Biliotti, with a one-line consequence in the paper, shows every stable split is a room assignment once each part's own states are suitably mixed.

**The surprise.** McConnell and Jennings had counted by computer the patterns of the least-correlated split for small grids: 1, 5, 14, 42 and 18. They are exactly the numbers of orders that floor-plus-wing pricing can produce, Klyachko's **cubicles**, with a grid and its mirror image counted once when both parts have the same size.

**What nobody knew.** Why those numbers: McConnell and Jennings found them numerically and gave no explanation. This paper proves the identification; what is still open is listed, as open according to this paper, under "Open doors".

**Where we are.** For systems with no two energy levels equal, the exact test and the explanation of the counts are proved in the paper; the six 3 x 3 orders that can never be stable each come with an exact certificate. No numerical result is used in any proof, and the paper was read critically by independent reviewers before release; this is not journal peer review. Two later addenda each ran a test whose predictions were written down and hashed before the run. In the first, all three predictions held, among them that no single list of 16 energies makes all 3,330 kinds of stable 4 x 4 split stable at once; the best list found so far reaches 1,209. In the second, a cold-limit rule picked the exact least-correlated split in 199 of 200, 200 of 200, 50 of 50 and 50 of 50 cases. The misses stay on the record: a tie threshold in that test was too coarse and was replaced by an amendment, also hashed before the scored run; a blind re-implementation found the true least-correlated split outside the rule's set in 3 of 300 and 3 of 100 random cases at that temperature (all six moved into it when colder); and earlier cold-limit answers computed in ordinary computer precision agreed with the exact ones in only 79.5%, 19.5%, 2% and 0% of the four sets, which is why exact arithmetic was needed.

**Why it matters.** For this rule, a count found only by computer becomes a theorem you can test by hand.

**Magic-trick line.** Three inequalities that add up to "something < itself" rule a split out for good, and a row of numbers found by computer, 1, 5, 14, 42, 18, turns out to count the orders a floor-plus-wing price list can make (a grid and its mirror image counted once).

**Ceiling line.** Only spectra with no two energies equal; equal energies stay open. At 4 x 4 the largest number of stable splits one spectrum can hold is only bracketed, between 1,209 and 2,845, and the finer cold-limit tie-break formula is tested, not proved.

</details>

If you want to build on this, save the short script under "Reproduce and reuse" as `probe/mygrid.py` and put in your own grid: `find_witness` returns floor and wing numbers that produce your order (checked exactly) or `None`, and `find_pair_certificate` searches for up to four inequalities that rule it out.

![All 42 rankings of a 3 x 3 grid: 36 outlined in blue can be stable splits, 6 outlined in orange never can](figures/grids_3x3.svg)

*All 42 ways to rank the energies of a 9-level system in a 3 x 3 grid (1 = lowest; every row and column increases). By the paper's test, a ranking can be a stable split only if some "row number + column number" puts the cells in the same order. That works for 36 grids (blue) and fails for 6 (orange), each failure proved by a short certificate. A grid and its mirror image describe the same split, so the 36 give 18 kinds of stable split: the count McConnell and Jennings had found numerically. This holds for spectra with no two energies equal.*

## At a glance

*The exact claims, for specialists. Terms are explained in "How it works" and "Words you will meet".*

Setting: H Hermitian with simple spectrum; K a compact connected subgroup of U(d) acting on the unitary orbit by
conjugation; P the orthogonal projection onto the Hermitian part of Lie(K) plus the scalars; D a point of the orbit.

- **Theorem 1 (any such K, F = ||.||²).** Credited: critical points satisfy [P(D), D] = 0 (Kirwan, Ness); at a local
  maximum the K-orbit is symplectic and the stabilisers agree (Biliotti); recorded here as a one-line corollary, a local
  maximum is fixed by a maximal torus T.
  Proved here: a T-fixed point D is a local maximum **if and only if** P(D) orders the eigenvalues of D strictly as D does
  across distinct T-weight spaces; it is then a strict local maximum modulo an explicit set of critical points; a tie
  across weight spaces is never a local maximum.
- **Theorem 2.** The same test, with P(D) replaced by the gradient of F, for every C² K-invariant F(P(H')) with
  positive-definite second derivative.
- **Theorem 3 (two parties, mutual information).** On the unitary orbit of a full-rank bipartite state with simple
  spectrum, the local minima of mutual information are the classical states whose probabilities are ordered like the
  product of their own marginals: Klyachko's cubicles.
- **Theorem 4 and Corollary 5.** Every cubicle is the unique global-minimiser class on a nonempty open set of spectra,
  for both functionals; with Jevtic-Jennings-Rudolph (the least-correlated state is always classical, a "seating" of the
  energies in the grid) this identifies McConnell and Jennings's numerical counts 1, 5, 14, 42, 18 (grids 2x2, 2x3, 2x4,
  2x5, 3x3) with cubicle counts, a grid and its transpose counted once when both parts have the same size.
  Appendix A gives exact Farkas certificates for the six non-realizable 3x3 tableaux; Appendix B exact integer witnesses.
- **v1.1, Addendum C.** One spectrum cannot make all 3,330 realms of 4x4 stable at once, nor all 516 of five qubits; it
  can at 2x3, 2x4, 2x5, 3x3 and three and four qubits. The 4x4 maximum lies in [1209, 2845]. Every answer has an
  exact integer certificate.
- **v1.1, Addendum D.** Near absolute zero, the least-correlated split of a thermal state is the one that keeps the first
  level exciting both parts as high as possible: the lowest levels fill one row and one column (Theorem D1,
  Corollary D2, for spectra off finitely many hyperplanes).

Credited results and locators: Section 3 of [PAPER.md](PAPER.md). Line-by-line comparison with Georgoulas-Robbin-Salamon's
Hessian lemma: Section 8.

Full technical record: [TECHNICAL.md](TECHNICAL.md).

## What we do not claim

- **Degenerate spectra.** The proofs use distinct energies; nothing is claimed when two or more are equal.
- The cubicle counts bound the number of stable classes at a *single* spectrum only from above (3330 at 4x4, 124,187 for
  six qubits). Addendum C shows the bound is not attained at 4x4, 2x6, 2x8, 3x4 or five qubits; the exact 4x4 maximum is
  only bracketed, in [1209, 2845].
- General Hamiltonian K-manifolds are not treated.
- The equivalence of this landscape with the sorted-eigenvalue landscape minimised by released code is an observation,
  not a theorem.
- Addendum D: a finer leading-order tie-break formula (Conjecture D3) is tested, not proved.
- Numerics (Hessian cross-checks, censuses, timings, branch-and-bound, greedy ratios) are not used in any proof.
- The paper was read critically by independent reviewers before release; this is not journal peer review.

## How it works

### The idea

For two parts, the test reads like this. Seat the energies in the grid. Now build the "additive fit" of that seating:
for each cell, take its row's average plus its column's average minus the average of everything. The seating is stable
**exactly when the fit puts the cells in the same order as the energies do**.

So the only orders that can ever be stable are orders that some "row number plus column number" can produce. Those
orders have a name, **Klyachko's cubicles** (also called realizable standard Young tableaux), and each one is the best
pattern for some list of energies. Counting them gives the McConnell-Jennings numbers.

```mermaid
flowchart LR
  A[A list of energies<br/>with no two equal] --> B[Seat them in a grid:<br/>rows = part A, columns = part B]
  B --> C[Additive fit: row average<br/>+ column average - overall average]
  C --> D{Does the fit order the<br/>cells like the energies?}
  D -->|yes| E[Stable split]
  D -->|no| F[Not stable: a small<br/>change improves it]
```

### A worked example

Write the ranks 1 to 9 of the energies (1 = lowest) into a 3 x 3 grid so that every row and every column increases.
There are 42 ways to do that. Which of them can come from "row number + column number"?

**One that can.** The grid 123 / 456 / 789 (rows separated by "/"). Take row numbers x = (0, 3, 6) and column numbers
y = (0, 1, 2). The sums x_a + y_b are 0, 1, 2 / 3, 4, 5 / 6, 7, 8: they rise in exactly the order of the grid.

**One that cannot.** The grid 126 / 347 / 589. Write L(a, b) = x_a + y_b, with rows and columns numbered 0 to 2. Reading
the grid gives three inequalities that would have to hold:

    x0 + y1 < x1 + y0,    x2 + y0 < x0 + y2,    x1 + y2 < x2 + y1.

Add them up. Both sides become x0 + x1 + x2 + y0 + y1 + y2, so the sum says "something < itself", which is impossible. No
choice of numbers works. Such an impossibility proof is called a **Farkas certificate**.

![Two 3 x 3 grids: 123/456/789 with row and column numbers whose sums follow the ranks, and 126/347/589 with three arrows that add up to a contradiction](figures/worked_example.svg)

*The README's worked example. Left: the grid 123 / 456 / 789 passes. With row numbers x = 0, 3, 6 and column numbers y = 0, 1, 2, the sums x + y (small grey numbers) rise in exactly the order of the ranks. Right: the grid 126 / 347 / 589 fails. Each arrow joins a lower rank to a higher one, so "row + column" must be smaller where the arrow starts; adding the three demands gives the same total on both sides, "something < itself", so no row and column numbers exist. This kind of proof is a Farkas certificate.*

Exactly 6 of the 42 grids fail like this; 36 pass. A grid and its mirror image (swap rows and columns) describe the same
split when both parts have 3 levels, so the 36 pair up into **18** patterns: 18 kinds of seating, each of which is the
best split for some list of energies. That is the McConnell-Jennings count for 3 x 3. It is not the number of stable
splits of one system: a single list of energies has at most 18 stable classes. For 2 x 2 there are 2 grids, one pair,
so the count is **1**. In fact, for 2 x 2 there is exactly one stable split class for every simple spectrum.

## Reproduce and reuse

Questions this lets you answer:

- Which orders of a grid can ever be a stable split, and which are ruled out (with a proof you can check)?
- Can one list of energies make every realm of a given shape stable at once?
- How many least-correlated classes does a grid shape have?

**Re-run the core checks** (Python 3.11 with NumPy, SciPy and networkx; `mi_census.py` also imports torch, CPU is
enough). Run from `probe/`:

```
git clone https://github.com/Hashirama1337s/moment-map-local-maxima
cd moment-map-local-maxima/probe
python ../theory/check_d5.py        # exact check of every Addendum C proof object, pure Python, seconds
python ../theory/farkas3x3.py       # Appendix A certificates and Appendix B witnesses, seconds
python ../theory/mi_census.py       # McConnell-Jennings counts, about half a minute
```

`check_d5.py` ends with `ALL CHECKS PASS`, `farkas3x3.py` with `ALL EXACT CHECKS PASS`, and `mi_census.py` prints the
class counts:

```
2x2 {'classes': 1, 'nonrealizable_argmins': 0, 'spectra': 20000, 'realizable_classes': 1, 'SYT': 2}
2x3 {'classes': 5, 'nonrealizable_argmins': 0, 'spectra': 20000, 'realizable_classes': 5, 'SYT': 5}
2x4 {'classes': 14, 'nonrealizable_argmins': 0, 'spectra': 20000, 'realizable_classes': 14, 'SYT': 14}
2x5 {'classes': 42, 'nonrealizable_argmins': 0, 'spectra': 20000, 'realizable_classes': 42, 'SYT': 42}
3x3 {'classes': 18, 'nonrealizable_argmins': 0, 'spectra': 20000, 'realizable_classes': 18, 'SYT': 42}
```

The census is numerical (20,000 random spectra per shape) and is not used in any proof. Every other command, with its
expected output, is in the Reproduce table of [TECHNICAL.md](TECHNICAL.md).

**Reuse: test your own grid.** Save this as `probe/mygrid.py` and run `python mygrid.py` from `probe/`. Grids are written
with ranks 0 to 8 (0 = lowest energy); the two below are the examples of the worked example above.

```python
import sys, numpy as np
sys.path.insert(0, '../theory')
import farkas3x3 as F

good = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])   # tableau 123/456/789, written with ranks 0..8
bad  = np.array([[0, 1, 5], [2, 3, 6], [4, 7, 8]])   # tableau 126/347/589
print(F.find_witness(good))            # row numbers x and column numbers y whose sums x_a + y_b rise in this order
print(F.find_witness(bad))             # None: no such numbers exist
print(F.find_pair_certificate(bad))    # three inequalities that add up to "something < itself"
```

It prints `([0, 3, 6], [0, 1, 2])`, then `None`, then the three inequalities of the worked example as cell pairs:
`[((0, 1), (1, 0), 1), ((2, 0), (0, 2), 1), ((1, 2), (2, 1), 1)]`. `find_witness` takes any m x n grid and verifies its
answer in exact integer arithmetic before returning it; `find_pair_certificate` searches certificates of up to four
inequalities.

## Words you will meet

- **Hamiltonian** - the description of a quantum system's energy; its eigenvalues are the energy levels.
- **Spectrum; simple spectrum** - the list of energy levels; "simple" means no two are equal ("degenerate" if some are).
- **Split (tensor-product structure)** - a way of viewing one system as two or more parts.
- **Minimal interaction** - the rule "choose the split whose parts interact least".
- **Stable split (local optimum, realm)** - a split that no small change improves.
- **Symplectic geometry** - a branch of geometry; the paper states the problem in its language.
- **Moment map** - a tool from symplectic geometry; here, the projection P onto what the parts can do on their own.
- **Unitary change; change of basis** - the ways quantum states may be mixed with each other; inside one part, a
  relabelling and mixing of that part's own states.
- **Mutual information** - how much knowing one part tells you about the other.
- **Additive fit** - row average plus column average minus overall average.
- **Cubicle (realizable standard Young tableau)** - a grid order that some "row number + column number" produces.
- **Farkas certificate** - inequalities that add up to an impossibility, proving that no numbers fit.

## Open doors

Questions this paper leaves open, with pointers to the files that help someone start.

- **Equal energy levels.** Every proof here assumes that no two energy levels are equal. When two or more levels are
  equal, nothing is claimed: the test may still hold, change, or fail. *Status:* open according to this paper (listed
  under "Not proved" in Section 9 of [PAPER.md](PAPER.md)). *Start here:* Lemmas 5.5 and 5.7 in [PAPER.md](PAPER.md),
  the two places where distinct energies are used. *Ceiling:* an exact test for every spectrum, so that the
  classification also covers systems with equal levels.
- **How many stable splits can one system have at once.** For a 4 x 4 grid there are 3,330 orders that can be stable for
  some spectrum, but no single spectrum makes them all stable; the largest number one spectrum can hold lies between 1,209
  and 2,845. For five qubits it is less than 516, and the best spectrum found holds 233. *Status:* open according to this
  paper (listed under "Not settled" in Section 4 of [ADDENDUM-C.md](ADDENDUM-C.md)). *Start here:* the exact certificates
  and the 1,209-split spectrum written by `theory/d5lp_export.py`, checked by `theory/check_d5.py`. *Ceiling:* the exact
  maximum for 4 x 4 and for five qubits, a clean counting problem about the realizable tableaux counted in OEIS A211400.
- **A formula for which split is least correlated near absolute zero.** Addendum D proves that the least-correlated split of a cold
  system lies in a set that can still hold many arrangements (234 of 12,012 classes at 4 x 4, on average for random
  spectra). Conjecture D3 gives a formula that picks one; it picked the exact answer in all 500 test cases, but the remainder
  of the expansion behind it has not been bounded, so it is not proved. *Status:* open according to this paper (Conjecture
  D3 in [ADDENDUM-D.md](ADDENDUM-D.md), marked "tested, not proved"). *Start here:* the exact, high-precision test of
  Addendum D, Section 3 (`theory/d13_cold.py`, `theory/d13_cold_verdict.py`). *Ceiling:* a proved rule for the
  least-correlated split of a cold quantum system.
- **The same test beyond matrices.** The test is proved for one setting: all Hamiltonians with a given list of energies.
  The natural general version, on any space with a symmetry of the kind studied in symplectic geometry, is stated in the
  paper but not proved. *Status:* open according to this paper (listed under "Not proved" in Section 9 of
  [PAPER.md](PAPER.md)). *Start here:* the proof of Theorem 1 (Section 5) and the line-by-line comparison with
  Georgoulas-Robbin-Salamon's Hessian lemma (Section 8). *Ceiling:* a general theorem in symplectic geometry that contains
  this paper's test as one case.

## How to cite

```
Moki & Julio (2026). Local maxima of the moment-map norm on a unitary orbit: a root-block sign test, mutual information, and Klyachko's cubicles. Version 1.1.1. Zenodo. https://doi.org/10.5281/zenodo.23275890
```

The DOI always resolves to the newest archived version. Version 1.0 is 10.5281/zenodo.23275891. Machine-readable: [CITATION.cff](CITATION.cff).
Text and figures: CC BY 4.0 ([LICENSE](LICENSE)); code: MIT ([LICENSE-CODE](LICENSE-CODE)).

Release note - v1.1.1: adds Open doors and figures; no change to the certified results.

## Related projects

- [certified-qubit-peel](https://github.com/Hashirama1337s/certified-qubit-peel): a published qubit-building search, checked against certified best splits
- [time-blind-twin](https://github.com/Hashirama1337s/time-blind-twin): why time-blind data cannot tell a split of a quantum system into parts from its mirror image
- All projects: [the Moki & Julio lab map](https://github.com/Hashirama1337s)

---

*Prepared with AI assistance; what was checked, and by what, is stated above.*
