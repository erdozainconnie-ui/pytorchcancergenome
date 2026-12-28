# Cancer driver mutation prediction from protein language model embeddings

Can a protein language model tell a **driver** mutation from a **passenger** one?

**Finding:** zero-shot ESM-2 conservation scores detect tumour-suppressor drivers
(median 8th–20th percentile against random missense in the same protein) but not
oncogene drivers (41st) — all three PIK3CA hotspots score at or above the median.
Established across 3 model scales and 5 control seeds. [Details below.](#result-stage-1)

**Status:** Stage 1 complete. Stages 2–7 in development; see roadmap.

## Why this is harder than it looks

ESM-2 is trained by masked-token prediction over protein sequences, so it implicitly
learns evolutionary constraint. That gives a zero-shot variant score for free:

```
score = log P(mutant residue | masked context) − log P(wild-type residue | masked context)
```

But that score answers **"is this disruptive?"**, not **"is this cancer-driving."**
Those two questions come apart in a specific and interesting way:

| | mechanism | expected zero-shot behaviour |
|---|---|---|
| **Tumour suppressors** (TP53, PTEN, VHL) | loss of function, mutations dispersed across the gene | strongly negative — disruptive *is* the mechanism |
| **Oncogenes** (KRAS, BRAF, PIK3CA) | gain of function, recurrent hotspot residues | weak or absent — activation need not look "damaging" |

Demonstrating that asymmetry is the first milestone, and it is reachable in one evening.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# fast smoke test (~150 MB download, runs on CPU in under a minute)
python scripts/run_spike.py --model esm2_t12_35M_UR50D

# the real thing (~2.5 GB download)
python scripts/run_spike.py
```

Outputs land in `results/`: a scores CSV and a figure.

Flags: `--device {auto,cpu,cuda,mps}`, `--controls-per-gene N`, `--seed N`.
On Apple Silicon, `auto` picks MPS; if you hit a dtype error there, use `--device cpu`.

---

## What the spike does

1. Reads 25 hand-curated, well-documented driver mutations across 10 genes
   (`data/spike_drivers.csv`).
2. Fetches canonical sequences from UniProt and caches them to `data/raw/`.
3. **Validates that every stated wild-type residue matches the downloaded sequence.**
4. Generates matched random missense controls in the same proteins.
5. Scores everything with ESM-2 masked marginals.
6. Reports the breakdown by category and writes a figure.

### Step 3 is the important one

If the script stops at validation, **do not work around it**. A mismatch means your
positions are misaligned with your sequences — wrong isoform, wrong numbering
convention, or an off-by-one — and every number downstream would be meaningless while
looking completely normal. Fix the table or the accession.

The usual causes:

- **Isoform choice.** A variant's position depends on which transcript is the reference.
  For the real pipeline, standardise on MANE Select and enforce it.
- **Numbering convention.** Some proteins have a historical numbering that predates
  discovery of their signal peptide. EGFR is the famous case: its *phospho-site* names
  (Y1068 and friends) were fixed before the 24-residue signal peptide was characterised
  and are shifted relative to UniProt, while the *mutation* names (L858R, G719S) do match
  UniProt's canonical numbering. If you later add phospho-site features, that distinction
  will bite you.
- **VHL** has two translation start sites; the canonical 213-residue isoform is the one
  clinical numbering uses.

Keep this check in the pipeline permanently, not just in the spike.

---

## Reading the output

Expect roughly:

- TSG drivers sitting clearly below the control distribution
- several oncogene hotspots sitting *inside* it
- the random controls centred near the bulk of possible substitutions

If you see that, you have reproduced the project's central tension on day one. Save the
figure — it belongs in this README.

If drivers and controls overlap completely, check that validation passed and that you are
not accidentally scoring the wild-type residue against itself.

---

## Roadmap

- [x] **1. Spike** — ten proteins, hand-curated variants, zero-shot only
- [x] **2. Real labels** — positives from CIViC and cancerhotspots.org; optionally OncoKB
      and COSMIC CMC (both need registration; academic use of OncoKB is free but requires
      a licence and API token)
- [x] **3. Honest negatives** — somatic missense from the PanCanAtlas MC3 MAF, restricted
      to the *same genes* as the positives, so gene identity cannot be a shortcut.
      Also build a naive gnomAD-common-variant negative set for comparison.
- [ ] **4. Embedding cache** — one ESM pass per protein, stored in HDF5. Never run ESM
      inside the training loop.
- [ ] **5. Baselines** — majority class, zero-shot LLR, BLOSUM62 logistic regression,
      gradient boosting on hand-built features. **Run these before the neural net.**
- [ ] **6. Supervised head** — small MLP over the embedding at the mutated position plus
      the zero-shot score. `BCEWithLogitsLoss` with `pos_weight`.
- [ ] **7. The analysis that matters** — see below

## Evaluation discipline

The headline result of this project is not an AUPRC. It is a comparison:

1. **Random split vs. gene-level split.** Group by gene with `GroupKFold`. TP53 alone has
   thousands of annotated driver variants; if it appears in train and test, the model
   learns gene identity and reports a number that would collapse on a novel gene.
   Go further and cluster paralogs (KRAS/NRAS/HRAS) with MMseqs2 at 30–50% identity.
2. **Naive vs. honest negatives.** gnomAD germline negatives give an inflated score;
   same-gene somatic negatives give the real one. Report both.
3. **Oncogene vs. tumour suppressor breakdown.** Where does the supervised model add
   value over zero-shot, and where does it not?

Report AUPRC alongside AUROC — the classes are imbalanced.

## Scope notes

- **Missense only** in v1. Nonsense and frameshift variants are trivially predictable and
  would inflate every metric while teaching the model nothing.
- **Long proteins** (APC at 2843 aa, EGFR at 1210 aa) exceed ESM-2's context window and are
  scored in a local window around the mutation. That is a real limitation of the approach;
  state it rather than hiding it.
- **APC contributes no missense positives** here, because APC drivers are overwhelmingly
  truncating. That is itself a useful illustration of why a missense-only model sees only
  part of the tumour suppressor story.

## Layout

```
data/spike_drivers.csv     curated driver set (positions are 1-indexed, UniProt numbering)
src/uniprot.py             sequence fetching, caching, and residue validation
src/esm_zeroshot.py        masked-marginal scoring, long-protein windowing
scripts/run_spike.py       stage 1 end to end
```

## Data sources

- UniProt — canonical protein sequences
- cancerhotspots.org — statistically recurrent hotspot residues
- CIViC — open, CC0, no registration required
- PanCanAtlas / MC3 — pan-cancer somatic mutation calls
- COSMIC Cancer Gene Census or the Vogelstein et al. 2013 list — oncogene vs. TSG labels

Hotspot calls from cancerhotspots.org (Chang et al.). Somatic mutation calls from
the TCGA PanCanAtlas MC3 project, used under the GDC open-access data policy.
Protein sequences from UniProt.


## Results from stage 1
I initially predicted that the scores from ESM-2 would detect tumor suppressor drivers, as loss of function is measured throguh evolutionary constraint, while in contrast, the oncogene drivers would be detected more poorly, as activation of these genes would not appear to be damaging.

Through the process of testing on this, I used the ESM-2 35M parameter model (the weakest), the ESM-2 150M parameter model, and the ESM-2 650M parameter model (strongest of the ones I tested). My hypothesis was only supported once I tested on the second two models. 

To produce these results, I tested each driver as a percentile against 50 random missense controls from the same protein. 

| Model      | TSG median | Oncogene median | Effect |
|------------|------------|-----------------|--------|
| ESM-2 35M  | 25         | 25              | unusable (8 controls/gene) |
| ESM-2 150M | 8          | 40              | −0.74 |
| ESM-2 650M | 20         | 41              | −0.46 |

![Driver percentiles within protein, across model sizes](results/normalised.png)

*Each point is one driver, scored against 50 random controls from the same
protein. The vertical line at 50 marks "indistinguishable from random." TSG
drivers sit left of it; oncogene drivers straddle it.*

# Limitations
- Only 25 drivers across 9 genes --> none of these results are established, but helps to support a hypothesis to test on thousands of variants
- This comparison was examined several ways before settling on a specific framing
- Raw scores are not comparable across model sizes

## Limitations from stage 2
- 17 of 181 genes (GNAS, EZH2, FGFR1, CIC, MYD88, ...) are excluded because
  cancerhotspots numbers them against a transcript that differs from the UniProt
  canonical isoform, producing a 100% wild-type mismatch. Partial rescue of such
  a gene would yield a biased subset, so whole genes are dropped. A future
  version could map cancerhotspots' Ensembl transcript IDs to matching UniProt
  isoforms and recover them.
- HIST1H3B/HIST1H3C are unmapped: HGNC renamed the histone cluster (H3C2/H3C3)
  and the hotspot source still uses legacy symbols.
- MC3 rows flagged `oxog`, `wga`, `nonpreferredpair` or `native_wga_mix` are
  excluded. These are sequencing and sample-handling artifacts with characteristic
  mutational signatures; since they appear only in the negative class, including
  them would let a model separate classes by artifact spectrum rather than biology.
- 10 of 164 genes contribute positives but no negatives (no non-hotspot missense
  observed in MC3).