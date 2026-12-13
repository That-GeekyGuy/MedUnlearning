# MedUnlearning v2: program overview and project 1 (foundations) design

Status: draft for the owner's review, 2026-12-13. Supersedes the build plan in
`2026-11-29-aws-distributed-services-design.md` sections 18-19 for everything below; section 19's probe results remain
the measured starting point. Nothing here is built yet.

## 1. Intent and why

Journal reviewers and the mentor must be able to check **every claim** of the MedUnlearning paper against evidence from
runs, without the author in the room. The owner has decided to **rewrite everything** (ML library, services, Google
Cloud side) in a **new repository**, as a **clean-room** rewrite, and to use the rewrite to **try to improve** on the
existing recipe.

Success, in the owner's words (2026-12-13):
- **Full ISIC 2020** (33,126 images), six hospitals. No subset.
- **Every claim shown live**, as a **scheduled showing** (option A): the Google system runs for the session plus
  set-up; afterwards every claim stays browsable from recorded evidence.
- **Everything labeled to the minutest detail**: someone without the full knowledge can browse the repository and the
  evidence, find everything, and understand each file's purpose.

## 2. Program: four projects, in order, each brainstormed before it starts

1. **Foundations (this document):** new repository, labeling rules, claims index skeleton, the clean-room ML library
   with recipe A, the A-vs-B improvement loop, full ISIC 2020 on the college GPU server.
2. **Research claims** on the GPU server at full scale (membership inference, DP probe, merge comparisons, external
   datasets, backbones), each reported for the chosen recipe with A alongside.
3. **Google system:** hospitals, attested audit boxes (Confidential Space), chain, regulator, verifier, keystore,
   outbound-only link to the GPU server through Cloud Storage and Pub/Sub, budget guards. Written fresh; no Azure code
   or layout is reused.
4. **Evidence site and the showing.**

Program rules (from `CLAUDE.md` and the owner): nothing runs on the laptop; patient data never leaves its hospital;
card limit 100 USD including tax, VMs self-delete, VMs only with the owner's OK; commit locally, never push; every
number from a run; skills used where they fit; brainstorm before each project.

## 3. Project 1 goals, non-goals, anti-goals

Goals
1. A new git repository, `MedUnlearning-v2` (sibling of the current repo), with the labeling rules of section 6 in
   force from its first commit.
2. A clean-room ML library implementing **recipe A** (section 5) from written method descriptions, tested.
3. The full ISIC 2020 data pipeline on the GPU server: download, verified hashes, profiling, de-duplication, splits,
   six-hospital partition, shards and slices, 256 px cache.
4. Recipe A trained, merged, withdrawn-from and evaluated on full ISIC 2020, with results under provenance.
5. The **improvement loop** (section 7): each candidate change B measured against A; kept only if it passes the rule.
6. A claims index skeleton listing every claim the paper will make, each linked to its (future) evidence.

Non-goals
- The Google system, attestation, chain contracts, the services (project 3). Project 1 exposes library functions the
  services will call.
- LiRA, DP, external datasets, backbone comparisons at full scale (project 2), except what the improvement rule needs.
- The evidence website (project 4).

Anti-goals
- Any number not produced by a run of the new code (`CLAUDE.md` "the one rule"). Old results are never copied into
  v2 and are never cited as evidence for v2.
- Code copied or translated from the old repository's source.
- A kept change that is measurably worse on AUROC than A.
- An unlabeled file or folder.

## 4. Approaches considered (owner picked 2, clean-room)

1. Rewrite checked against the old code as an oracle: strongest proof of faithfulness, but new code resembles old.
2. **Clean-room rewrite (chosen):** written only from written descriptions, checked afterwards by comparing results
   statistically. More independent; accepted risk that A drifts from old numbers in details (split order, RNG streams),
   so differences are reported, not hidden.
3. Thin end-to-end pipeline first, then deepen: early flow, but rough stages compared too early.

### 4.1 Clean-room protocol
- **Allowed sources:** `docs/paper/*`, `docs/ARCHITECTURE.md`, `docs/WALKTHROUGH.md`, `docs/HANDOFF.md`,
  `configs/*.yaml` (parameters), `CLAUDE.md`, section 19 of the 2026-11-29 design, published papers, library docs.
- **Not allowed:** reading any `.py`, `.sol`, `.sh` or test file of the old repository while writing v2.
- **Step 1 of the build is a method specification** (`docs/method/` in v2) written from the allowed sources only. Code
  is written from that specification. Where the sources are silent, the spec records the builder's choice and says so.
- **Disclosure (goes in the v2 README and the paper's threats to validity):** during the 2026-12-13 session the builder
  read parts of the old `medunlearn/model.py` (`build`, `trainable_names`, `freeze`), `medunlearn/train.py`
  (`train_slices` loop), `medunlearn/merge.py` (header, `RunningSum`), `medunlearn/data.py` (`load_frame`),
  `scripts/college/*.sh` and several service files. The rewrite is therefore clean-room from that point on, not
  fully independent.
- **After A runs**, its results are compared statistically with the old repository's reported numbers (from
  `docs/paper/outline.md`), and every difference is listed with its likely cause. The old numbers are a sanity
  reference only, never evidence.

## 5. Recipe A (baseline), as described in the allowed sources
- Data: ISIC 2020 training set, official `ISIC_2020_Training_JPEG.zip` (24,707,698,022 bytes) and
  `ISIC_2020_Training_GroundTruth_v2.csv` (33,126 rows) from `isic-archive.s3.amazonaws.com/challenges/2020/`.
  Exact duplicates dropped; near-duplicate pairs (pHash blocking, NCC threshold 0.98) glue patients into placement
  units; split train_pool/val/test 0.7/0.1/0.2 over units, stratified on "has any malignant"; never split a patient.
- Partition: 6 hospitals, IID and non-IID (Dirichlet alpha 0.5 over anatomical site x age band).
- Shards of 1,000 images (capacity slack 1.02), 5 slices each, slice checkpoints for exact revocation.
- Model: EfficientNet-B0 (ImageNet weights), trainable = last block + head, BatchNorm in eval with frozen statistics,
  256 px input, flips and 90-degree rotations, AdamW lr 1e-4, wd 1e-4, batch 64, 4 epochs per slice,
  class-weighted loss.
- Merges: TIES (density 0.2) and Fisher primary; uniform and sample-weighted comparison; greedy and learned only as
  centralised references (they need central validation images).
- Revocation: retrain only the affected shard from the slice before the withdrawn patient's first image, re-merge in
  closed form for the linear merges.
- Baselines (centralised, FedAvg, SISA) and the greedy/learned merges serve research claims only: project 2.
- Metrics: AUROC headline, PR-AUC, sensitivity at 95% specificity, bootstrap 1,000; never accuracy.
- Determinism: 1 thread, PYTHONHASHSEED 0, same seeds; bit-identical retrain of unaffected shards is a tested
  property.
- Parameters are taken from `configs/base.yaml` and `configs/headline.yaml` (values, not code).

## 6. Labeling rules (every file, every folder)
- **Every folder** has a `README.md`: what the folder is for, what each file in it is, who or what writes it, and how
  to regenerate it.
- **Every source file** starts with a header comment: purpose, inputs, outputs, which claim(s) it serves, and the
  method-spec section it implements.
- **Every result file** (JSON) carries a `provenance` block: git commit, config hash, data hash, command line,
  hardware (GPU/CPU model, MIG profile), library versions, thread count, seeds, start and end time, and the claim id(s)
  it supports. A result without provenance fails a test.
- File and folder names are plain words; no unexplained abbreviations.
- **`CLAIMS.md`** at the repository root is the entry point: one row per claim with its plain statement, status
  (not run / running / supported / not supported), evidence files, and the one command that re-checks it. (Per-claim
  explainer pages belong to the evidence site, project 4.)
- **`GLOSSARY.md`** defines every term (shard, slice, ingredient, soup, revocation, gold, placement unit, LiRA, ...).
- A repository test walks the tree and fails on any folder without a README or any source file without a header.

## 7. The improvement loop (A vs B)
- A is built and measured first. Then each candidate change is one **experiment** with one variable changed.
- **Acceptance rule (owner, 2026-12-13): keep a change only if AUROC is no worse than A and it is better at
  something else** (verifiability, membership-inference leakage, withdrawal time, or cost).
  - "No worse": paired bootstrap (1,000 resamples) on the same test images; the change is rejected if the upper end
    of the 95% interval of (B - A) AUROC is below 0. Builder's call: also report PR-AUC and sensitivity at 95%
    specificity, but they do not gate.
  - "Better at something else": the gain is named before the run and measured by the run.
- Every candidate, kept or rejected, gets a report under `experiments/` and a row in `CLAIMS.md` or
  `experiments/INDEX.md`. Rejected candidates are reported, not deleted.
- **First candidate: certified convex head.** Frozen backbone, L2-regularised logistic regression per shard; gain:
  withdrawal certified on any hardware (probe: cheat/honest gradient ratio 16,398 for 3 images, at least 100 for one
  image) and CPU training in seconds. Lambda chosen on validation only.
- Further candidates are added one at a time, each brainstormed briefly first; the owner is asked only if one changes
  the program's scope. Parked ideas from the probes (stochastic depth off in frozen blocks, fixed-order head
  arithmetic, fixed-point ingredients for project 3's commitments) are listed in `experiments/INDEX.md` as not run.

## 8. Compute and storage
- All of project 1 runs on the college GPU server (`ssh gpu`; one H100 MIG 3g.40gb slice; Xeon 8480C host).
- Raw zip and extracted JPEGs live on the non-persistent root disk (`/scratch/isic`); the 256 px cache, hashes,
  artifacts and results live on `/workspace` (persistent, 100 GB; the 500 GB request was **not approved**, owner 2026-12-13). If the container restarts,
  the raw data is re-downloaded and re-verified by hash.
- Python 3.12 venv on `/workspace`, PyTorch pinned in the v2 lock file (builder's call: the version that passes the
  determinism tests on this server).
- Estimated `/workspace` use for project 1: cache about 6.5 GB, artifacts and checkpoints under 30 GB (estimate).

## 9. Testing
- Test-driven: each library function gets its test first (superpowers:test-driven-development).
- Property tests that carry claims: no patient in two splits/hospitals/shards; leaky columns cannot reach the model;
  unaffected shards reproduce bit-identically; revocation equals the shard retrain for the linear merges; every
  result has provenance; every folder labeled.
- Tests run on the GPU server, never on the laptop.

## 10. Calls made by the builder (owner may overrule)
- B's head is merged with the same merge methods as A, applied to the head weights only.
- B's revocation retrains the affected shard's head from scratch (convex, one solution; no slice checkpoints needed).
- Lambda for B is picked from a small grid (1e-4 to 1e-1) on validation AUROC only.
- Project 1 measures A and B on seeds 0, 1, 2, IID and non-IID, with 20 sampled single-patient withdrawals per
  cell; the AUROC rule uses the paired bootstrap pooled over seeds. More seeds belong to project 2.
- The ponytail skill reviews this design before approval and every build step after it is built (owner's rule).

## 11. Left to the builder
Internal module layout, function names, file formats beyond the provenance block, how the method spec is split into
sections, plot styles, and the order of candidate experiments after candidate 1.

## 12. Open, for the owner (none blocking project 1)
- `/workspace` stays at 100 GB (500 GB not approved). Project 1 fits. Project 2's storage plan (delete-as-you-go,
  or archive finished runs to Cloud Storage from the credit) is settled in project 2's brainstorm.
- Which claims the showing must run live versus open from evidence is settled in project 4's brainstorm.
