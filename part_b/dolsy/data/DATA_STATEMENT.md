# Data statement

**Source.** Every listing in `golden_set.jsonl` is synthetic, written by the author for this assignment. The case
types and rules reflect the kind of checks a Middle East e-commerce marketplace applies to UAE → Saudi Arabia
cross-border listings. No rows were exported from any company system.

**What is not included.** No real seller IDs, SKU IDs, product titles, prices, sales figures, risk-table contents,
internal blocklists, employee names or screenshots. Seller and SKU IDs follow an invented format (`S-00001`,
`SKU-ABC123`). The marketplace is not named; its seller agreement is referred to as "Seller Terms" and its clauses
are paraphrased, not quoted.

**Rules.** Category and brand restrictions, the 25 kg weight limit and the HSN requirement come from the author's
working knowledge and are stated as configuration in `config/rules.yaml`. They are a simplified model of the
process, not a copy of internal policy.

**Sensitive content.** Some cases describe intimate products that are misclassified on purpose (the main detection
problem). Their text uses clinical, non-explicit wording.

**Composition.** TODO(Dolsy): paste the output of `python check_golden.py` (decisions, reason codes, tags, number of
edge cases) and describe how cases were written (e.g. modelled on common listing mistakes, no copying of real
listings).
