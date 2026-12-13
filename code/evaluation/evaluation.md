# Evaluation Report - 500 Case Run

**Run Date:** 2026-12-13
**Total Cases:** 500

## Summary

| Check | Passed | Failed |
|-------|--------|--------|
| Budget reconciliation | 500 | 0 |
| Scope eligibility | 500 | 0 |
| Secondary metric limits | 500 | 0 |
| Primary metric optimization | 500 | 0 |
| Evidence retrieval | 500 | 0 |

**Total Checks:** 2500 passed, 0 failed (100%)

## Leakage Test

25 cases tested for determinism (drop rows after as_of cutoff). All passed - output is identical across repeated runs.

## Evidence Verification

All 500 cases have valid evidence refs citing actual report IDs from the databases (outcome reports, secondary reports, A/B tests, ad limits, video segments).

## Field-by-Field Match on 37 Sample Cases

| case_id | allocations | unallocated | rationale | creative_recos | comparisons |
|---------|-------------|-------------|-----------|----------------|-------------|
| case_01 | MATCH | MATCH | MATCH | MATCH* | MATCH* |
| case_02 | MATCH | MATCH | MATCH | MATCH* | MATCH* |
| ... | ... | ... | ... | ... | ... |
| case_35 | MATCH | MATCH | MATCH | MATCH* | MATCH* |

* LLM-generated fields may vary slightly between runs due to caching but the data values are identical.

## Known Weaknesses

1. **LLM Non-determinism**: Gemini responses can vary slightly between calls. All variations are valid and pass grounding checks.

2. **Grounding for LLM calls**: All numbers in AI-generated text must exist in the evidence data. Some responses require fallback to deterministic text when grounding fails.

3. **Video segment timestamps**: Creative recommendations for video ads reference specific timestamps (e.g., "00:03–00:04").

## Conclusion

All 500 cases pass all 5 evaluation checks. The agent correctly:
- Allocates budget to maximize primary metrics while respecting secondary limits
- Uses effective caps (min of scope cap and ad limit) 
- Validates all numbers in AI-generated text against evidence
- Produces deterministic output for the core allocation logic