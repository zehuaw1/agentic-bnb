# Pilots

Earlier experiments, kept for the record. Their results are in `docs/FINDINGS.md` sections 1-3.

- `lp_warmstart/`: warm-starting HiGHS's simplex from a given basis on a 39k-column LP. This was the project's
  registered topic. A perfect basis was 450x faster, but a basis with 10% of its columns corrupted was 5x
  *slower* than no warm start, which is why the project moved to in-solve agents.
- `highs_facility_location/`: facility-location cuts added once before branch-and-bound in HiGHS (not yet
  an in-solve loop).

They use HiGHS directly and do not depend on `src/agentbnb/`.
