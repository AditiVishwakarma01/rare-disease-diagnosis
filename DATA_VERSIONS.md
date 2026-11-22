# Data versions

Pinned on 2026-11-22. Do not re-download during the project.

| File | Version | Source |
| --- | --- | --- |
| phenotype.hpoa | 2026-09-02 | HPO release, GitHub |
| hp.json | 2026-09-01 | HPO release, GitHub |

The annotation file was built against hp.json 2026-09-01, so ontology and
annotations are version-matched.

phenotype.hpoa header reports: 8478 OMIM, 47 DECIPHER, 4357 ORPHANET diseases.
Source A for this project is the OMIM-prefixed rows only.

Orphanet product4 and product1 are NOT used: the project runs a single-source
evaluation with disjoint dev and test diseases.

HPO is used under its licence and requires citation of the HPO Consortium.

## Checksums
a7b3a012e7b4007a35a7cf8da35f2373b54cc16907f80d13d62470d31f833501  data/raw/hp.json
e89aa39c8f97bf5a52c5d160f9250a603681d630ade8ec2679d84ac5aece1f72  data/raw/phenotype.hpoa
