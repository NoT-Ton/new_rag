# Private GitHub research archive

This repository keeps the research code, seven notebooks, selected experiment
evidence, review workbooks, and important research documents together.

The existing `b0-chat/` checkout remains an independent repository. Its current
reviewed source, including uncommitted source updates, is copied to
`apps/b0-chat/`. No earlier Git history, account configuration, environment
files, application databases, or live conversation exports are imported.
Student-code examples in the archived app README and input placeholder use
`DEMO-001`. The existing application checkout is preserved.

`research_artifacts/experiments/` contains study_v1 and study_v2 question sets,
protocol snapshots, answers, metrics, costs, method profiles, reports, and
provenance limitations. Both the saved study_v2 results and its final projection
are retained as distinct evidence. Their recorded AI grading and review status
is preserved. Archiving does not turn provisional results into human-reviewed
results.

Large JSONL files are split at line boundaries into parts smaller than 24 MiB.
Each adjacent manifest lists their order, row count, and SHA-256 hashes. Join
the raw bytes in that order to reconstruct the original file exactly. Git
attributes disable newline conversion to preserve those hashes.

`research_artifacts/review_workbooks/` contains the two saved review workbooks.
`research_artifacts/documents/` contains the selected English and Thai summaries,
reading guide, Chapters 2 through 4, and an anonymized copy of the latest
manuscript. Author metadata is removed from document copies. The manuscript's
author and affiliation block is omitted. Local research originals are preserved.

Original books, raw working data, PostgreSQL files, runtimes, downloaded
dependencies, caches, temporary rendering files, credentials, and private user
data remain outside this archive under `.gitignore`. The project-level
`manifest.json` records the selected files and their source hashes.

To refresh the selected evidence, run `scripts/export_research_archive.py`.
Review its selection before adding files, stage only the intended paths, then
run `scripts/audit_github_archive.py`. That audit examines the exact staged
contents, including XML inside Word and Excel files, for known local credentials,
common token formats, private user paths, participant identifiers, notebook
outputs, excluded directories, oversized files, and JSONL reconstruction hashes.
Pattern checks supplement review; they are not a guarantee against every kind
of sensitive content.

The initial upload also received an independent Gitleaks scan. Its generic-key
findings were traced to SHA-256 cache identities, tokenizer checksums and source
file hashes. Those fields were verified as checksums before a temporary,
field-specific review configuration was used. No persistent scanner exclusions
are installed in this repository.
