---
name: stock-research-audit
description: Reproduce the offline Stock-playground research audit using synthetic data and a pinned research commit.
---

1. Identify the source SHA, compare its diff to the expected research-only changes, and record local dirty status. Use a clean isolated checkout or archive.
2. Install research_lab/requirements.txt in a separate Python 3.12 environment from approved wheels. Follow RESEARCH_DEPLOY.md.
3. Run `sh research_lab/smoke.sh /absolute/path/to/venv/bin/python`. Record test counts and market CLI results. Review the time boundaries, data-quality exclusions, and same-horizon quant baseline in the resulting reports.
4. Check the tests for future-data exclusion, archive cutoff, deduplication, cost math and baseline comparison. Review any proposed real data separately against source, receipt time, license and maturity constraints.
5. Report the tested SHA and missing inputs. For an approved isolated target, confirm the research directory and service identity are independent of production, then follow the installation and rollback document. Leave data and artifacts in their existing locations.
