# Research experiments 2.1-2.4

Research code only. The policy (`sem_agent`) does not import it.

| Experiment | Code | Findings |
| --- | --- | --- |
| 2.1 direction from a probe | `sem_research/feature_research/direction*.py` | `direction_21.md` |
| 2.2-2.3 ablation and combinations | `sem_research/feature_research/ablation*.py`, `panel_selection.py`, `permute_direction.py` | `direction_22_23.md` |
| 2.4 controller comparison | `sem_research/controller24/` | `controller_24*.md` |

**What is needed to rerun.** The modules read earlier run folders and a feature database under `outputs/`,
which is not in git, so a fresh clone can run the tests but not reproduce the numbers. Data is read from
`data/sem_fastgym_v1`.

**Left on `features-research`.** HTML pages and their builder, packaging scripts, PowerShell runners, plotting
and check scripts.
