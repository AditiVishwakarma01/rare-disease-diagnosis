CS 5100 Foundations of AI, final project report
Asking the Right Question: Planning-Based Adaptive Phenotype Acquisition
for Rare-Disease Diagnosis
Srujan Vooturi, Aditi Vishwakarma

HOW TO USE THIS ZIP
  Overleaf -> New Project -> Upload Project -> select this zip.
  It is fully self-contained. Do NOT start from the AAAI template; the
  official aaai.sty and aaai.bst are already included here.
  Set main.tex as the main document if Overleaf does not pick it up.
  Then Recompile. Expected result: 11 pages, US letter, two columns.

  This was built and verified with pdflatex + bibtex against these exact
  files: 11 pages, no LaTeX errors, no undefined citations or references,
  one 7.4pt overfull line in a table (harmless).

FILES
  main.tex            the paper (single source file, as AAAI requires)
  references.bib      bibliography
  aaai.sty            official AAAI style, from the AAAI Press template
  aaai.bst            official AAAI bibliography style
  fig_e1.pdf          Figure 1  E1 recall@5 by policy
  fig_mechanism.pdf   Figure 2  incidental-findings ablation
  fig_e3.pdf          Figure 3  E3 noise grid
  fig_e4.pdf          Figure 4  E4 paired differences vs greedy-IG
  figs.py             regenerates Figures 1 and 2
  fig_e3.py           regenerates Figure 3
  fig_e4.py           regenerates Figure 4
                      (the figure scripts need only matplotlib and numpy)

WHERE THE NUMBERS COME FROM
  Every figure in the paper traces to a result file produced by the
  project's own code, in results/ of the repository:
    Table 1, Figure 1     e1.json  / e1.log
    Table 3, Figure 2     e1_exact.json / e1_exact.log
    Table 2               e2.json / e2.log
    Section 4.3 fitting   fit.json, fit_flat.json, fitted_params_dev.json
    Section 5.5, Fig 3    e3_test.json
    Tables 4 and 5, Fig 4 e4c_test.json
    development pilots    e4c_dev_pilot.json, e4d_dev.json

BEFORE SUBMITTING, TWO THINGS ARE STILL ON YOU
  1. VERIFY EVERY ENTRY IN references.bib. They were drafted from memory
     and have not been checked against the actual papers. Volume and page
     numbers were deliberately left blank rather than guessed. Open each
     reference, confirm it says what the citing sentence claims, and fill
     in the missing fields from the publisher's citation export.
  2. The paper links the code twice, in the author block and in the
     conclusion. The repository is private. Make it public or add the
     instructor as a collaborator, or that link is dead for him.
