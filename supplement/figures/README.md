# Rebuilding the six manuscript figures

The manuscript uses six full-width vector PDFs. The original public release 1.0.0 contains the data and an earlier set of five drawings. Use the script here or the identical copy in the submission supplement for the current figures.

Extract the two archives into primary and extra following the supplement instructions. From their parent directory, with Matplotlib installed, run

~~~sh
python3 -B extra/figures/make_figures.py --base primary --output new-figures --qa-dir previews
~~~

For a local manuscript checkout with the primary ZIP beside the TeX entry, run the following from the manuscript directory. The script verifies the primary archive digest before extraction.

~~~sh
python3 -B figures/make_figures.py --output new-figures
~~~

The optional preview directory receives editable SVGs and 300 dpi PNGs. The reference build used Matplotlib 3.11.0, Arial and a width of 165 mm. Font substitution can change spacing and file hashes. The PDF files have embedded text. Font files are not redistributed.

| Figure | Source relative to primary/data | Encoding |
|---|---|---|
| 1 · motivation.pdf | metal/results/followup/fresh-verified.json | Each band follows one candidate on question 0437, batch 0. The horizontal bars count prefill rows per call. |
| 2 · overview.pdf | Comparison design in Sections 2 and 3 | A width-three illustration contrasts complete calls with a reference assembled from same-slot records. Both routes use the same parser and voter. |
| 3 · method.pdf | Cyclic routing in Section 3 | Follow anchor zero across slots. The donor index is the sum of row and slot modulo three. This diagram illustrates the schedule. |
| 4 · equal_budget.pdf | metal/results/summary.json | The first panel uses common anchors. The second includes all anchors reached. Dots use candidate counts and arrows show vote changes. |
| 5 · reversal.pdf | metal/results/pairs.jsonl | Question 0437, batch 7 and question 0863, batch 6. The off and reset-on corners are observed. Each other corner reverts one recorded label at the voter. |
| E.1 · offline_coverage.pdf | voter/prospective/apc/results.json and voter/inspect-ai/prospective-results.json | Each series is a difference from minimum-certificate priority at the same budget. The left axis counts pair–variant detections and the right counts grade pairs. Absolute counts appear in Table E.2. |

