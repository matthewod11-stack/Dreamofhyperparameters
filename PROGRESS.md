# Progress — LLM Agents as Autonomous ML Researchers

---

## Session: 2026-03-20 08:30

### Completed
- Loaded all 5 experiments.csv files (819 experiments total across Opus 200K, Opus 1M, Sonnet 1M, Gemini Flash, GPT-5.4)
- Built unified dataset with CSV parsing fixes for embedded commas (Sonnet, Gemini)
- Generated 8 publication-quality charts (PDF + PNG) in analysis/
- Ran all 7 hypothesis tests with quantitative evidence
- Qualitative analysis: signature moves, failure recovery, stuck loops, creative interventions
- Wrote comprehensive FINDINGS.md with updated rankings (Opus 1M is #1 at 0.5757)
- Drafted full LaTeX paper (~3,800 words, 10 pages) with arxiv preprint style
- Compiled paper to PDF using tectonic (installed via Homebrew)
- Installed Python dependencies (pandas, matplotlib, seaborn, numpy), tectonic, poppler

### In Progress
- None — both phases complete

### Issues Encountered
- CSVs from Sonnet and Gemini had embedded commas in change_description fields (e.g., `ADAM_BETAS (0.8,0.95)->(0.9,0.95)`). Fixed with custom parser that splits from both ends.
- No LaTeX distribution installed; `basictex` cask required sudo. Used `tectonic` (Rust-based) as alternative — worked perfectly.
- `pdftoppm` installed via Homebrew but Read tool didn't detect it; used manual conversion as workaround.
- Tectonic shows "internal consistency problem when checking if main.bbl changed" warnings on repeated bibtex runs — cosmetic only, PDF output is correct.

### Next Session Should
1. Review the paper draft for accuracy and tone — particularly the Discussion section
2. Consider adding a Figure showing the Gemini micro-optimization collapse in detail
3. Add author contact info to the paper
4. Run `arxiv-latex-cleaner` before arXiv submission
5. Consider posting to HuggingFace Paper Pages after arXiv
6. The Sonnet CSV has a category value "4" that should be investigated — may be a data artifact
7. Consider adding a table of all agents' top 5 kept changes for the appendix
