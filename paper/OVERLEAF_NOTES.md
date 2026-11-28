# Compiling the official PDF

`main_preview.pdf` was compiled offline with an approximation of the IEEE class, because the official IEEEtran.cls could not be downloaded in the working environment. Fonts, margins and the two-column layout are close to IEEE, but the final layout must come from the official class:

1. Go to overleaf.com, choose New Project > Upload Project, and upload `main.tex` together with the `figures/` folder (or a zip of this folder).
2. Leave the compiler on pdfLaTeX. Overleaf already includes IEEEtran.cls, so `\documentclass[conference]{IEEEtran}` works as is.
3. Check that the result is at most 4 pages including references. In the preview (28 Nov version, with the paper's threshold rule) the references end in the middle of the right column of page 4, which leaves a safety margin. If the official class runs over, shorten the "Where is the signal lost?" paragraph first.
4. Download the PDF and submit it.
