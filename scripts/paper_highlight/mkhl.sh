#!/bin/bash
# usage: mkhl.sh OLD.tex NEW_DIR  -> builds NEW_DIR/main_highlighted.{tex,pdf}
set -e
H=$(cd "$(dirname "$0")" && pwd)
OLD="$1"; D="$2"
/usr/bin/perl /opt/homebrew/Cellar/texlive/20260301/share/texmf-dist/scripts/latexdiff/latexdiff.pl \
  --no-del --preamble="$H/redpre.tex" --math-markup=whole --graphics-markup=none \
  --append-safecmd="Cref,cref" --config="PICTUREENV=(?:picture|DIFnomarkup|tikzpicture|axis)[\w\d*@]*" \
  "$OLD" "$D/main.tex" > "$D/main_highlighted.tex" 2> "$H/latexdiff.log"
python3 "$H/fixdiff.py" "$D/main_highlighted.tex" "$D/main.tex"
cd "$D"
pdflatex -interaction=nonstopmode main_highlighted.tex > /dev/null || true
bibtex main_highlighted > /dev/null || true
pdflatex -interaction=nonstopmode main_highlighted.tex > /dev/null || true
pdflatex -interaction=nonstopmode main_highlighted.tex > "$H/hl_build.log" || true
grep -c '^!' main_highlighted.log || true
grep -E 'Output written' main_highlighted.log
