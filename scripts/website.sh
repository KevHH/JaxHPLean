#!/bin/sh
# Makes the website of the library in `site/`: a map of all results, drawn by LeanBrowse v0.2.0.
# Usage: scripts/website.sh path/to/LeanBrowse [--index]
# It shows the last commit, not uncommitted changes; with --index, the files staged with `git add`,
# to try the site before a commit. Run from a LeanBrowse download.
# Adapted from scripts/website.sh in ProbLib. CONTRIBUTING.md says how to publish the site.
set -eu
leanbrowse=$(cd "$1" && pwd)
grep -q '^version: 0\.2\.0$' "$leanbrowse/CITATION.cff" || {
  echo "$leanbrowse is not LeanBrowse v0.2.0" >&2; exit 1; }
cd "$(dirname "$0")/.."
# The blueprint of each library that has one. The tests and the comparator have none.
lake build JaxHPLean:blueprint
if grep -q '^name = "Conjectures"$' lakefile.toml; then
  lake build Conjectures:blueprint
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/JaxHPLean"  # LeanBrowse names the project after its folder: #jaxhplean/map
if [ "${2:-}" = --index ]; then
  git checkout-index -a --prefix="$tmp/JaxHPLean/"
else
  git archive HEAD | tar -xf - -C "$tmp/JaxHPLean"
fi
# Of the build, the map needs only the compiled blueprint, the traces that show it is up to date, and the
# `.ilean` files, which tell it which names come from Mathlib.
git ls-files '*.lean' | sed 's/\.lean$//' | while read -r m; do
  ls -d ".lake/build/lib/lean/$m.trace" ".lake/build/lib/lean/$m.ilean" \
    ".lake/build/blueprint/module/$m.tex.trace" \
    ".lake/build/blueprint/module/$m.artifacts" 2>/dev/null || true
done | tar -cf - -T - | tar -xf - -C "$tmp/JaxHPLean"
rm -rf site
python3 "$leanbrowse/tools/website.py" site "$tmp/JaxHPLean"
touch site/.nojekyll  # GitHub Pages then serves the files as they are
