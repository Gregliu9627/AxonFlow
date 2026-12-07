#!/usr/bin/env bash
# Assemble the chapter fragments into one manual, then render HTML and PDF.
#
# The manual is written as fragments under docs/parts/ so chapters can be
# revised independently; this script is the only thing that defines their order.
set -euo pipefail

manual_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${manual_dir}/.." && pwd)"
parts_dir="${manual_dir}/parts"
manual_md="${manual_dir}/maxone_mea_learning_manual_zh.md"

ordered_parts=(
  front.md
  part1.md
  part2_3.md
  part4.md
  part5.md
  part6.md
  part7.md
  part8_appendix.md
)

missing=()
for part in "${ordered_parts[@]}"; do
  [[ -f "${parts_dir}/${part}" ]] || missing+=("${part}")
done
if (( ${#missing[@]} )); then
  echo "Missing chapter fragments: ${missing[*]}" >&2
  exit 1
fi

cd "${repo_dir}"
{
  for part in "${ordered_parts[@]}"; do
    cat "${parts_dir}/${part}"
    printf '\n\n'
  done
} > "${manual_md}"
echo "Assembled ${manual_md} ($(wc -c < "${manual_md}") bytes)"

command -v pandoc >/dev/null 2>&1 || { echo "pandoc not found; wrote Markdown only." >&2; exit 0; }

pandoc "${manual_md}" \
  --from markdown+raw_html \
  --standalone \
  --metadata pagetitle="maxone-mea-analysis 学习手册" \
  --css assets/maxone_mea_learning_manual.css \
  --resource-path=docs \
  -o "${manual_dir}/maxone_mea_learning_manual_zh.html"
echo "Wrote ${manual_dir}/maxone_mea_learning_manual_zh.html"

command -v weasyprint >/dev/null 2>&1 || { echo "weasyprint not found; skipped PDF." >&2; exit 0; }

weasyprint \
  "${manual_dir}/maxone_mea_learning_manual_zh.html" \
  "${manual_dir}/maxone_mea_learning_manual_zh.pdf"
echo "Wrote ${manual_dir}/maxone_mea_learning_manual_zh.pdf"
