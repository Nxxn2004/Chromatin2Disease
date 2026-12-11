#!/usr/bin/env bash
# Download the CTCF chr6 chromatin tracing files listed in metadata/ctcf_manifest.tsv from the public
# 4DN open-data S3 bucket (anonymous access, no AWS account needed) and verify their md5.
#
#   ctcf   Hafner et al. (2023) Mol Cell, https://doi.org/10.1016/j.molcel.2023.04.008
#          (6 core tables of the chr6 Hoxa locus)
#
# Layout produced:  $DATA_DIR/<replicate>_<condition>.csv   (e.g. data/rep1_untreated.csv)
# DATA_DIR defaults to data/ in the repo. Files already present with the right md5 are skipped.
#
# Usage: bash scripts/download_data.sh [ctcf]      (default: ctcf)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-ctcf}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data}"
case "${TARGET}" in
  ctcf|all) TASKS=(ctcf) ;;
  *) echo "usage: $0 [ctcf]" >&2; exit 2 ;;
esac

md5_of() {
  if command -v md5sum >/dev/null; then md5sum "$1" | awk '{print $1}'; else md5 -q "$1"; fi
}

for task in "${TASKS[@]}"; do
  manifest="${REPO_ROOT}/metadata/${task}_manifest.tsv"
  out_dir="${DATA_DIR}"
  # emit replicate, condition, file, md5, s3_key by header name
  awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next}
              {print $c["replicate"]"\t"$c["condition"]"\t"$c["file"]"\t"$c["md5"]"\t"$c["s3_key"]}' \
      "${manifest}" |
  while IFS=$'\t' read -r replicate condition file md5 s3_key; do
    rel="${replicate}_${condition}.csv"
    dest="${out_dir}/${rel}"
    mkdir -p "${out_dir}"
    if [[ -f "${dest}" && "$(md5_of "${dest}")" == "${md5}" ]]; then
      echo "ok (cached)  ${task}: ${rel}"
      continue
    fi
    if ! command -v aws >/dev/null; then
      echo "${dest} is missing or failed its checksum. Install the AWS CLI to download it: https://aws.amazon.com/cli/" >&2
      exit 1
    fi
    aws s3 cp --no-sign-request --only-show-errors "${s3_key}" "${dest}"
    got="$(md5_of "${dest}")"
    if [[ "${got}" != "${md5}" ]]; then
      echo "md5 mismatch for ${file}: expected ${md5}, got ${got}" >&2
      exit 1
    fi
    echo "downloaded   ${task}: ${rel}"
  done
done
echo "Done."
