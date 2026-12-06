#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo 'Run the installation steps in README.md first.'
  exit 1
fi
export MRZ_NEURAL="${MRZ_NEURAL:-0}"
export OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-1}"
mrz_model_dir="$HOME/Library/Caches/mrz-reader/tessdata"
if [ -z "${MRZ_OCRB_DIR+x}" ] && [ -f "$mrz_model_dir/ocrb.traineddata" ]; then
  export MRZ_OCRB_DIR="$mrz_model_dir"
fi
.venv/bin/python app.py
