#!/bin/sh
# Installed once per worker program as bin/<program>; runs libexec/<program>.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ "$(uname -s)" = "Darwin" ]; then
  export DYLD_LIBRARY_PATH="$root/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$root/libexec/$(basename -- "$0")" "$@"
