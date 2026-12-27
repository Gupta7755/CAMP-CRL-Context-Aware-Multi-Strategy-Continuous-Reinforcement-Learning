#!/bin/sh
set -e
# Add saved results that are not in the runs volume yet; existing files are kept
cp -R --update=none /app/seed/. /app/runs/
exec "$@"
