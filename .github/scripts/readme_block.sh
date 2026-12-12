#!/bin/bash
# Print the first fenced code block that follows a heading in a Markdown file.
#   readme_block.sh <file> <heading line, exactly as written>
# Exits non-zero if the heading or its block is missing, so a renamed section
# fails CI instead of running nothing.
set -euo pipefail
file=${1:?markdown file}
heading=${2:?heading line}
awk -v h="$heading" '
    $0 == h                { found = 1; next }
    found && !open && /^```/ { open = 1; next }
    open && /^```/         { done = 1; exit }
    open                   { print }
    END                    { exit done ? 0 : 1 }
' "$file" || { echo "error: no code block under '$heading' in $file" >&2; exit 1; }
