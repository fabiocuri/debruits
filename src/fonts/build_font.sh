#!/usr/bin/env sh
set -e
SFD="DebruitsRegular-Handwritten.sfd"
TTF="DebruitsRegular-Handwritten.ttf"
fontforge -lang=ff -c "Open(\"$SFD\"); Generate(\"$TTF\");"
echo "Generated $TTF"
