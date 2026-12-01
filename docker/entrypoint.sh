#!/bin/sh
# Runs the command with the UID/GID of the owner of /work (the mounted project
# folder), so that the files created are not owned by root.
set -e
uid="$(stat -c %u /work)"
gid="$(stat -c %g /work)"
if [ "$(id -u)" = "0" ] && [ "$uid" != "0" ]; then
  exec setpriv --reuid="$uid" --regid="$gid" --clear-groups -- "$@"
fi
exec "$@"
