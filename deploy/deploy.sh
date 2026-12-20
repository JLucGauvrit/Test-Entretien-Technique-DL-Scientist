#!/usr/bin/env bash
# Déploie le dernier commit de main dont la CI a publié les images.
set -euo pipefail

main() {
  cd "$(dirname "$(readlink -f "$0")")/.."

  git fetch --quiet origin main
  local target current failed
  target=$(git rev-parse origin/main)
  current=$(cat .git/deployed-sha 2>/dev/null || true)
  failed=$(cat .git/failed-sha 2>/dev/null || true)
  [[ "$target" == "$current" || "$target" == "$failed" ]] && return 0

  # Images absentes = CI en cours ou en échec : on garde la version actuelle.
  if ! IMAGE_TAG=$target docker compose -f deploy/compose.yml pull --quiet; then
    echo "Images de $target indisponibles, nouvel essai plus tard."
    return 0
  fi

  if up "$target"; then
    echo "$target" > .git/deployed-sha
    docker image prune --all --force --filter "until=168h" >/dev/null
    echo "Déployé : $target"
    return 0
  fi

  echo "$target" > .git/failed-sha
  echo "Échec du déploiement de $target." >&2
  if [[ -n "$current" ]]; then
    echo "Retour à $current." >&2
    up "$current"
  fi
  return 1
}

up() {
  git checkout --quiet --force --detach "$1"
  IMAGE_TAG=$1 docker compose -f deploy/compose.yml up -d --remove-orphans --wait --wait-timeout 180
}

main "$@"
exit
