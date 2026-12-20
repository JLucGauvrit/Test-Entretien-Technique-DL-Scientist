#!/usr/bin/env bash
# À lancer une fois sur la VM (Debian/Ubuntu) : sudo bash install.sh
set -euo pipefail

REPO_URL=https://github.com/JLucGauvrit/Test-Entretien-Technique-DL-Scientist.git
APP_DIR=/opt/detector-eval
RUN_USER=${SUDO_USER:?Lancer avec sudo depuis un utilisateur normal}

for cmd in git docker; do
  command -v "$cmd" >/dev/null || { echo "Installer d'abord : $cmd" >&2; exit 1; }
done
docker compose version >/dev/null

usermod -aG docker "$RUN_USER"
install -d -o "$RUN_USER" "$APP_DIR"
[[ -d "$APP_DIR/.git" ]] || sudo -u "$RUN_USER" git clone --branch main "$REPO_URL" "$APP_DIR"

cat > /etc/systemd/system/detector-eval-deploy.service <<EOF
[Unit]
Description=Déploiement de detector-eval depuis main
Wants=network-online.target
After=network-online.target docker.service

[Service]
Type=oneshot
User=$RUN_USER
SupplementaryGroups=docker
ExecStart=/usr/bin/env bash $APP_DIR/deploy/deploy.sh
EOF

cat > /etc/systemd/system/detector-eval-deploy.timer <<EOF
[Unit]
Description=Vérifie main toutes les 2 minutes

[Timer]
OnBootSec=1min
OnUnitInactiveSec=2min

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now detector-eval-deploy.timer
echo "Installé. Logs : journalctl -u detector-eval-deploy -f"
