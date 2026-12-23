# Déploiement sur la VM Proxmox

`push` sur `main` → GitHub Actions construit, teste et publie les images sur GHCR →
la VM les récupère (timer systemd, toutes les 2 min). Aucun port entrant, aucun secret.

## Mise en place (une fois)

1. Fusionner dans `main` et attendre que le workflow **CI/CD** soit vert.
2. Sur GitHub, *Profil → Packages*, passer `detector-eval-backend` et
   `detector-eval-frontend` en visibilité **Public** (privés par défaut).
   Sinon : `docker login ghcr.io` sur la VM avec un token `read:packages`.
3. Sur la VM (Debian/Ubuntu, avec Docker et le plugin compose) :

   ```bash
   sudo apt install -y git curl
   curl -fsSL https://get.docker.com | sudo sh   # si Docker n'est pas installé
   curl -fsSLO https://raw.githubusercontent.com/JLucGauvrit/Test-Entretien-Technique-DL-Scientist/main/deploy/install.sh
   sudo bash install.sh
   ```

L'interface est sur `http://<ip-de-la-vm>:7860`, la documentation du code sur le même port, à `/doc/`. L'API n'écoute que sur la VM ;
pour l'ouvrir au réseau local, ajouter `API_BIND=0.0.0.0` dans `/opt/detector-eval/deploy/.env`.

## Exploitation

- Logs : `journalctl -u detector-eval-deploy`
- Forcer un déploiement : `sudo systemctl start detector-eval-deploy`
- Si une version ne démarre pas, la précédente est relancée et le commit fautif n'est
  plus réessayé (supprimer `/opt/detector-eval/.git/failed-sha` pour réessayer).
