#!/usr/bin/env bash
# One-time setup so that every push to main auto-deploys to the AWS server. Run on your MAC, in the project folder:
#   bash scripts/setup_autodeploy.sh ~/Downloads/dmca_dev_server.pem 54.221.95.225 ec2-user
# It (1) creates a deploy-only SSH key, (2) authorises it on the server, (3) tests the login with it,
# (4) puts the 3 secrets into your GitHub repo if the `gh` CLI is installed and logged in, else prints them for you.
set -euo pipefail
PEM="${1:?usage: setup_autodeploy.sh <server.pem> <server-ip> [user]}"; HOST="${2:?server ip}"; USER_="${3:-ec2-user}"
KEY="$HOME/.ssh/niftybot_deploy"
mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"; chmod 400 "$PEM"

if [ ! -f "$KEY" ]; then
  echo "==> creating deploy key $KEY"
  ssh-keygen -t ed25519 -N "" -C "github-actions-niftybot-deploy" -f "$KEY" >/dev/null
fi

echo "==> authorising the deploy key on the server"
PUB="$(cat "$KEY.pub")"
ssh -i "$PEM" -o StrictHostKeyChecking=accept-new "$USER_@$HOST" \
  "mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && (grep -qF '$PUB' ~/.ssh/authorized_keys || echo '$PUB' >> ~/.ssh/authorized_keys) && chmod 600 ~/.ssh/authorized_keys"

echo "==> testing login with the deploy key (and passwordless sudo)"
ssh -i "$KEY" -o IdentitiesOnly=yes "$USER_@$HOST" 'echo login-ok as $(whoami); sudo -n true && echo sudo-ok'

REPO="$(git config --get remote.origin.url | sed -E 's#^(git@github.com:|https://github.com/)##; s#\.git$##')"
echo "==> GitHub repo: $REPO"
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh secret set DEPLOY_HOST --repo "$REPO" --body "$HOST"
  gh secret set DEPLOY_USER --repo "$REPO" --body "$USER_"
  gh secret set DEPLOY_SSH_KEY --repo "$REPO" < "$KEY"
  echo "==> secrets saved in GitHub."
else
  echo
  echo "gh CLI not available/logged in: add the secrets by hand."
  echo "Open: https://github.com/$REPO/settings/secrets/actions  -> New repository secret"
  echo "  DEPLOY_HOST    = $HOST"
  echo "  DEPLOY_USER    = $USER_"
  echo "  DEPLOY_SSH_KEY = (the private key text, now copied to your clipboard)"
  command -v pbcopy >/dev/null && pbcopy < "$KEY" && echo "  (private key copied; paste it into DEPLOY_SSH_KEY)"
fi
echo
echo "NEXT: git add -A && git commit -m 'Auto-deploy' && git push   -> then watch the Actions tab."
