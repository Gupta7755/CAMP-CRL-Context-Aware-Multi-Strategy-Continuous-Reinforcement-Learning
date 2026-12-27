#!/usr/bin/env bash
# Pushes the tested image to ECR and applies the Puppet configuration on the EC2 server.
# Run by .github/workflows/deploy.yml. Needs: AWS_REGION INSTANCE_ID ECR_URI PUBLIC_IP FRONTEND_ORIGIN
# LOCAL_IMAGE TAG; optional API_DOMAIN.
set -euo pipefail
cd "$(dirname "$0")"
export AWS_PAGER=""
for name in INSTANCE_ID ECR_URI PUBLIC_IP FRONTEND_ORIGIN; do
  [ -n "${!name:-}" ] || { echo "Set the GitHub variable $name (deploy/README.md)"; exit 1; }
done
for v in "$INSTANCE_ID" "$ECR_URI" "$PUBLIC_IP" "$FRONTEND_ORIGIN" "${API_DOMAIN:-}"; do
  [[ "$v" =~ ^[A-Za-z0-9:/.,-]*$ ]] || { echo "unexpected characters in '$v'"; exit 1; }
done
[[ "$FRONTEND_ORIGIN" == https://* ]] || { echo "Set the GitHub variable FRONTEND_ORIGIN to your Vercel address (https://...)"; exit 1; }

instance=$INSTANCE_ID
repo=$ECR_URI
registry=${repo%%/*}
url="https://${PUBLIC_IP//./-}.sslip.io"
[ -z "${API_DOMAIN:-}" ] || url="https://$API_DOMAIN"

echo "== Push image"
aws ecr get-login-password | docker login --username AWS --password-stdin "$registry"
docker tag "$LOCAL_IMAGE" "$repo:$TAG"
docker push -q "$repo:$TAG"

echo "== Wait for the server"
ping=
for _ in $(seq 40); do
  ping=$(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$instance" --query 'InstanceInformationList[0].PingStatus' --output text)
  [ "$ping" = Online ] && break
  sleep 10
done
[ "$ping" = Online ] || { echo "server is not online in Systems Manager"; exit 1; }

echo "== Apply Puppet on the server"
app_env=$(printf 'IMAGE=%s\nCORS_ORIGINS=%s\nSITE_ADDRESS=%s\nPUBLIC_DEMO=1\n' "$repo:$TAG" "$FRONTEND_ORIGIN" "${url#https://}" | base64 -w0)
script=$(cat <<REMOTE
set -e
cloud-init status --wait || true
mkdir -p /opt/signalsense && cd /opt/signalsense
echo 'DPkg::Lock::Timeout "300";' > /etc/apt/apt.conf.d/90lock-timeout
echo $app_env | base64 -d > app.env
echo $(base64 -w0 server/docker-compose.yml) | base64 -d > docker-compose.yml
echo $(base64 -w0 server/Caddyfile) | base64 -d > Caddyfile
echo $(base64 -w0 server/site.pp) | base64 -d > site.pp
command -v puppet >/dev/null || { apt-get update -q; DEBIAN_FRONTEND=noninteractive apt-get install -yq puppet-agent; }
rc=0; FACTER_ecr_registry=$registry puppet apply --detailed-exitcodes --color=false site.pp || rc=\$?
[ \$rc -eq 0 ] || [ \$rc -eq 2 ]
REMOTE
)
request=$(mktemp)
jq -n --arg i "$instance" --arg s "$script" \
  '{InstanceIds: [$i], DocumentName: "AWS-RunShellScript", Parameters: {commands: [$s], executionTimeout: ["1500"]}}' > "$request"
id=$(aws ssm send-command --cli-input-json "file://$request" --query Command.CommandId --output text)
status=Pending
while [[ "$status" =~ ^(Pending|InProgress|Delayed)$ ]]; do
  sleep 5
  result=$(aws ssm get-command-invocation --command-id "$id" --instance-id "$instance" --output json)
  status=$(jq -r .Status <<<"$result")
done
jq -r '.StandardOutputContent, .StandardErrorContent' <<<"$result"
[ "$status" = Success ] || { echo "server setup: $status"; exit 1; }

echo "== Check $url/health"
curl -fsS --retry 18 --retry-delay 10 --retry-all-errors --max-time 15 "$url/health"
echo
echo "Backend is live. Vercel variable: VITE_API_BASE=$url" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
