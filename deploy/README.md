# Hosting: dashboard on Vercel, backend on AWS EC2

```
git push ─┬─> Vercel: builds and publishes the dashboard
          └─> GitHub Actions: tests ─> Docker image ─> ECR ─> Puppet on EC2 pulls and starts it

Browser ──https──> Vercel        Browser ──https + wss──> EC2: Caddy ─> backend container (FastAPI + SUMO + YOLOX)
```

| File | Purpose |
|---|---|
| `../.github/workflows/deploy.yml` | The pipeline |
| `../Dockerfile`, `seed.tar.gz` | Backend image and the saved results the dashboard shows |
| `aws/stack.yaml` | AWS resources: server, fixed IP, firewall, image registry, pipeline login |
| `release.sh` | Pipeline step: push the image, apply Puppet on the server, check `/health` |
| `server/` | What runs on the server: Puppet manifest, Docker Compose, Caddy (HTTPS) |

## One-time setup

1. **Push** the project to GitHub. Tests run; the deploy job is skipped until step 4.
2. **Vercel:** Add New > Project, import the repository, set **Root Directory** to `frontend`, deploy. Note the address.
3. **AWS:** create the resources with the template below, or by hand in the console (EC2 server, fixed IP, ECR
   registry, IAM roles). For the template, log in to the console, open **CloudShell** (the `>_` icon) and run:

   ```bash
   export AWS_REGION=ap-south-2
   curl -fsSLO https://raw.githubusercontent.com/Gupta7755/CAMP-CRL-Context-Aware-Multi-Strategy-Continuous-Reinforcement-Learning/main/deploy/aws/stack.yaml
   aws cloudformation deploy --stack-name signalsense --template-file stack.yaml --capabilities CAPABILITY_IAM
   aws cloudformation describe-stacks --stack-name signalsense --query 'Stacks[0].Outputs[].[OutputKey,OutputValue]' --output table
   ```

   If it fails because the GitHub identity provider already exists, delete the failed stack and add
   `--parameter-overrides CreateGitHubProvider=false`.
4. **GitHub:** Settings > Secrets and variables > Actions > **Variables** tab. Add `AWS_ROLE_ARN` (`DeployRoleArn` from
   the table), `AWS_REGION` (`ap-south-2`), `INSTANCE_ID`, `PUBLIC_IP`, `ECR_URI` (`RepositoryUri`) and `FRONTEND_ORIGIN` (the Vercel address, no slash at the end).
   Then Actions > CI/CD > **Run workflow**.
5. **Vercel:** Settings > Environment Variables, add `VITE_API_BASE` = `BackendUrl` from the table. Then redeploy;
   Vite reads the value at build time.

From then on, every push to `main` releases both parts. No AWS access keys are needed anywhere.

Own domain for the backend: point an A record at the server's IP, set the GitHub variable `API_DOMAIN`, run the
pipeline again and update `VITE_API_BASE`.

## Cost

Sized for the AWS free tier: one `t3.micro`, 20 GB disk, CPU bursting capped. The free tier is limited by time or
credits depending on when the account was created, and also depends on what else the account runs. Set a budget alert
in AWS Billing.

**Delete everything and stop the cost:** `aws cloudformation delete-stack --stack-name signalsense --region ap-south-2`

## Public mode

There is no login, so the server runs with `CAMP_PUBLIC_DEMO=1`. Visitors can view everything, start and stop the live
simulation, and use the synthetic cameras and advisory. Changing cameras or configuration and running experiments
return "Turned off on the public demo". The live simulation is shared: all visitors see the same run.

## Operate

- Shell on the server (there is no SSH): EC2 > the server > Connect > Session Manager
- Logs: `cd /opt/signalsense && sudo docker compose --env-file app.env logs --tail 100`
- Undo a bad release: revert the commit and push

## Try it locally

    docker build -t signalsense-backend .
    docker run --rm -p 8000:8000 signalsense-backend
