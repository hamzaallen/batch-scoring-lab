# Marked sensitive because they contain the account number; read them with
# `scripts/aws.sh outputs` (masked) or `terraform output -raw <name>`.
output "models_bucket" {
  value     = aws_s3_bucket.models.id
  sensitive = true
}

output "ecr_repository_url" {
  value     = aws_ecr_repository.app.repository_url
  sensitive = true
}

output "github_role_arn" {
  value     = aws_iam_role.github_release.arn
  sensitive = true
}
