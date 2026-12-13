output "cluster_name" {
  value = aws_eks_cluster.this.name
}

output "db_endpoint" {
  value = aws_db_instance.this.address
}

output "db_secret_arn" { # the secret RDS manages; the ARN holds the account number
  value     = aws_db_instance.this.master_user_secret[0].secret_arn
  sensitive = true
}
