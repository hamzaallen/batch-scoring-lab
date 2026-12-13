terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # State in S3; bucket and region are given at init by scripts/aws.sh (they hold the account number)
  backend "s3" {
    key          = "base/terraform.tfstate"
    encrypt      = true
    use_lockfile = true # S3-native lock: two applies can never run at once
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Project   = "batch-scoring-lab"
      ManagedBy = "terraform"
    }
  }
}
