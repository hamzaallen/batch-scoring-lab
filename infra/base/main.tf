data "aws_caller_identity" "me" {}

locals {
  name = "batch-scoring-lab"
}

# ---------------------------------------------------------------------------------------------
# Models bucket: model bundles (models/) and the API's request log (live/). Private, versioned,
# encrypted; old versions expire after 30 days, request logs after 90.
# ---------------------------------------------------------------------------------------------
resource "aws_s3_bucket" "models" {
  bucket        = "bsl-models-${data.aws_caller_identity.me.account_id}"
  force_destroy = true # a learning account: `scripts/aws.sh destroy` may remove it with its content
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    id     = "expire-old-versions"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }

  rule {
    id     = "expire-request-logs"
    status = "Enabled"
    filter {
      prefix = "live/"
    }
    expiration {
      days = 90
    }
  }
}

# ---------------------------------------------------------------------------------------------
# Image registry: each release pushes v<version> (cycle) and serve-v<version> (API).
# Tags are immutable: a release tag always means the same image.
# ---------------------------------------------------------------------------------------------
resource "aws_ecr_repository" "app" {
  name                 = local.name
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true # basic vulnerability scan of every pushed image
  }

  encryption_configuration {
    encryption_type = "AES256"
  }
}

# One rule per image family, matched by tag: a count over "any" would also count index and
# attestation manifests, which are not releases.
resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "keep the newest ${var.releases_kept} cycle images (v*)"
        selection = {
          tagStatus      = "tagged"
          tagPatternList = ["v*"]
          countType      = "imageCountMoreThan"
          countNumber    = var.releases_kept
        }
        action = { type = "expire" }
      },
      {
        rulePriority = 2
        description  = "keep the newest ${var.releases_kept} API images (serve-v*)"
        selection = {
          tagStatus      = "tagged"
          tagPatternList = ["serve-v*"]
          countType      = "imageCountMoreThan"
          countNumber    = var.releases_kept
        }
        action = { type = "expire" }
      },
      {
        rulePriority = 3
        description  = "remove untagged leftovers after a day (never those still referenced by a tagged image)"
        selection = {
          tagStatus   = "untagged"
          countType   = "sinceImagePushed"
          countUnit   = "days"
          countNumber = 1
        }
        action = { type = "expire" }
      },
    ]
  })
}

# ---------------------------------------------------------------------------------------------
# GitHub Actions -> AWS without stored keys (OIDC). GitHub signs a short-lived token for each
# job; AWS checks the signature and the claims below, then hands out credentials for one hour.
# ---------------------------------------------------------------------------------------------
resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    # only this repository, and only when a release tag (v*) is pushed
    condition {
      test     = "StringLike"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["${var.github_sub_prefix}:ref:refs/tags/v*"]
    }
  }
}

resource "aws_iam_role" "github_release" {
  name                 = "bsl-github-release"
  description          = "Assumed by the release-image workflow of ${var.github_repo} to push images to ECR"
  assume_role_policy   = data.aws_iam_policy_document.github_trust.json
  max_session_duration = 3600
}

# least privilege: log in to ECR, push to this one repository, nothing else
data "aws_iam_policy_document" "push_images" {
  statement {
    sid       = "LogInToEcr"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PushToOneRepository"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.app.arn]
  }
}

resource "aws_iam_role_policy" "push_images" {
  name   = "push-images"
  role   = aws_iam_role.github_release.id
  policy = data.aws_iam_policy_document.push_images.json
}
