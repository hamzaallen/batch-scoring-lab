variable "region" {
  type    = string
  default = "eu-west-1"
}

variable "github_repo" {
  description = "owner/name of the GitHub repository whose release workflow may push images"
  type        = string
  default     = "hamzaallen/batch-scoring-lab"
}

variable "github_sub_prefix" {
  description = "How GitHub names the repository in its OIDC tokens; repositories created after 15 July 2026 include owner and repository IDs (scripts/aws.sh looks it up)"
  type        = string

  validation {
    condition     = can(regex("^repo:[^/:]+/[^/:]+$", var.github_sub_prefix))
    error_message = "Expected a prefix like repo:owner/name or repo:owner@id/name@id."
  }
}

variable "releases_kept" {
  description = "Releases whose images stay in ECR (each release: one cycle image, one API image)"
  type        = number
  default     = 3
}
