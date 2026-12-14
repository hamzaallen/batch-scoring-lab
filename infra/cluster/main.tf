# A practice session: network, Kubernetes (EKS) and PostgreSQL (RDS). Billed by the hour, so
# `scripts/aws.sh up` creates it and `scripts/aws.sh down` deletes it. No NAT gateway and no load
# balancer: the nodes reach the internet from public subnets, and the API is reached through
# `kubectl port-forward`. The database sits in private subnets, reachable from the cluster only.
# The API's pods reach the models bucket of infra/base through EKS Pod Identity: no keys.

data "aws_availability_zones" "available" {
  state = "available"
}

data "aws_caller_identity" "me" {}

data "aws_s3_bucket" "models" { # made by infra/base, which outlives every session
  bucket = "bsl-models-${data.aws_caller_identity.me.account_id}"
}

locals {
  name = "bsl"
  azs  = slice(data.aws_availability_zones.available.names, 0, 2) # EKS and RDS both need two zones
}

# ---------------------------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------------------------
resource "aws_vpc" "this" {
  cidr_block           = "10.42.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = local.name }
}

resource "aws_internet_gateway" "this" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = local.name }
}

resource "aws_subnet" "public" { # nodes: public IPs reach ECR and GitHub without a NAT gateway
  count                   = 2
  vpc_id                  = aws_vpc.this.id
  cidr_block              = cidrsubnet(aws_vpc.this.cidr_block, 8, count.index)
  availability_zone       = local.azs[count.index]
  map_public_ip_on_launch = true
  tags                    = { Name = "${local.name}-public-${local.azs[count.index]}" }
}

resource "aws_subnet" "private" { # the database: no route to the internet at all
  count             = 2
  vpc_id            = aws_vpc.this.id
  cidr_block        = cidrsubnet(aws_vpc.this.cidr_block, 8, 10 + count.index)
  availability_zone = local.azs[count.index]
  tags              = { Name = "${local.name}-private-${local.azs[count.index]}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.this.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.this.id
  }
  tags = { Name = "${local.name}-public" }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

# S3 traffic from the nodes stays on the AWS network instead of crossing the internet gateway.
# A gateway endpoint is free: it is a route in the route table, not a machine.
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.this.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.public.id]
  tags              = { Name = "${local.name}-s3" }
}

# ---------------------------------------------------------------------------------------------
# EKS: the control plane (run by AWS) and two worker nodes
# ---------------------------------------------------------------------------------------------
data "aws_iam_policy_document" "eks_assume" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "Service"
      identifiers = ["eks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "cluster" {
  name               = "${local.name}-eks-cluster"
  assume_role_policy = data.aws_iam_policy_document.eks_assume.json
}

resource "aws_iam_role_policy_attachment" "cluster" {
  role       = aws_iam_role.cluster.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

resource "aws_eks_cluster" "this" {
  name     = local.name
  role_arn = aws_iam_role.cluster.arn
  # no version: each session gets the newest Kubernetes that EKS offers

  access_config {
    authentication_mode                         = "API"
    bootstrap_cluster_creator_admin_permissions = true # whoever runs Terraform (hamza-admin) can use kubectl
  }

  upgrade_policy {
    support_type = "STANDARD" # never the 6x more expensive extended support
  }

  vpc_config {
    subnet_ids              = aws_subnet.public[*].id
    endpoint_public_access  = true # kubectl from your laptop
    endpoint_private_access = true # nodes talk to the control plane inside the VPC
  }

  depends_on = [aws_iam_role_policy_attachment.cluster]
}

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "nodes" {
  name               = "${local.name}-eks-nodes"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy_attachment" "nodes" { # join the cluster, give pods IPs, pull from ECR
  for_each   = toset(["AmazonEKSWorkerNodePolicy", "AmazonEKS_CNI_Policy", "AmazonEC2ContainerRegistryPullOnly"])
  role       = aws_iam_role.nodes.name
  policy_arn = "arn:aws:iam::aws:policy/${each.value}"
}

resource "aws_eks_node_group" "default" {
  cluster_name    = aws_eks_cluster.this.name
  node_group_name = "default"
  node_role_arn   = aws_iam_role.nodes.arn
  subnet_ids      = aws_subnet.public[*].id
  instance_types  = var.node_instance_types
  capacity_type   = var.node_spot ? "SPOT" : "ON_DEMAND"

  scaling_config {
    desired_size = 2
    min_size     = 2
    max_size     = 2
  }

  update_config {
    max_unavailable = 1
  }

  depends_on = [aws_iam_role_policy_attachment.nodes]
}

resource "aws_eks_addon" "metrics_server" { # CPU metrics for the HorizontalPodAutoscaler
  cluster_name = aws_eks_cluster.this.name
  addon_name   = "metrics-server"
  depends_on   = [aws_eks_node_group.default]
}

# ---------------------------------------------------------------------------------------------
# EKS Pod Identity: AWS credentials for one ServiceAccount, without keys. An agent on each node
# (this add-on) trades the pod's ServiceAccount token for short-lived credentials of the role that
# the association names. The node role may ask for them (AmazonEKSWorkerNodePolicy); only pods
# running as bsl/bsl-serve get this role.
# ---------------------------------------------------------------------------------------------
resource "aws_eks_addon" "pod_identity" {
  cluster_name = aws_eks_cluster.this.name
  addon_name   = "eks-pod-identity-agent"
  depends_on   = [aws_eks_node_group.default]
}

locals {
  serve_namespace       = "bsl"
  serve_service_account = "bsl-serve" # the chart's <release>-serve, release bsl
}

data "aws_iam_policy_document" "serve_trust" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "Service"
      identifiers = ["pods.eks.amazonaws.com"]
    }
    # Pod Identity tags each session with the pod's namespace and ServiceAccount: the role trusts
    # only those, even if another association pointed at it by mistake
    condition {
      test     = "StringEquals"
      variable = "aws:RequestTag/kubernetes-namespace"
      values   = [local.serve_namespace]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:RequestTag/kubernetes-service-account"
      values   = [local.serve_service_account]
    }
  }
}

resource "aws_iam_role" "serve" {
  name               = "${local.name}-serve"
  description        = "The API's pods (EKS Pod Identity): read the models, write the request log"
  assume_role_policy = data.aws_iam_policy_document.serve_trust.json
}

# least privilege: list and read under models/, add objects under live/; nothing else. The API
# cannot overwrite a model, delete anything, or read the request log back.
data "aws_iam_policy_document" "serve" {
  statement {
    sid       = "ListModels"
    actions   = ["s3:ListBucket"]
    resources = [data.aws_s3_bucket.models.arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["models/*"]
    }
  }

  statement {
    sid       = "ReadModels"
    actions   = ["s3:GetObject"]
    resources = ["${data.aws_s3_bucket.models.arn}/models/*"]
  }

  statement {
    sid       = "WriteRequestLog"
    actions   = ["s3:PutObject"]
    resources = ["${data.aws_s3_bucket.models.arn}/live/*"]
  }
}

resource "aws_iam_role_policy" "serve" {
  name   = "models-and-request-log"
  role   = aws_iam_role.serve.id
  policy = data.aws_iam_policy_document.serve.json
}

resource "aws_eks_pod_identity_association" "serve" {
  cluster_name    = aws_eks_cluster.this.name
  namespace       = local.serve_namespace
  service_account = local.serve_service_account
  role_arn        = aws_iam_role.serve.arn
}

# ---------------------------------------------------------------------------------------------
# RDS PostgreSQL: private, encrypted, reachable only from the cluster. AWS keeps the password in
# Secrets Manager (it never appears in Terraform's state); scripts/aws.sh hands it to the cluster.
# ---------------------------------------------------------------------------------------------
resource "aws_db_subnet_group" "this" {
  name       = local.name
  subnet_ids = aws_subnet.private[*].id
}

resource "aws_security_group" "db" {
  name        = "${local.name}-db"
  description = "PostgreSQL, from the EKS cluster only"
  vpc_id      = aws_vpc.this.id
}

resource "aws_vpc_security_group_ingress_rule" "db_from_cluster" {
  security_group_id            = aws_security_group.db.id
  referenced_security_group_id = aws_eks_cluster.this.vpc_config[0].cluster_security_group_id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
  description                  = "nodes and pods of the EKS cluster"
}

resource "aws_db_instance" "this" {
  identifier                  = local.name
  engine                      = "postgres"
  engine_version              = "18"
  instance_class              = var.db_instance_class
  allocated_storage           = 20
  storage_type                = "gp3"
  storage_encrypted           = true
  db_name                     = "bsl"
  username                    = "bsl"
  manage_master_user_password = true # generated and stored in Secrets Manager by RDS
  db_subnet_group_name        = aws_db_subnet_group.this.name
  vpc_security_group_ids      = [aws_security_group.db.id]
  publicly_accessible         = false
  multi_az                    = false # a standby in a second zone doubles the price: not for practice
  backup_retention_period     = 1
  skip_final_snapshot         = true # a practice session: its bookings go with it
  deletion_protection         = false
  apply_immediately           = true
}
