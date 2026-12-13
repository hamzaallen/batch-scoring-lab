variable "region" {
  type    = string
  default = "eu-west-1"
}

variable "node_instance_types" {
  description = "EC2 types for the two Kubernetes nodes. t3.small is eligible on the Free account plan; m7i-flex.large (8 GiB) too, if memory runs short"
  type        = list(string)
  default     = ["t3.small"]
}

variable "node_spot" {
  description = "Spot nodes: about a third of the price, but AWS may take them back at short notice"
  type        = bool
  default     = false
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.micro"
}
