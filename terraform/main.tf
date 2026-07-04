provider "aws" {
  region = var.aws_region
}

# ----------------------------------------------------
# SSH Key Pair
# ----------------------------------------------------

resource "aws_key_pair" "mlops_key" {

  key_name = var.key_name

  public_key = file("~/.ssh/mlops-key.pub")
}

# ----------------------------------------------------
# Security Group
# ----------------------------------------------------

resource "aws_security_group" "mlops_sg" {

  name = "mlops-security-group"

  ingress {
    description = "SSH"

    from_port = 22
    to_port   = 22

    protocol = "tcp"

    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "FastAPI"

    from_port = 8000
    to_port   = 8000

    protocol = "tcp"

    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "Prometheus"

    from_port = 9090
    to_port   = 9090

    protocol = "tcp"

    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "Grafana"

    from_port = 3000
    to_port   = 3000

    protocol = "tcp"

    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {

    from_port = 0
    to_port   = 0

    protocol = "-1"

    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ----------------------------------------------------
# EC2 Instance
# ----------------------------------------------------

resource "aws_instance" "mlops_server" {

  ami = "ami-05cf1e9f73fbad2e2"

  instance_type = var.instance_type

  key_name = aws_key_pair.mlops_key.key_name

  vpc_security_group_ids = [
    aws_security_group.mlops_sg.id
  ]

  tags = {
    Name = "mlops-inference-server"
  }
}

# ----------------------------------------------------
# Elastic IP
# ----------------------------------------------------

resource "aws_eip" "mlops_eip" {

  instance = aws_instance.mlops_server.id
}