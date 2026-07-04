output "public_ip" {

  value = aws_eip.mlops_eip.public_ip
}

output "ec2_public_dns" {

  value = aws_instance.mlops_server.public_dns
}