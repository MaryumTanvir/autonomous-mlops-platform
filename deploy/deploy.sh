#!/bin/bash

#Before using deploy.sh:
    # chmod +x deploy/deploy.sh
# =========================================================
# MLOps Deployment Script
# =========================================================
# This script:
# 1. Builds the Docker image
# 2. Tags the image for AWS ECR
# 3. Pushes the image to ECR
# 4. SSHes into EC2
# 5. Pulls the latest image
# 6. Stops old container
# 7. Runs new container
# =========================================================

set -e

# =========================================================
# CONFIGURATION
# =========================================================

AWS_REGION="us-east-1"

AWS_ACCOUNT_ID="567119267489"

ECR_REPOSITORY="mlops-inference-api"

IMAGE_TAG="latest"

EC2_USER="ubuntu"

EC2_HOST="18.235.188.12"

SSH_KEY_PATH="$HOME/.ssh/mlops-key"

CONTAINER_NAME="mlops-api"

LOCAL_IMAGE_NAME="mlops-inference-api"

ECR_IMAGE_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPOSITORY}:${IMAGE_TAG}"

# =========================================================
# BUILD DOCKER IMAGE
# =========================================================

echo "=================================================="
echo "Building Docker image..."
echo "=================================================="

docker build -t ${LOCAL_IMAGE_NAME} .

# =========================================================
# TAG IMAGE FOR ECR
# =========================================================

echo "=================================================="
echo "Tagging Docker image..."
echo "=================================================="

docker tag ${LOCAL_IMAGE_NAME}:${IMAGE_TAG} ${ECR_IMAGE_URI}

# =========================================================
# LOGIN TO AWS ECR
# =========================================================

echo "=================================================="
echo "Logging into AWS ECR..."
echo "=================================================="

aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

# =========================================================
# PUSH IMAGE TO ECR
# =========================================================

echo "=================================================="
echo "Pushing image to ECR..."
echo "=================================================="

docker push ${ECR_IMAGE_URI}

# =========================================================
# DEPLOY TO EC2
# =========================================================

echo "=================================================="
echo "Deploying container on EC2..."
echo "=================================================="

ssh -i ${SSH_KEY_PATH} ${EC2_USER}@${EC2_HOST} << EOF

echo "Logging into ECR on EC2..."

aws ecr get-login-password --region ${AWS_REGION} | sudo docker login --username AWS --password-stdin ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

echo "Pulling latest image..."

sudo docker pull ${ECR_IMAGE_URI}

echo "Stopping old container..."

sudo docker stop ${CONTAINER_NAME} || true

echo "Removing old container..."

sudo docker rm ${CONTAINER_NAME} || true

echo "Starting new container..."

sudo docker run -d \
  -p 8000:8000 \
  --name ${CONTAINER_NAME} \
  ${ECR_IMAGE_URI}

echo "Deployment completed successfully."

EOF

# =========================================================
# FINAL MESSAGE
# =========================================================

echo "=================================================="
echo "Deployment completed successfully!"
echo "=================================================="

echo "Health Endpoint:"
echo "http://${EC2_HOST}:8000/health"

echo "Metrics Endpoint:"
echo "http://${EC2_HOST}:8000/metrics"

echo "Swagger Docs:"
echo "http://${EC2_HOST}:8000/docs"