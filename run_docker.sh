#!/bin/bash
# =====================================================
# RBC Cell Segmentation - Docker Training Script
# =====================================================
# Usage:
#   ./run_docker.sh train        - Build & Train
#   ./run_docker.sh predict      - Run prediction (folder or single image)
#   ./run_docker.sh predict /path/to/image.jpg  - Single image
#   ./run_docker.sh batch        - Batch prediction
#   ./run_docker.sh test         - Predict on test_unlabeled
#   ./run_docker.sh shell         - Interactive shell
#   ./run_docker.sh build         - Build only
# =====================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Project directory
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo -e "${GREEN}====================================================${NC}"
echo -e "${GREEN}  RBC Cell Segmentation - Docker Runner${NC}"
echo -e "${GREEN}====================================================${NC}"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}Error: Docker is not running!${NC}"
    echo -e "${YELLOW}Start Docker and try again.${NC}"
    exit 1
fi

# Function to build Docker
build_docker() {
    echo -e "\n${YELLOW}Building Docker container 'anemia'...${NC}"
    docker build -t anemia .
    echo -e "${GREEN}Docker built successfully!${NC}"
}

# Function to train
train_model() {
    echo -e "\n${YELLOW}Starting training...${NC}"
    docker-compose run --rm train
}

# Function to predict on folder or single image
predict_image() {
    local input_path="${1:-dataset/images/val}"
    echo -e "\n${YELLOW}Running prediction on: $input_path${NC}"
    
    # Check if input is a file or folder
    if [[ -f "$input_path" ]]; then
        # Single image - use predict-single service
        local image_name=$(basename "$input_path")
        echo -e "${GREEN}Processing single image: $image_name${NC}"
        docker-compose run --rm -e INPUT_PATH="$input_path" predict-single
    elif [[ -d "$input_path" ]]; then
        # Folder - use predict service
        echo -e "${GREEN}Processing folder: $input_path${NC}"
        docker-compose run --rm -e INPUT_PATH="$input_path" predict
    else
        echo -e "${RED}Error: Path does not exist: $input_path${NC}"
        echo -e "${YELLOW}Available folders:${NC}"
        echo "  - dataset/images/val"
        echo "  - dataset/images/train"
        echo "  - dataset/images/test_unlabeled"
        exit 1
    fi
}

# Function to batch predict on validation set
batch_predict() {
    echo -e "\n${YELLOW}Running batch prediction on dataset/images/val...${NC}"
    docker-compose run --rm predict-batch
}

# Function to predict on test set
predict_test() {
    echo -e "\n${YELLOW}Running prediction on dataset/images/test_unlabeled...${NC}"
    docker-compose run --rm predict-test
}

# Function to open shell
open_shell() {
    echo -e "\n${YELLOW}Opening interactive shell in Docker...${NC}"
    docker-compose run --rm shell
}

# Function to monitor TensorBoard
tensorboard() {
    echo -e "\n${YELLOW}Starting TensorBoard at http://localhost:6006${NC}"
    docker-compose up tensorboard
}

# Function to run full pipeline
full_pipeline() {
    echo -e "${GREEN}====================================================${NC}"
    echo -e "${GREEN}  Running Full Pipeline (Build -> Train -> Predict)${NC}"
    echo -e "${GREEN}====================================================${NC}"
    
    echo -e "\n${YELLOW}[1/3] Building Docker...${NC}"
    build_docker
    
    echo -e "\n${YELLOW}[2/3] Training model...${NC}"
    train_model
    
    echo -e "\n${YELLOW}[3/3] Running batch predictions...${NC}"
    batch_predict
    
    echo -e "\n${GREEN}====================================================${NC}"
    echo -e "${GREEN}  Pipeline Complete!${NC}"
    echo -e "${GREEN}====================================================${NC}"
    echo -e "Check results in: output/predictions/"
    echo -e "Open TensorBoard: docker-compose up tensorboard"
}

# Show help
show_help() {
    echo ""
    echo "Usage: ./run_docker.sh <command> [args]"
    echo ""
    echo "Commands:"
    echo "  build          Build Docker container"
    echo "  train          Train the model"
    echo "  predict        Run prediction on default folder (dataset/images/val)"
    echo "  predict <path> Run prediction on specific folder or image"
    echo "  batch          Run batch prediction on val set"
    echo "  test           Run prediction on test_unlabeled folder"
    echo "  shell          Open interactive shell"
    echo "  tensorboard    Start TensorBoard"
    echo "  all            Run full pipeline (build + train + predict)"
    echo "  help           Show this help"
    echo ""
    echo "Examples:"
    echo "  ./run_docker.sh predict                    # Process val folder"
    echo "  ./run_docker.sh predict dataset/images/train  # Process train folder"
    echo "  ./run_docker.sh predict dataset/images/val/4.jpg  # Single image"
    echo ""
}

# Main script logic
case "${1:-help}" in
    build)
        build_docker
        ;;
    train)
        train_model
        ;;
    predict)
        predict_image "$2"
        ;;
    batch)
        batch_predict
        ;;
    test)
        predict_test
        ;;
    shell)
        open_shell
        ;;
    tensorboard|tb)
        tensorboard
        ;;
    all|full|pipeline)
        full_pipeline
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        show_help
        exit 1
        ;;
esac

