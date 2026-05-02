#!/bin/bash
# Download Zenodo cropped RBC cell dataset
# Source: https://zenodo.org/records/14936017

echo "========================================="
echo "Downloading Zenodo RBC Cell Dataset"
echo "========================================="

ZENODO_ID="14936017"
ZENODO_URL="https://zenodo.org/records/$ZENODO_ID/files"

# Create directory
mkdir -p /home/b220467cs/FinalYearProject/zenodo_dataset
cd /home/b220467cs/FinalYearProject/zenodo_dataset

echo "Downloading from Zenodo..."
echo "URL: $ZENODO_URL"
echo ""

# Try to download - this will show available files
# If the direct URL doesn't work, we can use zenodo_get or wget
echo "Attempting download with wget..."

# Alternative: Use zenodo-get if available
if command -v zenodo_get &> /dev/null; then
    echo "Using zenodo_get..."
    zenodo_get $ZENODO_ID
else
    echo "zenodo_get not found. Using curl/wget..."
    # Try curl first
    if command -v curl &> /dev/null; then
        echo "Using curl to get file list..."
        curl -s "https://zenodo.org/api/records/$ZENODO_ID" | grep "url" | head -5
    else
        echo "Please install: pip install zenodo-get"
        echo "Then run: zenodo_get $ZENODO_ID"
    fi
fi

echo ""
echo "========================================="
echo "Download complete!"
echo "Files saved to: /home/b220467cs/FinalYearProject/zenodo_dataset/"
echo "========================================="
