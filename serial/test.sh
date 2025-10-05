#!/bin/bash

# Define modes
modes=(0 1 64)

# Loop over all images in test_cases
for img_path in ../test_cases/*; do
    echo "Processing image: $img_path"
    # Extract just the filename and its name without extension
    img_name=$(basename "$img_path")
    img_name_noext="${img_name%.*}"

    # Loop over each mode
    for mode in "${modes[@]}"; do
        echo "Processing $img_name with mode $mode ..."
        ssh sisparter1@192.168.56.101 "
            mkdir -p ~/output && \
            time ~/serial $mode test_cases/$img_name ~/output/${img_name_noext}-${mode}.jpg > ~/output/serial-${img_name_noext}-${mode}.txt
        "
    done
done

scp -r sisparter1@192.168.56.101:~/output ./
