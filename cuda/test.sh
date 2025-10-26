#!/bin/bash

# Direktori input & output
INPUT_DIR="../test_cases"
OUTPUT_DIR="./output-cuda"

# Buat folder output kalau belum ada
mkdir -p "$OUTPUT_DIR"

MODES=(0 1 64) 
RESULT_FILE="test.md"

echo "| Image Name | Mode | Input Time (ms) | Init Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |" > "$RESULT_FILE"
echo "| ----------- | ---- | --------------- | --------------- | -------------------- | ---------------- | --------------- |" >> "$RESULT_FILE"

extract_timing() {
    local txt_file=$1
    local input_time=$(grep "Input" "$txt_file" | awk '{print $3}')
    local init_time=$(grep "Initialization" "$txt_file" | awk '{print $3}')
    local processing_time=$(grep "Processing" "$txt_file" | awk '{print $3}')
    local output_time=$(grep "Output" "$txt_file" | awk '{print $3}')

    local total_time=$(awk "BEGIN {printf \"%.2f\", $input_time + $init_time + $processing_time + $output_time}")

    echo "$input_time|$init_time|$processing_time|$output_time|$total_time"
}

for input_file in "$INPUT_DIR"/*; do
    filename=$(basename -- "$input_file")
    name="${filename%.*}"

    for mode in "${MODES[@]}"; do
        output_image="${OUTPUT_DIR}/${name}-${mode}.jpg"
        output_text="${OUTPUT_DIR}/${name}-${mode}.txt"

        echo "Menjalankan: ./cuda $mode $input_file $output_image > $output_text"
        ./cuda "$mode" "$input_file" "$output_image" > "$output_text"

        timing_data=$(extract_timing "$output_text")

        IFS='|' read -r input_time init_time processing_time output_time total_time <<< "$timing_data"

        echo "| $name | $mode | $input_time | $init_time | $processing_time | $output_time | $total_time |" >> "$RESULT_FILE"
    done
done

echo "========================================================"
echo "Semua pengujian selesai!"
echo "Hasil gambar tersimpan di: $OUTPUT_DIR"
echo "Tabel hasil tersimpan di:  $RESULT_FILE"
echo "========================================================"
