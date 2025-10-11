INPUT_DIR="../test_cases"
OUTPUT_DIR="./open_mp/output-mp"

mkdir -p "$OUTPUT_DIR"

MODES=(0 1 64)
NUM_THREADS=(2 4 8)

for input_file in "$INPUT_DIR"/*; do
    filename=$(basename -- "$input_file")
    name="${filename%.*}"

    for mode in "${MODES[@]}"; do
        for threads in "${NUM_THREADS[@]}"; do
            export OMP_NUM_THREADS=$threads
            output_image="${OUTPUT_DIR}/${name}-${mode}-${threads}.jpg"
            output_text="${OUTPUT_DIR}/${name}-${mode}-${threads}.txt"

            echo "Menjalankan: ./mp $mode $input_file $output_image > $output_text dengan $threads threads"
            ./mp "$mode" "$input_file" "$output_image" > "$output_text"
        done
    done
done

echo "Semua proses selesai! Hasil tersimpan di $OUTPUT_DIR"