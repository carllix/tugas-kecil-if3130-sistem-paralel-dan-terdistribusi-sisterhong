#!/bin/bash

SERIAL_DIR="output-serial"
PARALLEL_DIR="output-mp"
PARALLEL_SUFFIX="-2"

if ! command -v magick &> /dev/null; then
    echo "Error: ImageMagick (magick command) tidak ditemukan."
    echo "Silakan install ImageMagick versi 7 atau lebih baru."
    exit 1
fi

if [ ! -d "$SERIAL_DIR" ]; then
    echo "Error: Direktori serial '$SERIAL_DIR' tidak ditemukan."
    exit 1
fi

if [ ! -d "$PARALLEL_DIR" ]; then
    echo "Error: Direktori paralel '$PARALLEL_DIR' tidak ditemukan."
    exit 1
fi

echo "Memulai perbandingan gambar..."
echo "Direktori Serial: $SERIAL_DIR"
echo "Direktori Paralel: $PARALLEL_DIR"
echo "===================================================="
echo ""

for serial_file in "$SERIAL_DIR"/*.jpg; do
    [ -e "$serial_file" ] || continue

    base_name=$(basename "$serial_file" .jpg)
    parallel_file="${PARALLEL_DIR}/${base_name}${PARALLEL_SUFFIX}.jpg"

    echo "--- Memproses: $(basename "$serial_file") ---"

    if [ ! -f "$parallel_file" ]; then
        echo "File paralel '$parallel_file' tidak ditemukan. Melewati perbandingan."
        echo ""
        continue
    fi

    diff_output=$(magick compare -metric MAE "$serial_file" "$parallel_file" null: 2>&1)
    avg_diff=$(echo "$diff_output" | awk '{print $1}')

    echo "File Serial  : $serial_file"
    echo "File Paralel : $parallel_file"
    echo "Perbedaan Rata-Rata (MAE): $avg_diff"
    echo ""

    echo "Sampel Piksel (region 5x5 di 10,10) dari Gambar SERIAL:"
    magick "$serial_file" -crop 5x5+10+10 txt:- | sed '1d;s/://'

    echo ""
    echo "Sampel Piksel (region 5x5 di 10,10) dari Gambar PARALEL:"
    magick "$parallel_file" -crop 5x5+10+10 txt:- | sed '1d;s/://'

    echo "----------------------------------------------------"
    echo ""
done

echo "Perbandingan selesai."