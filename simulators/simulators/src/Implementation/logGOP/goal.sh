#!/bin/bash

GOAL_DIR=./goal_files_litepie
BIN_DIR=./bin_litepie
TXT2BIN=./build_out/txt2bin

mkdir -p "$BIN_DIR"

echo "========== Converting GOAL to BIN =========="

for GOAL_FILE in "$GOAL_DIR"/*.goal; do

    FILENAME=$(basename "$GOAL_FILE" .goal)
    OUTPUT_BIN="$BIN_DIR/${FILENAME}.bin"

    $TXT2BIN -i "$GOAL_FILE" -o "$OUTPUT_BIN"

    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed: $FILENAME — skipping"
        continue
    fi

    echo "Done: ${FILENAME}.bin"
done

echo
echo "========== Done — BIN files in: $BIN_DIR =========="