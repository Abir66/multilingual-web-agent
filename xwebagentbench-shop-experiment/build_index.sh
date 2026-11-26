#!/bin/bash
# Build the search index for the 5 languages we ran (about 1.5 min each, about 1 GB). Needs the data download and the xwebagentbench conda env.
# ours: upstream reset_index.sh loops over 15 languages; this loops over 5.
cd "$(dirname "$0")"
for language in en hi zh ru es; do
    echo "Processing language: $language"
    cd search_engine
    mkdir -p "$language"
    cp run_indexing.sh "$language"
    cd "$language"
    chmod +x ./run_indexing.sh
    mkdir -p resources resources_100 resources_1k resources_100k
    cd ..
    python convert_product_file_format.py --language "$language"
    cd "$language"
    mkdir -p indexes
    ./run_indexing.sh
    cd ../..
done
