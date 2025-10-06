#!/bin/bash

DATA_ARCHIVE="data.zip"
DATA_DIR="./data"

wget -O "$DATA_ARCHIVE" "https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/all.zip"
unzip "$DATA_ARCHIVE" -d "$DATA_DIR"