#!/usr/bin/sh

python3 main.py -vv --scheduler constant models/dfm-v10-constant test
python3 main.py -vv --scheduler linear models/dfm-v10-linear test
python3 main.py -vv --scheduler cosine models/dfm-v10-cosine test
python3 main.py -vv --scheduler sigmoid models/dfm-v10-sigmoid test
