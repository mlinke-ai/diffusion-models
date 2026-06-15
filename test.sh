#!/usr/bin/sh

#python3 main.py -vv --scheduler constant models/dfm-v10-constant test
#python3 main.py -vv --scheduler linear models/dfm-v10-linear test
#python3 main.py -vv --scheduler cosine models/dfm-v10-cosine test
#python3 main.py -vv --scheduler sigmoid models/dfm-v10-sigmoid test

python3 main.py -vv --scheduler cosine --scheduler-args ds=3.0 -- models/dfm-v10-1 test
python3 main.py -vv --scheduler sigmoid --scheduler-args start=-1.0 -- models/dfm-v10-2 test
python3 main.py -vv --scheduler sigmoid --scheduler-args start=-1.0 tau=0.075 -- models/dfm-v10-3 test
