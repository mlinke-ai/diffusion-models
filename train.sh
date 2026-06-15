#!/usr/bin/sh

#python3 main.py --scheduler constant models/dfm-v10-constant train $1 --nohup 5
#python3 main.py --scheduler linear models/dfm-v10-linear train $1 --nohup 5
#python3 main.py --scheduler cosine models/dfm-v10-cosine train $1 --nohup 5
#python3 main.py --scheduler sigmoid models/dfm-v10-sigmoid train $1 --nohup 5

python3 main.py --scheduler cosine --scheduler-args ds=3.0 -- models/dfm-v10-1 train $1 --nohup 5
python3 main.py --scheduler sigmoid --scheduler-args start=-1.0 -- models/dfm-v10-2 train $1 --nohup 5
python3 main.py --scheduler sigmoid --scheduler-args start=-1.0 tau=0.075 -- models/dfm-v10-3 train $1 --nohup 5
