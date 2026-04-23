#!/usr/bin/sh

python3 main.py models/dfm-v7 train 25 --nohup 5
python3 main.py models/dfm-v7 train 25 --upscaler --nohup 5
