#!/usr/bin/sh

python3 main.py models/dfm-v5 train 50 --nohup 5
python3 main.py models/dfm-v5 train 50 --upscaler --nohup 5
