#!/usr/bin/env bash
cd "/home/ferrarikazu/Adversarial Cognitive Model/RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V2.1"
# wait for download
while pgrep -f download_nanbeige >/dev/null; do sleep 30; done
echo "download finished at $(date)" >> /tmp/nanbeige_eval.log
PYTHONPATH=. /tmp/qwen-scratch/bin/python -m rhan.converse.eval --model nanbeige --offline --json >> /tmp/nanbeige_eval.log 2>&1
echo "eval exit $? at $(date)" >> /tmp/nanbeige_eval.log