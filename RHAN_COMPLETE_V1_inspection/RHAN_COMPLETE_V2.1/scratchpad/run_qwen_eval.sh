#!/usr/bin/env bash
cd "/home/ferrarikazu/Adversarial Cognitive Model/RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V2.1"
PYTHONPATH=. /tmp/qwen-scratch/bin/python -m rhan.converse.eval --model qwen2.5-0.5b --offline --json > /tmp/qwen_planted.json 2>&1
echo "exit $? at $(date)" >> /tmp/qwen_planted.json
