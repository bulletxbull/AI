#!/bin/sh
# Refresh the interim chat model: archive the current one, rebuild SFT data, fine-tune the latest pre-training
# checkpoint for conversation (1 epoch), then resume pre-training. The already running `after-pretrain`
# watcher is left alone (it runs the final SFT when pre-training completes).
cd "$HOME/aether" || exit 1
R="$HOME/.aether/runs"
[ -d "$R/chat" ] && mv "$R/chat" "$R/chat-wstepny-$(date +%Y%m%d-%H%M)"
.venv/bin/python -u -m aether.lm sft-data > "$HOME/.aether/logs/sft-interim.log" 2>&1 \
  && .venv/bin/python -u -m aether.lm sft --epochs 1 >> "$HOME/.aether/logs/sft-interim.log" 2>&1
cp "$HOME/.aether/logs/train-main.log" "$HOME/.aether/logs/train-main-part3.log"
setsid nohup .venv/bin/python -u -m aether.lm train --preset s --steps 11000 --batch 16 --accum 4 \
    > "$HOME/.aether/logs/train-main.log" 2>&1 < /dev/null &
echo "interim done"
