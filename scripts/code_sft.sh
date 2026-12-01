#!/bin/sh
# Code SFT now: archive the current chat model, fine-tune the latest pre-training checkpoint on
# description → code pairs from GitHub mixed with conversations, then resume pre-training.
cd "$HOME/aether" || exit 1
R="$HOME/.aether/runs"
[ -d "$R/chat" ] && mv "$R/chat" "$R/chat-wstepny-$(date +%Y%m%d-%H%M)"
.venv/bin/python -u -m aether.lm sft --epochs ${EPOCHS:-1} --data "$HOME/.aether/sft/conversations_code.jsonl" > "$HOME/.aether/logs/sft-code.log" 2>&1
cp "$HOME/.aether/logs/train-main.log" "$HOME/.aether/logs/train-main-part4.log"
setsid nohup .venv/bin/python -u -m aether.lm train --preset s --steps 11000 --batch 16 --accum 4 \
    > "$HOME/.aether/logs/train-main.log" 2>&1 < /dev/null &
echo "code sft done"
