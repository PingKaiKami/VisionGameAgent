#!/usr/bin/env bash
# Stop RQ2 paper-config training right now (someone needs the PC / the GPU). The auto-restart wrapper is
# killed first so it cannot start the trainer again. Resume later with the same start command: the arm
# continues from its last epoch checkpoint, so only the unfinished epoch is redone.
#   wsl -e bash /mnt/d/VisionGameAgent/scripts/stop_rq2_paper.sh
pkill -f run_rq2_paper_autorestart.sh
pkill -f scripts/run_rq2_paper.sh
pkill -f showui_game.train_launcher
for _ in $(seq 1 30); do
  pgrep -f showui_game.train_launcher >/dev/null || { echo "stopped"; exit 0; }
  sleep 2
done
pkill -9 -f showui_game.train_launcher
echo "force-stopped"
