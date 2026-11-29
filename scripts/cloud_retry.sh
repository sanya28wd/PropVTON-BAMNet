#!/bin/bash
# Keep trying to start the cloud VM (GPUs are often "out of stock").
# As soon as it starts, launch the training there. The VM switches itself off when training ends.
#
# How to run (on the Mac, in its own Terminal window, leave it open):
#     caffeinate -i bash scripts/cloud_retry.sh 4          # train run 4 on the cloud
#     caffeinate -i bash scripts/cloud_retry.sh 4 3        # or runs 4 and 3
#
# It tries every minute for up to 10 hours, then gives up.

RUNS="${*:-4}"                  # which tuning runs to train on the cloud (default: run 4)
VM="bamnet-vm"
ZONE="us-central1-b"
WAIT_MINUTES=1
MAX_TRIES=600                   # 600 x 1 min = 10 hours

for try in $(seq 1 $MAX_TRIES); do
    echo "$(date '+%H:%M') try $try: starting the VM..."
    gcloud compute instances start "$VM" --zone="$ZONE" --quiet > /dev/null 2>&1
    status=$(gcloud compute instances describe "$VM" --zone="$ZONE" --format="value(status)")

    if [ "$status" = "RUNNING" ]; then
        echo "VM is running! Waiting 1 minute for it to boot..."
        sleep 60

        # Start training inside tmux (keeps running when we disconnect),
        # plus the watcher that shuts the VM down when training ends.
        if gcloud compute ssh "$VM" --zone="$ZONE" --quiet --command="
            cd ~/propvton &&
            tmux new-session -d -s train 'source .venv/bin/activate && python scripts/run_tuning.py --runs $RUNS --num-workers 7 2>&1 | tee logs_tuning.txt' &&
            tmux new-session -d -s autostop 'sleep 120; while tmux has-session -t train 2>/dev/null; do sleep 60; done; sudo shutdown -h now' &&
            tmux ls"; then
            echo "Training of run(s) $RUNS started on the cloud at $(date '+%H:%M'). You can close this window."
            exit 0
        fi

        # Could not start the training -> switch the VM off again so it doesn't cost money
        echo "Could not start training on the VM. Stopping the VM."
        gcloud compute instances stop "$VM" --zone="$ZONE" --quiet
        exit 1
    fi

    echo "   no GPU free right now ($status). Trying again in $WAIT_MINUTES minutes."
    sleep $((WAIT_MINUTES * 60))
done

echo "Gave up after $MAX_TRIES tries. Train these runs on the Mac instead."
