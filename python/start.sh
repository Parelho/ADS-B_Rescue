set -u

python -u decoder.py &
DECODER_PID=$!

python -u plot_latest_trajectory.py \
    --interval "${PLOT_INTERVAL_SECONDS:-300}" \
    -o "${PLOT_OUTPUT:-/app/output/latest_trajectory.png}" &
PLOT_PID=$!

# Forward docker stop (SIGTERM) / Ctrl+C to both children.
trap 'kill "$DECODER_PID" "$PLOT_PID" 2>/dev/null' TERM INT

wait -n            # returns as soon as either process exits
STATUS=$?
kill "$DECODER_PID" "$PLOT_PID" 2>/dev/null
wait
exit "$STATUS"