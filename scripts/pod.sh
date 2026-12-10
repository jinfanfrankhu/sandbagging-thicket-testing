# Local helper: source scripts/pod.sh, then `podsh 'cmd'` runs on the pod, `podbg 'cmd' log` launches detached.
POD_IP=194.68.245.33
POD_PORT=22127
_SSHOPT="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=15 -i $HOME/.ssh/id_ed25519"
podsh() { ssh $_SSHOPT -p $POD_PORT root@$POD_IP "$@" 2>&1 | sed -E "s/hf_[A-Za-z0-9]{6,}/hf_REDACTED/g"; }
podbg() { ssh -f $_SSHOPT -p $POD_PORT root@$POD_IP "cd /workspace/sandbagging-thicket-testing && setsid nohup bash -c '. scripts/pod_env.sh; $1' > $2 2>&1 < /dev/null &"; }
podcode() { podsh "cd /workspace/sandbagging-thicket-testing && git fetch -q && git checkout origin/noise-null-experiments -- src configs scripts tests"; }
podpull() { mkdir -p results; ssh $_SSHOPT -p $POD_PORT root@$POD_IP "cd /workspace/sandbagging-thicket-testing && tar czf - ${1:-results data}" | tar xzf - ; }
