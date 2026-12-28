#!/usr/bin/env bash
# Runs the whole representation-learning classification benchmark from the repository root:
#   1. cache preparation per task (folds, sparse coords, Voreen graphs, frozen sparse VAE tokens / latent grids, encoder features)
#   2. alignment check and Betti analysis of the Voreen graphs (CPU, in the background)
#   3. every (task, method) job of methods/registry.py: the GPU methods (ResNet3D, ViT, dense CNN, GIN, GCN, GraphSAGE, GATv2,
#      SparseVAE readout, SparseVAE readout with a trainable projection) spread over the GPUs by a shared queue (longest first),
#      the random-forest methods one after the other on the CPU (each uses all cores)
#   4. the summary tables (representation_learning.summarize)
# A failing job does not stop the others; a job whose result exists with the current settings finishes at once
# (representation_learning.run), one with other settings fails, so the script can be re-run.
# START / DONE / FAILED lines with timestamps go to ${OUT}/logs/status.txt (the exit status of a job is logged right after its
# python call), every job logs to ${OUT}/logs/<job>.log. Launch detached from a durable directory:
#     mkdir -p outputs/representation_learning_multiseed/logs
#     setsid nohup bash representation_learning/run_all.sh > outputs/representation_learning_multiseed/logs/run_all.log 2>&1 < /dev/null &
# TASKS (default "insted topcow topaneu_saccular"), METHODS (default: all of methods/registry.py), GPUS (default "0 1 2"),
# WORKERS_PER_GPU (default 1), PY (the interpreter),
# OUT (the output root, default outputs/representation_learning_multiseed; exported as REP_LEARNING_OUTPUT_ROOT) and
# EXTRA_OVERRIDES (OmegaConf dotlist arguments for every Python job, e.g. smoke tests) are environment variables.
# The transformer ablation runs separately: python -m ablations.transformer_ablation
set -uo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-python}"
TASKS="${TASKS:-insted topcow topaneu_saccular}"
METHODS="${METHODS:-vit3d resnet3d gatv2 gin sage gcn sparse_vae_readout sparse_vae_readout_trainable_proj dense_cnn dense_rf sparse_vae_rf}"
GPUS="${GPUS:-0 1 2}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-1}"
OUT="${OUT:-outputs/representation_learning_multiseed}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
export REP_LEARNING_OUTPUT_ROOT="$(pwd)/${OUT}"
LOGS="${OUT}/logs"
STATUS="${LOGS}/status.txt"
GPU_QUEUE="${LOGS}/gpu_queue.txt"
CPU_QUEUE="${LOGS}/cpu_queue.txt"
mkdir -p "${LOGS}"
export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log_status() {
    echo "$(date '+%F %T') $*" >> "${STATUS}"
}

# run_job <job name> <gpu ("" = CPU only)> <command...>
run_job() {
    local name="$1" gpu="$2" status
    shift 2
    log_status "START ${name} (gpu ${gpu:-none})"
    CUDA_VISIBLE_DEVICES="${gpu}" "$@" > "${LOGS}/${name}.log" 2>&1
    status=$?
    if [ "${status}" -eq 0 ]; then
        log_status "DONE ${name}"
    else
        log_status "FAILED ${name} (exit ${status}, see ${LOGS}/${name}.log)"
    fi
}

run_method() {  # run_method <gpu> <task> <method>
    run_job "run_$2_$3" "$1" "${PY}" -m representation_learning.run rep_learning.task="$2" rep_learning.method="$3" ${EXTRA_OVERRIDES}
}

cpu_analysis() {
    run_job alignment "" "${PY}" -m representation_learning.graphs.check_alignment rep_learning.task=all ${EXTRA_OVERRIDES}
    for task in ${TASKS}; do
        run_job "analyze_${task}" "" "${PY}" -m representation_learning.graphs.analyze_extraction rep_learning.task="${task}" ${EXTRA_OVERRIDES}
    done
}

pop_job() {  # pop_job <queue file>: prints the first line and removes it (empty output: queue drained)
    flock "$1.lock" bash -c 'job=$(head -n 1 "$1"); [ -n "$job" ] && sed -i 1d "$1"; echo "$job"' _ "$1"
}

gpu_worker() {  # gpu_worker <gpu>
    local task method
    while true; do
        read -r task method <<< "$(pop_job "${GPU_QUEUE}")"
        [ -z "${task}" ] && break
        run_method "$1" "${task}" "${method}"
    done
}

cpu_worker() {
    local task method
    while true; do
        read -r task method <<< "$(pop_job "${CPU_QUEUE}")"
        [ -z "${task}" ] && break
        run_method "" "${task}" "${method}"
    done
}

log_status "RUN_ALL begin"
FIRST_GPU="${GPUS%% *}"
for task in ${TASKS}; do
    run_job "prepare_${task}" "${FIRST_GPU}" "${PY}" -m representation_learning.prepare rep_learning.task="${task}" ${EXTRA_OVERRIDES}
done
cpu_analysis &
ANALYSIS_PID=$!

# Longest jobs first: the end-to-end baselines by input size, then the graph models, the readout and the dense CNN.
: > "${GPU_QUEUE}"
: > "${CPU_QUEUE}"
selected() {  # selected <word> <list>: whether the word is in the space-separated list
    [[ " $2 " == *" $1 "* ]]
}
for method in vit3d resnet3d; do
    for task in insted topaneu_saccular topcow; do
        selected "${task}" "${TASKS}" && selected "${method}" "${METHODS}" && echo "${task} ${method}" >> "${GPU_QUEUE}"
    done
done
for task in insted topaneu_saccular topcow; do
    selected "${task}" "${TASKS}" || continue
    for method in gatv2 gin sage gcn sparse_vae_readout sparse_vae_readout_trainable_proj dense_cnn; do
        selected "${method}" "${METHODS}" && echo "${task} ${method}" >> "${GPU_QUEUE}"
    done
    for method in dense_rf sparse_vae_rf; do
        selected "${method}" "${METHODS}" && echo "${task} ${method}" >> "${CPU_QUEUE}"
    done
done

WORKER_PIDS=()
for gpu in ${GPUS}; do
    for _ in $(seq "${WORKERS_PER_GPU}"); do
        gpu_worker "${gpu}" &
        WORKER_PIDS+=($!)
    done
done
cpu_worker &
WORKER_PIDS+=($!)
wait "${WORKER_PIDS[@]}"
wait "${ANALYSIS_PID}"

run_job summarize "" "${PY}" -m representation_learning.summarize ${EXTRA_OVERRIDES}
log_status "RUN_ALL end"
