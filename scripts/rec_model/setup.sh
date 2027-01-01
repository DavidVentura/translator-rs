#!/usr/bin/env bash
# Bootstrap a fresh GPU box and fine-tune the recognizer for one script.
#
#   rsync -a --exclude data --exclude out --exclude .venv -e 'ssh -p <port>' ./ ../synth_core.py root@<host>:/root/rec/
#   scp -P <port> data/<script>_corpus.txt root@<host>:/root/rec/     # optional, else downloaded
#   ssh -p <port> root@<host> 'bash /root/rec/setup.sh <script>'
#
# Everything cheap (fonts, corpus, whether each kind of line can be drawn) runs before the
# long dataset generation.
set -euo pipefail

SCRIPT=${1:?usage: setup.sh <script>}
REC_DIR=${REC_DIR:-/root/rec}
DATA_DIR=${DATA_DIR:-/dev/shm/$SCRIPT}       # in RAM, the overlay disk is tiny
PADDLEOCR_DIR=${PADDLEOCR_DIR:-/root/PaddleOCR}
PRETRAINED_URL="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams"
VENV=${VENV:-$REC_DIR/venv}
PY="$VENV/bin/python"

# `nproc` lies in a container: size these to /sys/fs/cgroup/cpu.max (quota / period), as
# well as num_workers in finetune.yml. More only throttles, fewer starves the GPU. Judge
# that by power.draw and avg_reader_cost, not by nvidia-smi's utilisation.
N_WORKERS=${N_WORKERS:-20}
N_PER=${N_PER:-15000}                        # 20 * 15000 = 300K lines
VAL_N=${VAL_N:-8000}
EPOCHS=${EPOCHS:-20}
BS=${BS:-512}

CORPUS=${SCRIPT}_corpus.txt
BALANCED=${SCRIPT}_corpus.bal.txt
KEYS=${SCRIPT}_latin_dict.txt
export PYTHONPATH="$REC_DIR"

echo "=== [1/6] reclaim disk ==="
rm -rf /root/.cache/uv /root/.cache/pip /root/.cache/huggingface /root/.cache/torch /tmp/pip-* 2>/dev/null || true
# Killed runs leave dataloader segments that fill the tmpfs.
find /dev/shm -maxdepth 1 -name 'paddle_*' -exec rm -rf {} + 2>/dev/null || true
df -h / /dev/shm | tail -2

echo "=== [2/6] system libs, paddle, GPU smoke test ==="
apt-get update -qq
apt-get install -y -qq git wget curl fontconfig libgomp1 libgl1 libglib2.0-0 libxcb1 libsm6 libxext6 libxrender1
# uv's own installer needs no pip, which Ubuntu 24.04 blocks for the system Python.
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x "$PY" ] || uv venv "$VENV"
uv pip install --python "$PY" -q setuptools  # paddle imports it, and a uv venv has none
# Our own paddle/ folder satisfies a bare import, so ask for something only the package has.
if ! "$PY" -c "import paddle; paddle.__version__" 2>/dev/null; then
  uv pip install --python "$PY" "paddlepaddle-gpu==3.2.0" --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/
fi
"$PY" - <<'PY'
import paddle
assert paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() >= 1, "no GPU paddle"
z = paddle.matmul(paddle.randn([1024, 1024]), paddle.randn([1024, 1024]))
print("paddle", paddle.__version__, "GPU matmul ok on", str(z.place))
PY

echo "=== [3/6] PaddleOCR + fonts ==="
apt-get install -y -qq software-properties-common 2>/dev/null || true
add-apt-repository -y universe 2>/dev/null || true
apt-get update -qq || true
[ -d "$PADDLEOCR_DIR" ] || git clone --depth 1 -q https://github.com/PaddlePaddle/PaddleOCR.git "$PADDLEOCR_DIR"
uv pip install --python "$PY" -r "$PADDLEOCR_DIR/requirements.txt" uharfbuzz freetype-py fonttools python-bidi
cd "$REC_DIR"
# One package at a time, so a missing name costs only itself.
for pkg in $("$PY" -c "import script; print(*script.load('$SCRIPT').apt_fonts)"); do
  apt-get install -y -qq "$pkg" || echo "WARN: font package $pkg failed to install"
done
"$PY" fetch_fonts.py "$SCRIPT" --out /usr/share/fonts/google
# Faces from elsewhere, collected by hand with their licences in SOURCES.tsv.
[ ! -d "fonts/$SCRIPT" ] || cp -r "fonts/$SCRIPT" /usr/share/fonts/
fc-cache -f

echo "=== [4/6] pretrained v6 small weights ==="
mkdir -p "$REC_DIR/pretrain"
WEIGHTS="$REC_DIR/pretrain/PP-OCRv6_small_rec_pretrained.pdparams"
# Named only once complete, so an interrupted download is not mistaken for the weights.
[ -f "$WEIGHTS" ] || { wget -q -O "$WEIGHTS.part" "$PRETRAINED_URL" && mv "$WEIGHTS.part" "$WEIGHTS"; }

echo "=== [5/6] dataset -> $DATA_DIR ($((N_WORKERS*N_PER)) train + $VAL_N val) ==="
[ -f "$CORPUS" ] || "$PY" prep_corpus.py "$SCRIPT" --out "$CORPUS"
"$PY" build_corpus.py "$SCRIPT" --raw "$CORPUS" --out-corpus "$BALANCED" --out-keys "$KEYS"
gen() { "$PY" gen.py "$SCRIPT" --corpus "$BALANCED" --dict "$KEYS" "$@"; }
gen --check
rm -rf "$DATA_DIR" && mkdir -p "$DATA_DIR/images"
pids=()
for k in $(seq 0 $((N_WORKERS-1))); do
  gen --out "$DATA_DIR" --n "$N_PER" --seed "$k" --prefix "w$k" >"$REC_DIR/gen_w$k.log" 2>&1 &
  pids+=($!)
done
gen --out "$DATA_DIR" --n "$VAL_N" --seed 1000 --prefix val >"$REC_DIR/gen_val.log" 2>&1 &
pids+=($!)
for pid in "${pids[@]}"; do wait "$pid" || { echo "FATAL: a generator failed, see $REC_DIR/gen_*.log"; exit 1; }; done
cat "$DATA_DIR"/labels_w*.txt > "$DATA_DIR/train_list.txt"
cat "$DATA_DIR"/labels_val.txt > "$DATA_DIR/val_list.txt"
echo "train=$(wc -l < "$DATA_DIR/train_list.txt") val=$(wc -l < "$DATA_DIR/val_list.txt")"

echo "=== [6/6] fine-tune (detached; tail -f $REC_DIR/train.log) ==="
CONFIG="$REC_DIR/${SCRIPT}_finetune.yml"
WIDTH=$("$PY" -c "import script; print(int(320 * script.load('$SCRIPT').stretch))")
sed -e "s|@WIDTH@|$WIDTH|g" -e "s|@SCRIPT@|$SCRIPT|g" -e "s|@REC_DIR@|$REC_DIR|g" -e "s|@DATA_DIR@|$DATA_DIR|g" paddle/finetune.yml > "$CONFIG"
cd "$PADDLEOCR_DIR"
nohup "$PY" tools/train.py -c "$CONFIG" \
  -o Global.epoch_num="$EPOCHS" Global.save_epoch_step=5 \
     Train.sampler.first_bs="$BS" Train.loader.batch_size_per_card="$BS" \
  > "$REC_DIR/train.log" 2>&1 &
echo "train PID $!"
