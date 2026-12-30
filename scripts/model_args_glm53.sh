# GLM-5.3-Flash Megatron model arguments generator for arbitrary N layers (default 4).
# Usage:
#   NUM_LAYERS=8 source scripts/model_args_glm53.sh
#   (first_k_dense_replace defaults to 3, matching official 45-layer GLM-5.3-Flash)
NUM_LAYERS=${NUM_LAYERS:-4}
FIRST_K_DENSE_REPLACE=${FIRST_K_DENSE_REPLACE:-3}

if ! [[ "$NUM_LAYERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_LAYERS must be a positive integer, got: $NUM_LAYERS" >&2
  return 1 2>/dev/null || exit 1
fi
if ! [[ "$FIRST_K_DENSE_REPLACE" =~ ^[0-9]+$ ]]; then
  echo "ERROR: FIRST_K_DENSE_REPLACE must be a non-negative integer, got: $FIRST_K_DENSE_REPLACE" >&2
  return 1 2>/dev/null || exit 1
fi

if (( NUM_LAYERS <= FIRST_K_DENSE_REPLACE )); then
  DENSE_LAYERS=$NUM_LAYERS
  MOE_LAYERS=0
else
  DENSE_LAYERS=$FIRST_K_DENSE_REPLACE
  MOE_LAYERS=$((NUM_LAYERS - FIRST_K_DENSE_REPLACE))
fi

if (( DENSE_LAYERS == 0 )); then
  MOE_LAYER_FREQ="[1]*${MOE_LAYERS}"
elif (( MOE_LAYERS == 0 )); then
  MOE_LAYER_FREQ="[0]*${DENSE_LAYERS}"
else
  MOE_LAYER_FREQ="[0]*${DENSE_LAYERS}+[1]*${MOE_LAYERS}"
fi

MODEL_ARGS=(
   --spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider
   --model-name glm5_next
   --num-layers "$NUM_LAYERS"
   --hidden-size 4096
   --ffn-hidden-size 12288
   --num-attention-heads 64
   --num-query-groups 64
   --kv-channels 256
   --q-lora-rank 1536
   --kv-lora-rank 512
   --vocab-size 154880
   --make-vocab-size-divisible-by 64
   --disable-bias-linear
   --swiglu
   --untie-embeddings-and-output-weights
   --position-embedding-type none
   --normalization RMSNorm
   --norm-epsilon 1e-5
   --rotary-base 800000
   --num-experts 288
   --moe-layer-freq "$MOE_LAYER_FREQ"
   --moe-ffn-hidden-size 2048
   --moe-shared-expert-intermediate-size 2048
   --moe-router-topk 8
   --moe-router-score-function sigmoid
   --moe-router-pre-softmax
   --moe-router-enable-expert-bias
   --moe-router-bias-update-rate 0
   --moe-router-load-balancing-type seq_aux_loss
   --moe-router-topk-scaling-factor 2.5
   --moe-aux-loss-coeff 0
   --moe-router-dtype fp32
   --moe-grouped-gemm
   --moe-permute-fusion
   --freeze-indexer
   --enable-experimental
)
