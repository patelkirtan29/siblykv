"""SibylKV: overlap-aware sparse decoding for sibling requests."""
from .attention import masked_attention, merge_many, merge_partial, suffix_attention
from .decode import MODES, decode_step
from .indexer import (LightningIndexer, indexer_scores, indexer_scores_per_request,
                      oracle_scores, select_topk, selection_mask)
from .overlap import implied_overlap, mean_pairwise_overlap, pairwise_jaccard, union_factor_observed
from .quant import PRECISIONS, fake_quant, fake_quant_kv
from .scheduler import (LLAMA_31_8B, AlwaysOneGPU, AlwaysSplit, ClusterSpec, Decision,
                        GroupFeatures, ModelSpec, Scheduler, UniformQuant, union_factor)
from .sharded import (gather_partials, lse_all_gather_merge, lse_reduce_scatter, shard_bounds,
                      shard_partials, sharded_decode, sharded_decode_simulated)
from .sparse import block_sets, per_request_sparse, union_gather_sparse
