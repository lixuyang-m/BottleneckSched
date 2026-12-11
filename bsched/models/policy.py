"""Scheduling policies (BenchMARL models).

Both policies read the same observation (see bsched.env.scheduling_env) and
share the readout; they differ only in the node encoder.

* TopologyGNNModel (ours): dense graph attention over all nodes, with the
  pairwise topological distances D as a learned per-head attention bias.
* AttentionRLModel (baseline): separate self-attention encoders for the site
  set (tasks and depots) and the robot set, coupled by cross-attention, and a
  further robot self-attention and robot-to-task cross-attention layer; no
  pairwise distance bias.

Shared readout: every node feature is augmented with the topology summary and
the distance from the active robot.  A context vector (active robot, mean task
and mean node embeddings) attends to the tasks, and a pointer scores each task;
the active robot's distance to the task is added to its logit through a
learned scale.  Logit 0 (return to depot) is fixed to 0.  With
``use_topo_distance=False`` the distance matrix is zeroed at the model input,
which removes all distance information (ablation "w/o topo. dist.").
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from benchmarl.models.common import Model, ModelConfig

from bsched.models.layers import Decoder, Encoder, GateFFNDense, SingleHeadAttention, get_attn_pad_mask

_MODEL_SUPPORTS_INDEX = "model_index" in inspect.signature(Model.__init__).parameters


# --------------------------------------------------------------- encoders
class DenseGraphLayer(nn.Module):
    """Multi-head self-attention over all nodes with a distance bias per head."""

    def __init__(self, hidden_dim: int, edge_dim: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.w_q = nn.Linear(hidden_dim, hidden_dim)
        self.w_k = nn.Linear(hidden_dim, hidden_dim)
        self.w_v = nn.Linear(hidden_dim, hidden_dim)
        self.w_o = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Linear(edge_dim, n_heads)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.LayerNorm(hidden_dim), GateFFNDense(hidden_dim))

    def forward(self, x: torch.Tensor, edge_attr: torch.Tensor, pad_mask: torch.Tensor):
        b, n, d = x.shape
        h, hd = self.n_heads, self.head_dim
        q = self.w_q(x).view(b, n, h, hd).transpose(1, 2)
        k = self.w_k(x).view(b, n, h, hd).transpose(1, 2)
        v = self.w_v(x).view(b, n, h, hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores + self.edge_bias(edge_attr).permute(0, 3, 1, 2)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = attn.masked_fill(attn.isnan(), 0)
        out = self.w_o(torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d))
        x = self.norm1(out + x)
        return self.ffn(x) + x


class DenseGraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, edge_dim: int, n_heads: int = 8, n_layers: int = 3):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, edge_dim)
        self.layers = nn.ModuleList([DenseGraphLayer(hidden_dim, edge_dim, n_heads) for _ in range(n_layers)])

    def forward(self, x, edge_attr, pad_mask):
        x = self.input_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        for layer in self.layers:
            x = layer(x, edge_attr, pad_mask)
        return x


class SiteAgentCrossEncoder(nn.Module):
    """Attention-RL encoder: site / robot self-attention, then cross-attention.

    Sites are the task and depot nodes [0, agent_node_start), robots follow.
    ``edge_attr`` is ignored.
    """

    def __init__(self, in_dim: int, hidden_dim: int, agent_node_start: int, max_agents: int,
                 n_heads: int = 8, encoder_layers: int = 1, cross_decoder_layers: int = 1):
        super().__init__()
        self.agent_node_start = agent_node_start
        self.max_agents = max_agents
        self.site_embed = nn.Linear(in_dim, hidden_dim)
        self.agent_embed = nn.Linear(in_dim, hidden_dim)
        self.siteEncoder = Encoder(hidden_dim, n_heads, encoder_layers)
        self.agentEncoder = Encoder(hidden_dim, n_heads, encoder_layers)
        self.crossDecoder1 = Decoder(hidden_dim, n_heads, cross_decoder_layers)   # sites -> robots
        self.crossDecoder2 = Decoder(hidden_dim, n_heads, cross_decoder_layers)   # robots -> sites

    def forward(self, x: torch.Tensor, edge_attr: torch.Tensor, pad_mask: torch.Tensor):
        a0, a1 = self.agent_node_start, self.agent_node_start + self.max_agents
        site_x, agent_x = x[:, :a0], x[:, a0:a1]
        site_pad, agent_pad = pad_mask[:, :a0], pad_mask[:, a0:a1]
        site_self = site_pad.unsqueeze(2) | site_pad.unsqueeze(1)
        agent_self = agent_pad.unsqueeze(2) | agent_pad.unsqueeze(1)
        site_to_agent = site_pad.unsqueeze(2) | agent_pad.unsqueeze(1)
        agent_to_site = agent_pad.unsqueeze(2) | site_pad.unsqueeze(1)
        site_enc = self.siteEncoder(self.site_embed(site_x), mask=site_self)
        agent_enc = self.agentEncoder(self.agent_embed(agent_x), mask=agent_self)
        site_ctx = self.crossDecoder1(site_enc, agent_enc, site_to_agent)
        agent_ctx = self.crossDecoder2(agent_enc, site_enc, agent_to_site)
        node_enc = torch.cat([site_ctx, agent_ctx], dim=1)
        return node_enc.masked_fill(pad_mask.unsqueeze(-1), 0.0)


# ----------------------------------------------------------------- models
class TopologyGNNModel(Model):
    def __init__(self, **kwargs):
        self.embedding_dim = kwargs.pop("embedding_dim")
        self.n_gnn_layers = kwargs.pop("n_gnn_layers", 3)
        self.n_heads = kwargs.pop("n_heads")
        self.n_global_layers = kwargs.pop("n_global_layers")
        self.max_graph_nodes = kwargs.pop("max_graph_nodes")
        self.max_agents = kwargs.pop("max_agents")
        self.max_tasks = kwargs.pop("max_tasks")
        self.agent_node_start = kwargs.pop("agent_node_start")
        self.node_feat_dim = kwargs.pop("node_feat_dim")
        self.topology_summary_dim = kwargs.pop("topology_summary_dim")
        self.use_topo_distance = kwargs.pop("use_topo_distance", True)
        self._pop_encoder_kwargs(kwargs)

        model_index = kwargs.pop("model_index", 0)
        is_critic = kwargs.pop("is_critic", False)
        super_kwargs = {key: kwargs.pop(key) for key in (
            "input_spec", "output_spec", "agent_group", "input_has_agent_dim", "n_agents",
            "centralised", "share_params", "device", "action_spec")}
        if _MODEL_SUPPORTS_INDEX:
            super_kwargs["model_index"] = model_index
            super_kwargs["is_critic"] = is_critic
        super().__init__(**super_kwargs)

        self.is_critic = is_critic if _MODEL_SUPPORTS_INDEX else self.output_leaf_spec.shape[-1] == 1
        self.output_features = self.output_leaf_spec.shape[-1]

        d = self.embedding_dim
        self.graph_encoder = self._make_encoder(self.node_feat_dim + self.topology_summary_dim + 1)
        self.fusion = nn.Linear(d * 3, d)
        self.globalDecoder = Decoder(d, self.n_heads, self.n_global_layers)
        self.pointer_dist_bias = nn.Linear(1, 1, bias=False)
        if self.is_critic:
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        else:
            self.pointer = SingleHeadAttention(d)

    # node encoder (overridden by the Attention-RL baseline)
    def _pop_encoder_kwargs(self, kwargs):
        pass

    def _make_encoder(self, in_dim: int) -> nn.Module:
        return DenseGraphEncoder(in_dim=in_dim, hidden_dim=self.embedding_dim, edge_dim=1,
                                 n_heads=self.n_heads, n_layers=self.n_gnn_layers)

    def _refine_agents(self, agent_enc, task_enc, node_feats):
        return agent_enc

    def _parse_obs(self, obs: torch.Tensor):
        N, NF, A = self.max_graph_nodes, self.node_feat_dim, self.max_agents
        idx = 0
        node_feats = obs[..., idx: idx + N * NF].reshape(*obs.shape[:-1], N, NF)
        idx += N * NF
        dist = obs[..., idx: idx + N * N].reshape(*obs.shape[:-1], N, N)
        idx += N * N
        indicator = obs[..., idx: idx + A]
        idx += A + 1                                  # skip the decision flag
        topo_summary = obs[..., idx: idx + self.topology_summary_dim]
        return node_feats, dist, indicator, topo_summary

    @staticmethod
    def _node_present_mask(node_feats: torch.Tensor) -> torch.Tensor:
        return ~(node_feats.eq(0).all(-1))

    def _encode(self, node_feats, dist, indicator, topo_summary):
        N, d = self.max_graph_nodes, self.embedding_dim
        a0, a1 = self.agent_node_start, self.agent_node_start + self.max_agents
        if not self.use_topo_distance:
            dist = torch.zeros_like(dist)

        # distances from the active robot to every node
        agent_dists = dist[:, a0:a1, :]
        weights = (indicator / indicator.sum(-1, keepdim=True).clamp(min=1)).unsqueeze(-1)
        active_dists = (weights * agent_dists).sum(dim=1)

        topo = topo_summary.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([node_feats, topo, active_dists.unsqueeze(-1)], dim=-1)
        pad_mask = ~self._node_present_mask(node_feats)
        node_enc = self.graph_encoder(x, dist.unsqueeze(-1), pad_mask)

        task_enc = node_enc[:, : self.max_tasks, :]
        task_mask = (~self._node_present_mask(node_feats[:, : self.max_tasks])).unsqueeze(-2)
        agent_enc = self._refine_agents(node_enc[:, a0:a1, :], task_enc, node_feats)

        node_valid = (~pad_mask).unsqueeze(-1).float()
        agg_all = (node_enc * node_valid).sum(-2, keepdim=True) / node_valid.sum(-2, keepdim=True).clamp(1)
        task_valid = (~task_mask.squeeze(-2)).unsqueeze(-1).float()
        agg_task = (task_enc * task_valid).sum(-2, keepdim=True) / task_valid.sum(-2, keepdim=True).clamp(1)
        index = indicator.argmax(-1, keepdim=True).unsqueeze(-1).expand(*indicator.shape[:-1], 1, d)
        active_agent_emb = torch.gather(agent_enc, -2, index)

        context = self.fusion(torch.cat([active_agent_emb, agg_task, agg_all], dim=-1))
        context = self.globalDecoder(context, task_enc, task_mask)
        return context, task_enc, task_mask, active_dists[:, : self.max_tasks]

    def _model_device(self) -> torch.device:
        enc = self.graph_encoder
        return (enc.input_proj if hasattr(enc, "input_proj") else enc.site_embed).weight.device

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        obs = tensordict.get(self.in_keys[0])
        input_device = obs.device
        # Device of a concrete weight: during collection the policy may run with
        # externally held parameters, so self.parameters() can be empty.
        obs = obs.to(self._model_device())
        leading = obs.shape[:-2] if self.input_has_agent_dim else obs.shape[:-1]
        n_agents_dim = obs.shape[-2] if self.input_has_agent_dim else None
        obs_flat = obs.reshape(-1, obs.shape[-1])

        node_feats, dist, indicator, topo_summary = self._parse_obs(obs_flat)
        context, task_enc, task_mask, active_task_dists = self._encode(node_feats, dist, indicator, topo_summary)

        if self.is_critic:
            out = self.value_head(context.squeeze(-2))
        else:
            _, task_logits = self.pointer(context, task_enc, mask=task_mask)
            task_logits = task_logits.squeeze(-2)
            task_logits = task_logits + self.pointer_dist_bias(active_task_dists.unsqueeze(-1)).squeeze(-1)
            n_t = min(self.max_tasks, self.output_features - 1)
            out = torch.full((task_logits.shape[0], self.output_features), -1e9, device=task_logits.device)
            out[:, 0] = 0.0                            # return to depot
            out[:, 1: 1 + n_t] = task_logits[:, :n_t]

        if self.input_has_agent_dim:
            out = out.reshape(*leading, n_agents_dim, -1)
            if not self.output_has_agent_dim:
                out = out[..., 0, :]
        else:
            out = out.reshape(*leading, -1)
        tensordict.set(self.out_key, out.to(input_device))
        return tensordict


class AttentionRLModel(TopologyGNNModel):
    """Attention-RL baseline: TopologyGNNModel with the site/robot cross encoder."""

    def _pop_encoder_kwargs(self, kwargs):
        self.encoder_layers = kwargs.pop("encoder_layers", 1)
        self.cross_decoder_layers = kwargs.pop("cross_decoder_layers", 1)

    def _make_encoder(self, in_dim: int) -> nn.Module:
        d = self.embedding_dim
        self.agentSelfEncoder = Encoder(d, self.n_heads, 1)
        self.agentTaskDecoder = Decoder(d, self.n_heads, 1)
        return SiteAgentCrossEncoder(in_dim=in_dim, hidden_dim=d,
                                     agent_node_start=self.agent_node_start, max_agents=self.max_agents,
                                     n_heads=self.n_heads, encoder_layers=self.encoder_layers,
                                     cross_decoder_layers=self.cross_decoder_layers)

    def _refine_agents(self, agent_enc, task_enc, node_feats):
        """Robot self-attention, then robot-to-task cross-attention."""
        a0, a1 = self.agent_node_start, self.agent_node_start + self.max_agents
        agent_raw, task_raw = node_feats[:, a0:a1], node_feats[:, : self.max_tasks]
        agent_enc = self.agentSelfEncoder(agent_enc, mask=get_attn_pad_mask(agent_raw, agent_raw))
        return self.agentTaskDecoder(agent_enc, task_enc, get_attn_pad_mask(agent_raw, task_raw))


# ---------------------------------------------------------------- configs
# Shape fields are set from the environment by the training script.
@dataclass
class TopologyGNNConfig(ModelConfig):
    embedding_dim: int = 128
    n_gnn_layers: int = 3
    n_heads: int = 8
    n_global_layers: int = 2
    use_topo_distance: bool = True
    max_graph_nodes: int = 80
    max_agents: int = 25
    max_tasks: int = 50
    agent_node_start: int = 55
    node_feat_dim: int = 22
    topology_summary_dim: int = 62

    @staticmethod
    def associated_class():
        return TopologyGNNModel


@dataclass
class AttentionRLConfig(ModelConfig):
    embedding_dim: int = 128
    n_heads: int = 8
    n_global_layers: int = 2
    encoder_layers: int = 1
    cross_decoder_layers: int = 1
    max_graph_nodes: int = 80
    max_agents: int = 25
    max_tasks: int = 50
    agent_node_start: int = 55
    node_feat_dim: int = 22
    topology_summary_dim: int = 62

    @staticmethod
    def associated_class():
        return AttentionRLModel
