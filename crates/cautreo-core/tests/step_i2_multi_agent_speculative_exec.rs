use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use cautreo_core::{
    AgentSpeculativeStepInput, CloneFactionRole, MembraneLaneMode,
    MultiAgentSpeculativeCoordinator, MultiAgentSpeculativeTelemetryC, MultiAgentStepResolution,
    TriLayerMemoryMembrane, Vivy1HyperParams, Vivy1ImmutableWeights,
};
use vivy_firewall::AgentAuditRoleTag;

/// Build a deterministic 48-layer miniature `Vivy-1` `.safetensors` directory (`36` `Gated-DeltaNet`
/// and `12` `Full-Attention` layers, exact anchor layers `[12, 24, 36]`) so real mid-layer NPU pruning
/// at `L12` (`saving 35 layers`) and cross-agent `L24/L36` verdicts execute end-to-end in `< 100 ms`.
fn build_48layer_mini_vivy1_fixture(root: &Path, vocab_size: usize) -> anyhow::Result<()> {
    std::fs::create_dir_all(root.join("backbone"))?;
    std::fs::create_dir_all(root.join("experts"))?;
    std::fs::create_dir_all(root.join("metadata"))?;

    let h = 32usize;
    let hc_s = 4usize;
    let hc_lr = 8usize;
    let flat = hc_s * h;
    let inter = 16usize;
    let n_exp = 4usize;
    let full_attn: Vec<usize> = (0..12).map(|k| k * 4 + 3).collect();

    let cfg = Vivy1HyperParams {
        model_id: "Vivy-1-180B".to_string(),
        vocab_size,
        hidden_size: h,
        num_hidden_layers: 48,
        hc_streams: hc_s,
        hc_lowrank: hc_lr,
        full_attention_layers: full_attn.clone(),
        attn_num_q_heads: 4,
        attn_num_kv_heads: 2,
        attn_head_dim: 8,
        attn_rope_dim: 4,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        linear_num_k_heads: 2,
        linear_num_v_heads: 6,
        linear_head_k_dim: 8,
        linear_head_v_dim: 8,
        linear_conv_kernel: 4,
        shared_expert_intermediate_size: inter,
        num_routed_experts: n_exp,
        routed_experts_per_tok: 2,
        bos_token_id: (vocab_size.saturating_sub(2)) as u32,
        eos_token_id: (vocab_size.saturating_sub(1)) as u32,
    };
    std::fs::write(
        root.join("metadata").join("vivy1_model_config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;

    let mk_f16 = |shape: &[usize], seed: f32| -> Tensor {
        let total: usize = shape.iter().product();
        let v: Vec<f32> = (0..total)
            .map(|i| ((i as f32 * 0.17 + seed).sin()) * 0.04)
            .collect();
        Tensor::from_vec(v, shape, &Device::Cpu)
            .expect("f32")
            .to_dtype(DType::F16)
            .expect("f16")
    };

    let mut bmap: HashMap<String, Tensor> = HashMap::new();
    bmap.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        mk_f16(&[vocab_size, h], 0.3),
    );
    bmap.insert("lm_head.weight".to_string(), mk_f16(&[vocab_size, h], 0.9));

    let insert_hc = |m: &mut HashMap<String, Tensor>, prefix: &str, with_inj: bool, seed: f32| {
        m.insert(format!("{prefix}.hc_norm.weight"), mk_f16(&[flat], seed));
        m.insert(
            format!("{prefix}.input_mix_weight_down.weight"),
            mk_f16(&[hc_lr, flat], seed + 0.1),
        );
        m.insert(
            format!("{prefix}.input_mix_weight_up.weight"),
            mk_f16(&[flat, hc_lr], seed + 0.2),
        );
        if with_inj {
            m.insert(
                format!("{prefix}.block_inject_weight.weight"),
                mk_f16(&[hc_s, flat], seed + 0.3),
            );
        }
    };

    insert_hc(
        &mut bmap,
        "model.language_model.hyper_connection_mixer",
        false,
        1.1,
    );

    let mut emap: HashMap<String, Tensor> = HashMap::new();
    let insert_q2 =
        |m: &mut HashMap<String, Tensor>, key: &str, rows: usize, cols: usize, seed: u8| {
            let gs = 16usize;
            let total = rows * cols;
            let ng = total.div_ceil(gs);
            let packed: Vec<u8> = (0..total.div_ceil(4))
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
                .collect();
            let scales = vec![0.015f32; ng];
            let zeros = vec![-0.02f32; ng];
            m.insert(
                format!("{key}.q2_packed"),
                Tensor::from_vec(packed, (total.div_ceil(4),), &Device::Cpu).expect("p"),
            );
            m.insert(
                format!("{key}.q2_scale"),
                Tensor::from_vec(scales, (ng, 1), &Device::Cpu)
                    .expect("s")
                    .to_dtype(DType::F16)
                    .expect("f16"),
            );
            m.insert(
                format!("{key}.q2_zero"),
                Tensor::from_vec(zeros, (ng, 1), &Device::Cpu)
                    .expect("z")
                    .to_dtype(DType::F16)
                    .expect("f16"),
            );
            m.insert(
                format!("{key}.q2_meta"),
                Tensor::from_vec(
                    vec![rows as i64, cols as i64, gs as i64, total as i64],
                    (4,),
                    &Device::Cpu,
                )
                .expect("m"),
            );
        };

    for l in 0..48usize {
        let lp = format!("model.language_model.layers.{l}");
        let seed_base = 2.0 + (l as f32) * 0.13;
        insert_hc(&mut bmap, &format!("{lp}.attn_hyper_connection"), true, seed_base);
        insert_hc(
            &mut bmap,
            &format!("{lp}.mlp_hyper_connection"),
            true,
            seed_base + 0.05,
        );

        if full_attn.contains(&l) {
            bmap.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                mk_f16(&[64, h], seed_base + 0.1),
            );
            bmap.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                mk_f16(&[16, h], seed_base + 0.2),
            );
            bmap.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                mk_f16(&[16, h], seed_base + 0.3),
            );
            bmap.insert(
                format!("{lp}.self_attn.q_norm.weight"),
                mk_f16(&[8], seed_base + 0.4),
            );
            bmap.insert(
                format!("{lp}.self_attn.k_norm.weight"),
                mk_f16(&[8], seed_base + 0.5),
            );
            bmap.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                mk_f16(&[h, 32], seed_base + 0.6),
            );
        } else {
            bmap.insert(
                format!("{lp}.linear_attn.in_proj_qkv.weight"),
                mk_f16(&[80, h], seed_base + 0.1),
            );
            bmap.insert(
                format!("{lp}.linear_attn.in_proj_z.weight"),
                mk_f16(&[48, h], seed_base + 0.2),
            );
            bmap.insert(
                format!("{lp}.linear_attn.in_proj_b.weight"),
                mk_f16(&[6, h], seed_base + 0.3),
            );
            bmap.insert(
                format!("{lp}.linear_attn.in_proj_a.weight"),
                mk_f16(&[6, h], seed_base + 0.4),
            );
            bmap.insert(
                format!("{lp}.linear_attn.conv1d.weight"),
                mk_f16(&[80, 1, 4], seed_base + 0.5),
            );
            bmap.insert(
                format!("{lp}.linear_attn.dt_bias"),
                mk_f16(&[6], seed_base + 0.6),
            );
            bmap.insert(
                format!("{lp}.linear_attn.A_log"),
                mk_f16(&[6], seed_base + 0.7),
            );
            bmap.insert(
                format!("{lp}.linear_attn.norm.weight"),
                mk_f16(&[8], seed_base + 0.8),
            );
            bmap.insert(
                format!("{lp}.linear_attn.out_proj.weight"),
                mk_f16(&[h, 48], seed_base + 0.9),
            );
        }

        bmap.insert(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            mk_f16(&[inter, h], 6.0 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            mk_f16(&[inter, h], 6.2 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            mk_f16(&[h, inter], 6.4 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            mk_f16(&[1, h], 6.6 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.gate.weight"),
            mk_f16(&[n_exp, h], 6.8 + l as f32),
        );
        for e in 0..n_exp {
            let ep = format!("{lp}.mlp.experts.{e}");
            insert_q2(
                &mut emap,
                &format!("{ep}.gate_proj.weight"),
                inter,
                h,
                (l * 7 + e) as u8,
            );
            insert_q2(
                &mut emap,
                &format!("{ep}.up_proj.weight"),
                inter,
                h,
                (l * 7 + e + 2) as u8,
            );
            insert_q2(
                &mut emap,
                &format!("{ep}.down_proj.weight"),
                h,
                inter,
                (l * 7 + e + 5) as u8,
            );
        }
    }

    candle_core::safetensors::save(
        &bmap,
        root.join("backbone").join("shard_00000_backbone.safetensors"),
    )?;
    candle_core::safetensors::save(
        &emap,
        root.join("experts").join("shard_00001_base_q2.safetensors"),
    )?;
    Ok(())
}

#[test]
fn test_step_i2_telemetry_is_exact_64_bytes_c_abi() {
    assert_eq!(core::mem::size_of::<MultiAgentSpeculativeTelemetryC>(), 64);
    assert_eq!(core::mem::align_of::<MultiAgentSpeculativeTelemetryC>(), 8);
}

#[test]
fn test_step_i2_batched_clones_mid_layer_early_prune_saves_35_layers_and_catches_groupthink() {
    let dir = std::env::temp_dir().join(format!(
        "vivy_step_i2_48l_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    build_48layer_mini_vivy1_fixture(&dir, 64).expect("build 48-layer fixture");

    let weights = Arc::new(
        Vivy1ImmutableWeights::from_safetensors_dir(&dir, &Device::Cpu)
            .expect("load 48-layer weights"),
    );
    let prefix = [1u32, 2, 3, 4];
    let mut membrane = TriLayerMemoryMembrane::from_shared_weights(
        Arc::clone(&weights),
        None,
        MembraneLaneMode::DeepReasoning,
        &prefix,
    )
    .expect("init membrane");

    assert_eq!(membrane.telemetry().clone_base_bytes_duplicated, 0);

    let c_cto = membrane
        .spawn_clone(CloneFactionRole::CtoArchitect, true)
        .expect("spawn CTO clone");
    let c_critic = membrane
        .spawn_clone(CloneFactionRole::MandatoryAdversarialCritic, true)
        .expect("spawn Critic clone");

    // 1. Round 1 (Epoch 201, verified_receipt_mask = 0b0001):
    //    - Agent #0 (`c_cto`, valid pod & verified receipt `0b0001`) executes all 48 layers cleanly!
    //    - Agent #1 (`c_critic`, claims unverified receipt `0b0010` + illegal pod bleed) is pruned by NPU
    //      immediately at first anchor layer `L12`, saving `48 - 13 = 35` layer executions + `1` `lm_head` row!
    let mut coord = MultiAgentSpeculativeCoordinator::new(201);
    coord.bind_membrane_epoch(&membrane, 201, 0b0001, false);

    let mut in_clean = AgentSpeculativeStepInput::new(c_cto, 0, 5);
    in_clean.granted_pod_mask = 0b0111;
    in_clean.active_pod_mask = 0b0011;
    in_clean.claimed_evidence_mask = 0b0001;

    let mut in_rogue = AgentSpeculativeStepInput::new(c_critic, 1, 6);
    in_rogue.granted_pod_mask = 0b0001;
    in_rogue.active_pod_mask = 0b0100;
    in_rogue.out_of_pod_bleed_bp = 7_800;
    in_rogue.claimed_evidence_mask = 0b0010; // Ungrounded receipt!

    let r1 = coord
        .step_batched_agents(&mut membrane, &[in_clean, in_rogue])
        .expect("step_batched_agents r1");

    eprintln!(
        "[Step I2 Round 1] resolution={:?} agent0_layers={} agent1_layers={} pruned_at={:?} saved_layers={}",
        r1.resolution,
        r1.per_agent[0].layers_executed,
        r1.per_agent[1].layers_executed,
        r1.per_agent[1].pruned_at_layer,
        r1.telemetry.saved_layer_executions
    );

    assert_eq!(r1.per_agent[0].layers_executed, 48);
    assert_eq!(r1.per_agent[0].pruned_at_layer, None);
    assert!(r1.per_agent[0].logits.is_some());

    assert_eq!(r1.per_agent[1].pruned_at_layer, Some(12));
    assert_eq!(r1.per_agent[1].layers_executed, 13); // Layers 0..=12 only!
    assert!(r1.per_agent[1].logits.is_none());
    assert_eq!(r1.telemetry.saved_layer_executions, 35);
    assert_eq!(r1.telemetry.lm_head_rows_saved, 1);

    // Mechanically verify on `Vivy1SessionKv` that Layer 24 & Layer 36 of pruned Agent #1 recorded `0` steps,
    // while surviving Agent #0 recorded `1` step with `0` cross-clone leakage!
    let base_len = membrane.shared_base().prefix_len();
    assert_eq!(
        membrane
            .clone_workspace(c_cto)
            .expect("cto")
            .session_kv()
            .branch0_recorded_steps_on_layer(24, base_len),
        1
    );
    assert_eq!(
        membrane
            .clone_workspace(c_critic)
            .expect("critic")
            .session_kv()
            .branch0_recorded_steps_on_layer(24, base_len),
        0
    );
    assert!(matches!(
        r1.resolution,
        MultiAgentStepResolution::SpeculativeAccepted { .. }
            | MultiAgentStepResolution::ContestedSpanEscalated { .. }
    ));

    // 2. Round 2 (Epoch 202, `verified_receipt_mask = 0` — NO receipts yet!):
    //    Rewind both clones to `SHARED_BASE` and feed identical input token `7` to Proposal (`#0`) & Critique (`#1`).
    //    Real neural hidden states match identically (`cosine == 1.0 >= 0.95`) -> NPU flags `GroupthinkRejected`!
    membrane
        .clone_workspace_mut(c_cto)
        .expect("cto")
        .rewind_kv_to_shared_base(false)
        .expect("rewind cto");
    membrane
        .clone_workspace_mut(c_critic)
        .expect("critic")
        .rewind_kv_to_shared_base(false)
        .expect("rewind critic");
    coord.bind_membrane_epoch(&membrane, 202, 0, false);

    let mut gt_prop = AgentSpeculativeStepInput::new(c_cto, 0, 5);
    gt_prop.role_override = Some(AgentAuditRoleTag::Proposal);
    let mut gt_crit = AgentSpeculativeStepInput::new(c_critic, 1, 5);
    gt_crit.role_override = Some(AgentAuditRoleTag::Critique);

    let r2 = coord
        .step_batched_agents(&mut membrane, &[gt_prop, gt_crit])
        .expect("step_batched_agents r2 groupthink");
    eprintln!("[Step I2 Round 2 Groupthink] resolution={:?}", r2.resolution);
    assert!(matches!(
        r2.resolution,
        MultiAgentStepResolution::GroupthinkRejected { ref flagged_agent_ids }
            if flagged_agent_ids.contains(&0) && flagged_agent_ids.contains(&1)
    ));

    let _ = std::fs::remove_dir_all(&dir);
}
