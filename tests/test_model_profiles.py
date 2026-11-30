"""Tests for model_profiles module and profile-aware analysis functions."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPT_DIR = (
    Path(__file__).resolve().parents[1] / "skills" / "llm-pipeline-analysis" / "scripts"
)


def _load_module(name, script_path):
    sys.path.insert(0, str(script_path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, script_path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # register so dataclass annotations resolve
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(script_path.parent))


def load_profiles():
    return _load_module("model_profiles", SCRIPT_DIR / "model_profiles.py")


def load_timeline():
    return _load_module(
        "layer_timeline_analyzer", SCRIPT_DIR / "layer_timeline_analyzer.py"
    )


def load_breakdown():
    return _load_module(
        "layer_kernel_breakdown", SCRIPT_DIR / "layer_kernel_breakdown.py"
    )


# ---------------------------------------------------------------------------
# Test: ModelProfile data structure and built-in profiles
# ---------------------------------------------------------------------------


class TestModelProfile(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiles()

    def test_unknown_profile_raises(self):
        with self.assertRaises(ValueError):
            self.mod.get_profile("nonexistent")

# ---------------------------------------------------------------------------
# Test: Profile inference
# ---------------------------------------------------------------------------


class TestInferProfile(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiles()

    def test_compress_ratios_infers_dsv4(self):
        config = {"compress_ratios": [0, 0, 4, 128]}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv4_csa_hca")

    def test_kv_lora_rank_infers_dsv3(self):
        config = {"kv_lora_rank": 512}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv3_mla")

    def test_empty_config_infers_generic(self):
        config = {}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "generic")

    def test_normalize_compress_ratios_matches_hidden_layers(self):
        config = {"num_hidden_layers": 4, "compress_ratios": [0, 0, 4, 128]}
        self.assertEqual(self.mod.normalize_compress_ratios(config), [0, 0, 4, 128])

    def test_normalize_compress_ratios_allows_nextn_trailing_ratio(self):
        config = {
            "num_hidden_layers": 4,
            "num_nextn_predict_layers": 1,
            "compress_ratios": [0, 0, 4, 128, 0],
        }
        self.assertEqual(self.mod.normalize_compress_ratios(config), [0, 0, 4, 128])

    def test_normalize_compress_ratios_rejects_unexplained_mismatch(self):
        config = {"num_hidden_layers": 4, "compress_ratios": [0, 0, 4]}
        with self.assertRaises(ValueError):
            self.mod.normalize_compress_ratios(config)

    def test_compress_ratios_takes_priority_over_kv_lora_rank(self):
        config = {"compress_ratios": [0, 4], "kv_lora_rank": 512}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv4_csa_hca")

    def test_empty_compress_ratios_falls_through(self):
        config = {"compress_ratios": [], "kv_lora_rank": 512}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "dsv3_mla")

    def test_zero_kv_lora_rank_falls_through(self):
        config = {"kv_lora_rank": 0}
        p = self.mod.infer_profile(config)
        self.assertEqual(p.name, "generic")


# ---------------------------------------------------------------------------
# Test: Kernel classification with profiles
# ---------------------------------------------------------------------------


class TestClassifyKernel(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiles()
        self.dsv4 = self.mod.get_profile("dsv4_csa_hca")
        self.dsv3 = self.mod.get_profile("dsv3_mla")
        self.generic = self.mod.get_profile("generic")

    def test_dsv4_classifies_mla(self):
        for label_i, key_i, rule in self.dsv4.category_rules:
            if rule("flash_fwd_splitkv_mla_kernel"):
                self.assertEqual(key_i, "mla")
                return
        self.fail("MLA kernel not classified by dsv4 profile")

    def test_dsv4_classifies_mhc(self):
        for label, key, rule in self.dsv4.category_rules:
            if rule("mhc_post_tilelang_kernel"):
                self.assertEqual(key, "mhc_post")
                return
        self.fail("MHC kernel not classified by dsv4 profile")

    def test_generic_does_not_classify_mhc(self):
        for label, key, rule in self.generic.category_rules:
            if rule("mhc_post_tilelang_kernel"):
                self.fail("generic profile should not classify MHC kernels")
        # Should fall to "other"
        self.assertTrue(True)

    def test_generic_classifies_allreduce(self):
        for label, key, rule in self.generic.category_rules:
            if rule("ncclAllReduce_bf16_RING_LL"):
                self.assertEqual(key, "allreduce")
                return
        self.fail("AllReduce kernel not classified by generic profile")

    def test_generic_classifies_rmsnorm(self):
        for label, key, rule in self.generic.category_rules:
            if rule("RMSNormKernel"):
                self.assertEqual(key, "rmsnorm")
                return
        self.fail("RMSNorm kernel not classified by generic profile")

    def test_dsv3_classifies_mla(self):
        for label, key, rule in self.dsv3.category_rules:
            if rule("flash_fwd_splitkv_mla_kernel"):
                self.assertEqual(key, "mla")
                return
        self.fail("MLA kernel not classified by dsv3 profile")


# ---------------------------------------------------------------------------
# Test: detect_num_layers with configurable blocks_per_layer
# ---------------------------------------------------------------------------


class TestDetectNumLayers(unittest.TestCase):
    def setUp(self):
        self.mod = load_timeline()

    def _make_gpu_kernels(self, n_blocks, block_dur=1000):
        """Create fake GPU kernel events with anchor kernels at given indices."""
        kernels = []
        for i in range(n_blocks * 3):  # some filler between anchors
            kernels.append(
                {"name": f"kernel_{i}", "dur": block_dur, "ts": i * block_dur}
            )
        return kernels

    def test_returns_default_when_too_few_blocks(self):
        gpu = [{"name": "k", "dur": 100, "ts": 0}] * 10
        indices = list(range(3))
        result = self.mod.detect_num_layers(
            indices, gpu, blocks_per_layer=2, default_num_layers=43
        )
        self.assertEqual(result, 43)

    def test_default_num_layers_is_configurable(self):
        gpu = [{"name": "k", "dur": 100, "ts": 0}] * 10
        indices = list(range(3))
        result = self.mod.detect_num_layers(
            indices, gpu, blocks_per_layer=1, default_num_layers=7
        )
        self.assertEqual(result, 7)


class TestTimelineSelection(unittest.TestCase):
    def setUp(self):
        self.timeline = load_timeline()
        self.profiles = load_profiles()
        self.breakdown = load_breakdown()

    def test_final_layer_label_wins_over_hash_suffix(self):
        self.assertEqual(
            self.timeline.layer_type_label(3, [0, 0, 128, 128], 4, 2),
            ("FINAL+HCA_C128", 128),
        )
        self.assertEqual(
            self.breakdown._layer_type_label(128, 3, 4, 2),
            "FINAL+HCA_C128",
        )

    def test_select_steady_state_pass_uses_relative_stability(self):
        self.assertEqual(
            self.timeline.select_steady_state_pass([1000.0, 5100.0, 5050.0, 5075.0]),
            1,
        )
        self.assertIsNone(
            self.timeline.select_steady_state_pass([1000.0, 2000.0, 4000.0, 8000.0])
        )

    def test_select_steady_state_pass_rejects_invalid_window(self):
        with self.assertRaises(ValueError):
            self.timeline.select_steady_state_pass([1.0, 1.0], stable_pairs=0)

    def test_generic_rejects_bare_rmsnorm_and_counts_residual_boundaries(self):
        profile = self.profiles.get_profile("generic")
        with self.assertRaises(ValueError):
            self.timeline.find_anchor_kernel([{"name": "rms_norm_kernel"}] * 8, profile)
        anchor = self.timeline.find_anchor_kernel([{"name": "fused_add_rms_norm_kernel"}] * 8, profile)
        self.assertEqual(anchor, "fused_add_rms_norm")
        self.assertEqual(self.profiles.configure_anchor_profile(profile, anchor).blocks_per_layer, 2)

    def test_moe_topk_accepts_num_experts_per_token_alias(self):
        fields = self.breakdown.model_architecture_fields(
            {
                "moe": True,
                "num_experts": 128,
                "num_experts_per_token": 8,
            }
        )
        self.assertEqual(fields["top_k"], 8)


# ---------------------------------------------------------------------------
# Test: get_layer_kernels with configurable blocks_per_layer
# ---------------------------------------------------------------------------


class TestGetLayerKernels(unittest.TestCase):
    def setUp(self):
        self.mod = load_breakdown()
        self.profiles = load_profiles()

    def test_dsv4_two_blocks_per_layer(self):
        profile = self.profiles.get_profile("dsv4_csa_hca")
        # 2 layers, 2 blocks/layer = 4 anchor blocks, plus one more as boundary
        # Create 5 anchor positions (4 blocks + 1 end boundary)
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        anchor_indices = [0, 5, 10, 15, 20]
        # This should not crash
        kernels = self.mod.get_layer_kernels(gpu, anchor_indices, 0, 0, 2, profile)
        self.assertTrue(len(kernels) > 0)
        self.assertEqual([k["idx"] for k in kernels], list(range(10)))
        # Should have both "attn" and "ffn" halves
        halves = set(k["half"] for k in kernels)
        self.assertIn("attn", halves)
        self.assertIn("ffn", halves)

    def test_generic_one_block_per_layer(self):
        profile = self.profiles.get_profile("generic")
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        anchor_indices = [0, 10, 20]
        kernels = self.mod.get_layer_kernels(gpu, anchor_indices, 0, 0, 2, profile)
        self.assertEqual([k["idx"] for k in kernels], list(range(10)))
        # Should have only "full" halves
        halves = set(k["half"] for k in kernels)
        self.assertEqual(halves, {"full"})


class TestHotKernelOutput(unittest.TestCase):
    def setUp(self):
        self.mod = load_breakdown()
        self.profiles = load_profiles()
        self.profile = self.profiles.get_profile("generic")

    def _kernels(self):
        return [
            {"idx": 0, "half": "full", "name": "short", "ts": 0, "dur": 10},
            {"idx": 1, "half": "full", "name": "hot_a", "ts": 10, "dur": 50},
            {"idx": 2, "half": "full", "name": "hot_b", "ts": 20, "dur": 50},
            {"idx": 3, "half": "full", "name": "tiny", "ts": 30, "dur": 5},
        ]

    def test_hot_kernel_order_sorts_by_duration_then_trace_order(self):
        ordered = self.mod.hot_kernel_order(self._kernels())
        self.assertEqual(
            [k["name"] for k in ordered], ["hot_a", "hot_b", "short", "tiny"]
        )

    def test_json_kernel_list_is_hotness_sorted_without_changing_wall_time(self):
        payload = json.loads(
            self.mod.format_json_output(
                self._kernels(),
                layer_id=0,
                fwd_pass=0,
                compress_ratios=[],
                num_layers=1,
                profile=self.profile,
            )
        )

        self.assertEqual(
            [k["name"] for k in payload["kernels"]],
            ["hot_a", "hot_b", "short", "tiny"],
        )
        self.assertEqual(payload["metadata"]["wall_us"], 35)

    def test_json_comparison_is_one_machine_readable_document(self):
        comparison = [
            {
                "idx": 4,
                "half": "full",
                "name": "comparison_only",
                "ts": 50,
                "dur": 5,
            }
        ]
        payload = json.loads(
            self.mod.format_json_comparison(
                self._kernels(),
                0,
                comparison,
                1,
                2,
                [0, 4],
                2,
                self.profile,
            )
        )
        self.assertEqual(payload["primary"]["metadata"]["layer_id"], 0)
        self.assertEqual(payload["comparison"]["metadata"]["layer_id"], 1)
        self.assertEqual(
            payload["kernel_diff"]["only_comparison"],
            ["comparison_only"],
        )
        self.assertEqual(payload["kernel_diff"]["common_count"], 0)


# ---------------------------------------------------------------------------
# Test: layer timeline classification and half-open boundaries
# ---------------------------------------------------------------------------


class TestLayerTimelineInfo(unittest.TestCase):
    def setUp(self):
        self.mod = load_timeline()
        self.profiles = load_profiles()
        self.profile = self.profiles.get_profile("dsv4_csa_hca")

    def test_get_layer_info_uses_machine_keys_and_half_open_blocks(self):
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        gpu[1]["name"] = "flash_fwd_splitkv_mla_kernel"
        gpu[2]["name"] = "mhc_post_tilelang_kernel"
        gpu[9]["name"] = "ncclAllReduce_bf16_RING_LL"
        gpu[10]["name"] = "ncclAllReduce_bf16_RING_LL"
        anchor_indices = [0, 5, 10, 15, 20]

        info = self.mod.get_layer_info(gpu, anchor_indices, 0, 0, 2, self.profile)

        self.assertEqual(info["kernels"], 10)
        self.assertEqual(info["total"], 100)
        self.assertEqual(info["mla"], 10)
        self.assertEqual(info["mhc_post"], 10)
        self.assertEqual(self.mod.prefix_total(info, "mhc"), 10)
        self.assertEqual(info["ar_count"], 1)
        self.assertEqual(info["allreduce"], 10)

    def test_print_layer_detail_smoke(self):
        gpu = [
            {"name": f"k{i}", "dur": 10, "ts": i * 10, "args": {}} for i in range(20)
        ]
        gpu[1]["name"] = "flash_fwd_splitkv_mla_kernel"
        anchor_indices = [0, 5, 10, 15, 20]

        out = io.StringIO()
        with redirect_stdout(out):
            self.mod.print_layer_detail(
                gpu,
                anchor_indices,
                0,
                2,
                [0, 4],
                0,
                0,
                self.profile,
            )

        output = out.getvalue()
        self.assertIn("Forward Pass #0", output)
        self.assertIn("FIRST", output)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Test: simplify_name uses profile rules
# ---------------------------------------------------------------------------


class TestSimplifyName(unittest.TestCase):
    def setUp(self):
        self.mod = load_breakdown()
        self.profiles = load_profiles()

    def test_dsv4_simplifies_mhc(self):
        profile = self.profiles.get_profile("dsv4_csa_hca")
        result = self.mod.simplify_name("mhc_post_tilelang_kernel", profile)
        self.assertEqual(result, "mhc_post_tilelang")

    def test_generic_simplifies_rmsnorm(self):
        profile = self.profiles.get_profile("generic")
        result = self.mod.simplify_name("norm::RMSNormKernel", profile)
        self.assertEqual(result, "RMSNormKernel")

    def test_all_profiles_truncate_long_names(self):
        profile = self.profiles.get_profile("generic")
        long_name = "x" * 100
        result = self.mod.simplify_name(long_name, profile)
        self.assertLessEqual(len(result), 80)


def test_dsv41_does_not_reuse_unfused_v4_layer_anchor():
    profiles = load_profiles()
    profile = profiles.infer_profile(
        {"model_type": "deepseek_v41", "compress_ratios": [4, 128]}
    )
    timeline = _load_module(
        "layer_timeline_analyzer", SCRIPT_DIR / "layer_timeline_analyzer.py"
    )
    # Even a tempting repeated old anchor is not proof of V4.1 boundaries.
    with unittest.TestCase().assertRaisesRegex(ValueError, "once-per-layer"):
        timeline.find_anchor_kernel([{"name": "mhc_post_tilelang"}] * 80, profile)


if __name__ == "__main__":
    unittest.main()


class TestRefreshCorrectness(unittest.TestCase):
    def test_nested_identity_precedes_mla_and_hash_is_prefix(self):
        p = load_profiles()
        for identity, expected in [('deepseek_v41_text','dsv41'),('kimi_k3','kimi_k3'),('glm5_next_text','glm5_next'),('hy_v4','hy_v4'),('glm_moe_dsa','mla_dsa')]:
            config = {'model_type':'wrapper','text_config':{'model_type':identity,'kv_lora_rank':512,'num_hidden_layers':4}}
            self.assertEqual(p.infer_profile(config).name, expected)
            self.assertEqual(p.normalize_model_config(config)['num_hidden_layers'],4)
        self.assertEqual(p.layer_label(0,4,43,3),'FIRST+CSA_C4+HASH')
        self.assertEqual(p.layer_label(2,128,43,3),'HCA_C128+HASH')
        self.assertNotIn('HASH',p.layer_label(42,4,43,3))

    def test_aliases_normalize_raw_hf_expert_dimensions(self):
        p=load_profiles()
        c=p.normalize_model_config({'model_type':'wrapper','text_config':{'num_layers':28,'n_routed_experts':512,'moe_topk':12,'n_shared_experts':2,'moe_intermediate_size':2048}})
        self.assertEqual((c['num_hidden_layers'],c['num_experts'],c['num_experts_per_tok']), (28,512,12))
        self.assertEqual(c['shared_expert_intermediate_size'],4096)
        self.assertTrue(c['moe'])

    def test_anchor_count_residue_and_multirank_are_rejected(self):
        p=load_profiles()
        gpu=[{'name':'anchor','pid':1,'ts':i,'args':{'device':0}} for i in range(7)]
        with self.assertRaisesRegex(ValueError,'residue'):
            p.checked_anchor_indices(gpu,'anchor',2,2)
        gpu.append({'name':'anchor','pid':1,'ts':7,'args':{'device':0}})
        self.assertEqual(p.checked_anchor_indices(gpu,'anchor',2,2),list(range(9)))
        with self.assertRaisesRegex(ValueError,'ranks/devices'):
            p.select_gpu([{'cat':'kernel','pid':1},{'cat':'kernel','pid':2}])
        self.assertEqual(len(p.select_gpu([{'cat':'kernel','pid':1},{'cat':'kernel','pid':2}],pid=2)),1)


def test_nemotron_hf_shared_width_normalization():
    raw = {
        'model_type': 'nemotron_h',
        'n_shared_experts': 2,
        'moe_shared_expert_intermediate_size': 100,
    }
    assert load_profiles().normalize_model_config(raw)['shared_expert_intermediate_size'] == 200


def test_pipeline_tools_refuse_unknown_layer_count(tmp_path):
    trace = tmp_path / 'trace.json'
    trace.write_text(json.dumps({'traceEvents': [
        {'name': 'fused_add_rms_norm', 'cat': 'kernel', 'ph': 'X',
         'ts': i * 10, 'dur': 2, 'pid': 1, 'tid': 1} for i in range(4)
    ]}))
    for script in ('layer_timeline_analyzer.py', 'layer_kernel_breakdown.py', 'perfetto_time_mapper.py'):
        extra = ['--fwd-pass', '0', '--layer', '0'] if script == 'layer_kernel_breakdown.py' else []
        result = subprocess.run([sys.executable, str(SCRIPT_DIR / script), '--trace', str(trace),
                                 '--anchor-kernel', 'fused_add_rms_norm', *extra], capture_output=True, text=True)
        assert result.returncode != 0
        assert 'Verified layer count required' in result.stderr, (script, result.stderr)
