# TEST tool (not for commit): GGML_CUDA_TEST_PROFILE=1 (with GGML_CUDA_DISABLE_GRAPHS=1) times every step of the CUDA card with a wait after it
p = "/ai/llama.cpp-fusion/ggml/src/ggml-cuda/ggml-cuda.cu"
s = open(p).read()
old = """                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
"""
new = """                static const bool test_profile = getenv("GGML_CUDA_TEST_PROFILE") != nullptr;
                static std::map<std::string, std::pair<double, int>> test_prof;
                static int test_prof_graphs = 0;
                int64_t test_t0 = 0;
                if (test_profile) {
                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                    test_t0 = ggml_time_us();
                }
                const auto test_prof_end = [&](int n_fused) {
                    if (!test_profile || cgraph->n_nodes <= 300) { return; }
                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                    char key[256];
                    const ggml_tensor * a = node->src[0];
                    snprintf(key, sizeof(key), "%s%s %s [%lld x %lld x %lld] from %s [%lld x %lld]", ggml_op_desc(node), n_fused ? (" +" + std::to_string(n_fused)).c_str() : "",
                        ggml_type_name(node->type), (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                        a ? ggml_type_name(a->type) : "-", a ? (long long) a->ne[0] : 0LL, a ? (long long) a->ne[1] : 0LL);
                    auto & e = test_prof[key];
                    e.first += (double) (ggml_time_us() - test_t0); e.second++;
                };
                static int test_prev_i = 1 << 30;
                const bool test_new_graph = i < test_prev_i;
                test_prev_i = i;
                if (test_profile && test_new_graph && cgraph->n_nodes > 300 && ++test_prof_graphs == 200) {
                    std::vector<std::pair<double, std::string>> rows;
                    double tot = 0.0; int cnt = 0;
                    for (const auto & kv : test_prof) { rows.push_back({ kv.second.first, kv.first }); tot += kv.second.first; cnt += kv.second.second; }
                    std::sort(rows.begin(), rows.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
                    fprintf(stderr, "cuda profile over %d graphs (%d nodes each): %.1f us and %.1f steps per graph, each step waited for\\n", test_prof_graphs - 1, cgraph->n_nodes, tot/(test_prof_graphs - 1), (double) cnt/(test_prof_graphs - 1));
                    for (size_t r = 0; r < rows.size() && r < 60; r++) {
                        const auto & e = test_prof[rows[r].second];
                        fprintf(stderr, "cuda profile: %8.1f us per graph  %5.1f steps  %6.2f us each  %s\\n", e.first/(test_prof_graphs - 1), (double) e.second/(test_prof_graphs - 1), e.first/e.second, rows[r].second.c_str());
                    }
                }

                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
                    test_prof_end(nodes_to_skip);
"""
assert s.count(old) == 1
s = s.replace(old, new)
old = """                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
"""
new = old + """                test_prof_end(0);
"""
assert s.count(old) == 1
s = s.replace(old, new)
if "#include <map>" not in s:
    s = s.replace("#include <vector>\n", "#include <vector>\n#include <map>\n", 1)
open(p, "w").write(s)
print("ok", "#include <map>" in s)
