# TEST tool (not for commit): GGML_VK_TEST_DUMP=<file> writes one single-token graph: all nodes with their sources, and the steps with their barriers
p = "/ai/llama.cpp-fusion/ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(p).read()
old = """        static const int test_force_sync = getenv("GGML_VK_TEST_FORCE_SYNC") ? atoi(getenv("GGML_VK_TEST_FORCE_SYNC")) : 0;
"""
new = """        {
            static const char * dump_path = getenv("GGML_VK_TEST_DUMP");
            static FILE * dump_f = nullptr;
            static const ggml_cgraph * dump_graph = nullptr;
            static int dump_seen = 0, dump_last_idx = 1 << 30;
            static bool dump_done = false;
            if (dump_path && !dump_done) {
                const bool new_graph = node_idx < dump_last_idx;
                dump_last_idx = node_idx;
                if (new_graph) {
                    if (dump_f) { fclose(dump_f); dump_f = nullptr; dump_done = true; }
                    else if (cgraph->n_nodes > 5000 && cgraph->n_nodes < 9990 && ++dump_seen == 40) {
                        dump_f = fopen(dump_path, "w"); dump_graph = cgraph;
                        for (int k = 0; k < cgraph->n_nodes; k++) {
                            const ggml_tensor * t = cgraph->nodes[k];
                            fprintf(dump_f, "N %d %p %s vs=%p nb=%zu", k, (const void *) t, ggml_op_name(t->op), (const void *) t->view_src, ggml_nbytes(t));
                            for (int j = 0; j < GGML_MAX_SRC; j++) { if (t->src[j]) { fprintf(dump_f, " %p:%s:%p", (const void *) t->src[j], ggml_op_name(t->src[j]->op), (const void *) t->src[j]->view_src); } }
                            fprintf(dump_f, " | %s\\n", t->name);
                        }
                    }
                }
                if (dump_f && !dump_done && cgraph == dump_graph) {
                    fprintf(dump_f, "U %d %d %d %llu\\n", node_idx, ctx->num_additional_fused_ops, need_sync ? 1 : 0, (unsigned long long) ctx->fused_ops_write_mask);
                }
            }
        }
        static const int test_force_sync = getenv("GGML_VK_TEST_FORCE_SYNC") ? atoi(getenv("GGML_VK_TEST_FORCE_SYNC")) : 0;
"""
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)
print("ok")
