# TEST tool (not for commit): GGML_VK_TEST_FORCE_SYNC=1 puts a barrier before every step; GGML_VK_TEST_COUNT=1 counts steps and barriers per graph
p = "/ai/llama.cpp-fusion/ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(p).read()
old = """        if (need_sync) {
            if (vk_enable_sync_logger) {
                std::cerr <<  "sync" << std::endl;
            }
"""
new = """        static const int test_force_sync = getenv("GGML_VK_TEST_FORCE_SYNC") ? atoi(getenv("GGML_VK_TEST_FORCE_SYNC")) : 0;
        static const bool test_count = getenv("GGML_VK_TEST_COUNT") != nullptr;
        if (test_count) {
            static const ggml_cgraph * last_graph = nullptr;
            static int n_steps = 0, n_sync = 0, n_graphs = 0;
            if (cgraph != last_graph || node_idx == 0) {
                if (last_graph && n_graphs++ % 16 == 0) { fprintf(stderr, "vk count: graph with %d nodes: %d steps, %d barriers\\n", last_graph->n_nodes, n_steps, n_sync); }
                last_graph = cgraph; n_steps = n_sync = 0;
            }
            n_steps++; n_sync += need_sync;
        }
        if (test_force_sync == 1) { need_sync = true; }
        if (need_sync) {
            if (vk_enable_sync_logger) {
                std::cerr <<  "sync" << std::endl;
            }
"""
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)
print("ok")
