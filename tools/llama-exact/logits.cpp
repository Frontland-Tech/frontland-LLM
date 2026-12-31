// Writes llama.cpp's logits after each token, as raw f32: logits MODEL OUT ID...
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL OUT ID...\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> tokens;
    for (int i = 3; i < argc; i++) tokens.push_back(atoi(argv[i]));

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) return 1;

    const size_t batch_size = 512;
    auto params = llama_context_default_params();
    params.n_ctx = std::max<size_t>(4096, tokens.size());
    params.n_batch = params.n_ubatch = batch_size;
    params.n_threads = params.n_threads_batch = 4;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * context = llama_init_from_model(model, params);
    FILE * out = fopen(argv[2], "wb");
    if (!context || !out) return 1;

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (size_t start = 0; start < tokens.size(); start += batch_size) {
        const int n = std::min(batch_size, tokens.size() - start);
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            batch.token[i] = tokens[start + i];
            batch.pos[i] = start + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(context, batch)) return 1;
        for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(context, i), sizeof(float), vocab, out);
        llama_batch_free(batch);
    }
    fclose(out);
}
