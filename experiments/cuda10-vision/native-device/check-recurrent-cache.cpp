// Test the hybrid attention/recurrent memory manager with the actual model.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <stdexcept>
#include <vector>

static void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

static std::vector<float> decode(llama_context *ctx, int sequence, int position,
                                 const std::vector<llama_token> &tokens) {
    auto batch = llama_batch_init(tokens.size(), 0, 1);
    batch.n_tokens = int(tokens.size());
    for (int i=0; i<batch.n_tokens; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = position+i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = sequence;
        batch.logits[i] = i+1==batch.n_tokens;
    }
    int status = llama_decode(ctx,batch);
    llama_batch_free(batch);
    require(status==0,"model decode failed");
    auto logits = llama_get_logits_ith(ctx,-1);
    require(logits!=nullptr,"missing output logits");
    auto vocab = llama_model_get_vocab(llama_get_model(ctx));
    return {logits,logits+llama_vocab_n_tokens(vocab)};
}

static void record_logits(const char *stage, const std::vector<float> &logits) {
    const char *dir = std::getenv("KEPLER_STATE_LOGITS_DIR");
    if (!dir) return;
    const std::string path = std::string(dir) + "/" + stage + ".f32";
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
    out.close();
    require(out.good(), "failed to record full-vocabulary recurrent logits");
}

static void compare(const std::vector<float> &reference,const std::vector<float> &actual,const char *label) {
    double diff=0, energy=0;
    for (size_t i=0; i<reference.size(); ++i) {
        double d=double(reference[i])-actual[i];
        require(std::isfinite(d),"nonfinite logit");
        diff+=d*d;
        energy+=double(reference[i])*reference[i];
    }
    double error=std::sqrt(diff/std::max(1e-20,energy));
    std::printf("%s relative RMS %.9g\n",label,error);
    require(error<1e-4,label);
}

int main(int argc,char **argv) {
    bool cpu = argc==3 && std::strcmp(argv[2],"--cpu")==0;
    if (argc!=2 && !cpu) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto device=ggml_backend_dev_by_name("CUDA0");
    require(cpu || device!=nullptr,"CUDA device unavailable");
    ggml_backend_dev_t devices[]={cpu ? nullptr : device,nullptr};
    auto mp=llama_model_default_params();
    mp.devices=devices;
    mp.n_gpu_layers=cpu ? 0 : 4;
    auto model=llama_model_load_from_file(argv[1],mp);
    require(model!=nullptr,"could not load test GGUF");
    auto cp=llama_context_default_params();
    cp.n_ctx=128;
    cp.n_batch=16;
    cp.n_ubatch=8;
    cp.n_seq_max=2;
    cp.n_rs_seq=2;
    cp.kv_unified=true;
    cp.offload_kqv=!cpu;
    cp.op_offload=!cpu;
    cp.n_threads=1;
    cp.n_threads_batch=1;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx=llama_init_from_model(model,cp);
    require(ctx!=nullptr,"could not allocate test context");
    auto mem=llama_get_memory(ctx);
    const std::vector<llama_token> prefix={12,147,82,71};
    record_logits("prefix", decode(ctx,0,0,prefix));
    auto baseline=decode(ctx,0,4,{99});
    record_logits("decode", baseline);
    llama_memory_clear(mem,true);
    decode(ctx,0,0,prefix);
    decode(ctx,1,0,{16,17,18});
    std::vector<uint8_t> saved(llama_state_seq_get_size(ctx,0));
    require(!saved.empty() && llama_state_seq_get_data(ctx,saved.data(),saved.size(),0)==saved.size(),"save recurrent sequence");
    compare(baseline,decode(ctx,0,4,{99}),"isolation from second sequence");
    require(llama_memory_seq_pos_max(mem,1)==2,"other sequence position changed");
    // The pinned recurrent memory keeps snapshots only within the most recent
    // ubatch. A one-token ubatch has no previous snapshot to restore.
    require(!llama_memory_seq_rm(mem,0,4,-1),"accepted rewind outside the last ubatch");
    // Compare identical decode schedules. Batch kernels and one-token
    // kernels can differ numerically even on the same backend. Change
    // only the discarded token, so a stale recurrent state is detectable.
    std::vector<uint8_t> start(llama_state_seq_get_size(ctx,0));
    require(llama_state_seq_get_data(ctx,start.data(),start.size(),0)==start.size(),"save before suffix");
    decode(ctx,0,5,{37,41});
    require(llama_memory_seq_rm(mem,0,6,-1),"rewind within a two-token ubatch rejected");
    auto replay=decode(ctx,0,6,{41});
    record_logits("replay", replay);
    llama_memory_clear(mem,true);
    require(llama_state_seq_set_data(ctx,start.data(),start.size(),0)==start.size(),"restore before suffix");
    decode(ctx,0,5,{37,42});
    require(llama_memory_seq_rm(mem,0,6,-1),"second rewind rejected");
    compare(replay,decode(ctx,0,6,{41}),"discarded token cannot affect recurrent replay");
    llama_memory_clear(mem,true);
    require(llama_state_seq_set_data(ctx,saved.data(),saved.size(),1)==saved.size(),"restore recurrent sequence");
    compare(baseline,decode(ctx,1,4,{99}),"cross-slot recurrent restore");
    llama_memory_clear(mem,true);
    require(llama_memory_seq_pos_max(mem,0)==-1 && llama_memory_seq_pos_max(mem,1)==-1,"cleared state still active");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
