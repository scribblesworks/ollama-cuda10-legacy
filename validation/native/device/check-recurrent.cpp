// Run identical graphs through each backend directly. A scheduler fallback cannot pass this test.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <vector>

static std::vector<float> run(ggml_backend_t backend, int kind, int width, int tokens, int slots, bool vector_gate, ggml_type type=GGML_TYPE_F32) {
    auto ctx=ggml_init({4<<20,nullptr,true});
    std::vector<ggml_tensor *> inputs;
    auto tensor=[&](int a,int b,int c,int d) {
        auto result=ggml_new_tensor_4d(ctx,type,a,b,c,d);
        inputs.push_back(result);
        return result;
    };
    ggml_tensor *out;
    if (kind<GGML_UNARY_OP_COUNT) {
        auto x=tensor(65,2,2,1);
        out=kind==GGML_UNARY_OP_XIELU ? ggml_xielu(ctx,x,0.7f,1.2f,0.25f,-0.01f) :
            ggml_unary(ctx,x,static_cast<ggml_unary_op>(kind));
    } else if (kind>=GGML_UNARY_OP_COUNT+2) {
        const auto op=static_cast<ggml_glu_op>(kind-GGML_UNARY_OP_COUNT-2);
        auto a=tensor(slots==2 ? 65 : 130,2,2,1);
        if (slots==2) out=ggml_glu_split(ctx,a,tensor(65,2,2,1),op);
        else out=ggml_glu(ctx,a,op,slots==1);
        if (op==GGML_GLU_OP_SWIGLU_OAI || op==GGML_GLU_OP_SWIGLU_CLAMP) {
            float params[]={1.32f,2.5f};
            std::memcpy(out->op_params+2,params,sizeof(params));
        }
    } else if (kind==GGML_UNARY_OP_COUNT) {
        auto x=tensor(tokens+3,width,2,1);
        auto w=tensor(4,width,1,1);
        out=ggml_ssm_conv(ctx,x,w);
    } else {
        // Subviews retain gaps between Q and K rows. Q broadcasts across sequences.
        auto qbase=tensor(width+3,2,tokens,1);
        auto kbase=tensor(width+1,1,tokens,2);
        auto view=[&](ggml_tensor *a) {
            return ggml_view_4d(ctx,a,width,a->ne[1],tokens,a->ne[3],a->nb[1],a->nb[2],a->nb[3],4);
        };
        auto v=tensor(width,4,tokens,2);
        auto gate=tensor(vector_gate ? width : 1,4,tokens,2);
        auto beta=tensor(1,4,tokens,2);
        auto state=tensor(width,width,4,2);
        out=ggml_gated_delta_net(ctx,view(qbase),view(kbase),v,gate,beta,state,slots);
    }
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buffer || !ggml_backend_supports_op(backend,out)) throw std::runtime_error("operation rejected");
    std::vector<float> result(ggml_nelements(out),-123.f);
    if (type==GGML_TYPE_F32) ggml_backend_tensor_set(out,result.data(),0,ggml_nbytes(out));
    int index=0;
    for (auto x: inputs) {
        std::vector<float> data(ggml_nelements(x));
        for (size_t i=0;i<data.size();++i)
            data[i]=kind<GGML_UNARY_OP_COUNT ? (int(i%125)-62)*0.5f : 0.11f*std::sin(float(i)*0.17f+index);
        if (kind>=GGML_UNARY_OP_COUNT+2)
            for (size_t i=0;i<data.size();++i) data[i]=(int((i+index*7)%41)-20)*0.25f;
        ++index;
        if (type==GGML_TYPE_F32) ggml_backend_tensor_set(x,data.data(),0,ggml_nbytes(x));
        else if (type==GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> values(data.size());
            ggml_fp32_to_fp16_row(data.data(),values.data(),values.size());
            ggml_backend_tensor_set(x,values.data(),0,ggml_nbytes(x));
        } else {
            std::vector<ggml_bf16_t> values(data.size());
            ggml_fp32_to_bf16_row(data.data(),values.data(),values.size());
            ggml_backend_tensor_set(x,values.data(),0,ggml_nbytes(x));
        }
    }
    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("execution failed");
    if (type==GGML_TYPE_F32) ggml_backend_tensor_get(out,result.data(),0,ggml_nbytes(out));
    else if (type==GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> values(result.size());
        ggml_backend_tensor_get(out,values.data(),0,ggml_nbytes(out));
        ggml_fp16_to_fp32_row(values.data(),result.data(),result.size());
    } else {
        std::vector<ggml_bf16_t> values(result.size());
        ggml_backend_tensor_get(out,values.data(),0,ggml_nbytes(out));
        ggml_bf16_to_fp32_row(values.data(),result.data(),result.size());
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

static void check_rank(ggml_backend_t backend,int n,int k,bool ascending,bool partial) {
    auto ctx=ggml_init({1<<20,nullptr,true});
    auto src=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,2);
    auto out=partial ? ggml_top_k(ctx,src,k) : ggml_argsort(ctx,src,ascending ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC);
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buf || !ggml_backend_supports_op(backend,out)) throw std::runtime_error("rank not supported");
    std::vector<float> data(2*n);
    for (int i=0;i<2*n;++i) data[i]=float((i*73)%263)+0.0001f*i;
    ggml_backend_tensor_set(src,data.data(),0,ggml_nbytes(src));
    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("rank graph failed");
    std::vector<int> got(2*k), reference(n);
    ggml_backend_tensor_get(out,got.data(),0,ggml_nbytes(out));
    for (int row=0;row<2;++row) {
        for (int j=0;j<n;++j) reference[j]=j;
        std::sort(reference.begin(),reference.end(),[&](int a,int b) {
            return ascending ? data[row*n+a]<data[row*n+b] : data[row*n+a]>data[row*n+b];
        });
        // TOP_K specifies membership only. ARGSORT also specifies order.
        if (partial) {
            std::sort(reference.begin(),reference.begin()+k);
            std::sort(got.begin()+row*k,got.begin()+(row+1)*k);
        }
        if (!std::equal(reference.begin(),reference.begin()+k,got.begin()+row*k))
            throw std::runtime_error("rank index mismatch");
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static std::vector<float> threshold_graph(ggml_backend_t backend) {
    auto ctx=ggml_init({1<<20,nullptr,true});
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,17,2);
    auto vals=ggml_cast(ctx,ids,GGML_TYPE_F32);
    auto mask=ggml_sub(ctx,ggml_fill(ctx,vals,3.f),vals);
    auto prefix=ggml_cumsum(ctx,ggml_clamp(ctx,mask,0.125f,2.f));
    auto out=ggml_add(ctx,prefix,ggml_sum(ctx,ggml_log(ctx,prefix)));
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buf) throw std::runtime_error("threshold allocation");
    std::vector<int> input(34);
    for (size_t i=0;i<input.size();++i) input[i]=i%7;
    ggml_backend_tensor_set(ids,input.data(),0,ggml_nbytes(ids));
    for (int i=0;i<ggml_graph_n_nodes(graph);++i)
        if (!ggml_backend_supports_op(backend,ggml_graph_node(graph,i))) throw std::runtime_error("threshold graph rejected");
    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("threshold graph failed");
    std::vector<float> result(34);
    ggml_backend_tensor_get(out,result.data(),0,ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

static std::vector<int32_t> slot_indices(ggml_backend_t backend,bool circular) {
    auto ctx=ggml_init({1<<20,nullptr,true});
    auto range=ggml_arange(ctx,-3.5f,65.5f,0.25f);
    auto reverse=ggml_scale_bias(ctx,range,-1.f,60.f);
    auto grid=ggml_transpose(ctx,ggml_reshape_2d(ctx,reverse,12,23));
    auto padded=circular ? ggml_pad_ext_circular(ctx,grid,-1,2,1,-1,0,0,0,0) :
                           ggml_pad_ext(ctx,grid,-1,2,1,-1,0,0,0,0);
    auto indices=ggml_cast(ctx,padded,GGML_TYPE_I32);
    // Use a noncontiguous source to exercise byte strides in integer copies.
    auto transposed=ggml_transpose(ctx,indices);
    auto result=ggml_cont(ctx,transposed);
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,result);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buffer || !ggml_backend_supports_op(backend,range) ||
        !ggml_backend_supports_op(backend,indices) || !ggml_backend_supports_op(backend,result) ||
        ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("recurrent slot-index graph failed");
    std::vector<int32_t> out(ggml_nelements(result));
    ggml_backend_tensor_get(result,out.data(),0,ggml_nbytes(result));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

static std::vector<int32_t> sampled_tokens(ggml_backend_t backend) {
    auto ctx=ggml_init({1<<20,nullptr,true});
    constexpr int width=257, rows=5;
    auto base=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width+1,rows);
    auto logits=ggml_view_2d(ctx,base,width,rows,base->nb[1],4);
    auto candidates=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,1,width);
    auto best=ggml_argmax(ctx,logits);
    auto result=ggml_get_rows(ctx,candidates,best);
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,result);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buffer || !ggml_backend_supports_op(backend,best) || !ggml_backend_supports_op(backend,result))
        throw std::runtime_error("sampling graph rejected");
    std::vector<float> x((width+1)*rows,-INFINITY);
    x[1+4]=x[1+198]=2;
    x[width+1+17]=NAN;
    x[width+1+88]=5;
    std::fill_n(x.begin()+2*(width+1),width+1,NAN);
    x[4*(width+1)+5]=INFINITY;
    x[4*(width+1)+width]=INFINITY;
    std::vector<int32_t> ids(width);
    for (int i=0;i<width;++i) ids[i]=123456789+i;
    ggml_backend_tensor_set(base,x.data(),0,ggml_nbytes(base));
    ggml_backend_tensor_set(candidates,ids.data(),0,ggml_nbytes(candidates));
    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("sampling failed");
    std::vector<int32_t> out(rows);
    ggml_backend_tensor_get(result,out.data(),0,ggml_nbytes(result));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

static std::vector<float> vision_op(ggml_backend_t backend,int mode,bool small) {
    auto ctx=ggml_init({2<<20,nullptr,true});
    ggml_tensor *src,*out,*activation=nullptr;
    if (mode<0) {
        src=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,65,17);
        activation=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,65,small ? 1 : 13);
        out=ggml_mul_mat(ctx,src,activation);
    } else {
        src=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,9,7,2,1);
        auto view=ggml_view_4d(ctx,src,8,7,2,1,src->nb[1],src->nb[2],src->nb[3],sizeof(float));
        out=ggml_interpolate(ctx,view,small ? 3 : 13,small ? 2 : 11,3,2,mode);
    }
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buf || !ggml_backend_supports_op(backend,out)) throw std::runtime_error("vision operation rejected");
    std::vector<float> weights(ggml_nelements(src));
    for (size_t i=0;i<weights.size();++i) weights[i]=std::sin(i*0.123f);
    if (activation) {
        std::vector<ggml_bf16_t> packed(weights.size());
        ggml_fp32_to_bf16_row(weights.data(),packed.data(),packed.size());
        ggml_backend_tensor_set(src,packed.data(),0,ggml_nbytes(src));
        std::vector<float> x(ggml_nelements(activation));
        for (size_t i=0;i<x.size();++i) x[i]=(int(i%17)-8)*0.0625f;
        ggml_backend_tensor_set(activation,x.data(),0,ggml_nbytes(activation));
    } else ggml_backend_tensor_set(src,weights.data(),0,ggml_nbytes(src));
    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("vision graph failed");
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out,result.data(),0,ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

int main() {
    ggml_backend_load_all();
    auto cpu=ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,nullptr);
    auto gpu=ggml_backend_init_by_name("CUDA0",nullptr);
    if (!cpu || !gpu) return 2;
    for (int mode : {-1,0,1,2,1|256,1|512,1|256|512,2|256,0|256}) for (bool small : {true,false}) {
        auto expected=vision_op(cpu,mode,small), actual=vision_op(gpu,mode,small);
        for (size_t i=0;i<actual.size();++i)
            if (!(std::abs(actual[i]-expected[i])<=0.000008f*(1.f+std::abs(expected[i]))))
                throw std::runtime_error("vision projection/interpolation mismatch");
    }
    std::puts("BF16 weight projections and strided nearest, bilinear, antialiased and bicubic interpolation matched CPU");
    using resize_fn=bool (*)(const uint8_t *,uint8_t *,int,int,int,int,int,const int *,const int32_t *,int,const int *,const int32_t *);
    auto resize=reinterpret_cast<resize_fn>(ggml_backend_reg_get_proc_address(ggml_backend_reg_by_name("CUDA"),"kepler_resize_rgb_u8"));
    if (!resize) throw std::runtime_error("missing RGB resampling");
    for (int mode : {1,2,3}) {
        int w=5,h=4,ow=(mode&1)?3:w,oh=(mode&2)?2:h;
        std::vector<uint8_t> src(w*h*3), mid(ow*h*3), out(ow*oh*3), expected(ow*oh*3);
        for (size_t i=0;i<src.size();++i) src[i]=uint8_t(i*73);
        int hb[]={0,3,1,3,2,3}, vb[]={0,3,1,3};
        int32_t weights[]={-524288,3670016,1048576,1048576,2097152,1048576,0,2621440,1572864};
        auto pixel=[&](const uint8_t *a,int stride,int i,const int32_t *k) {
            int sum=1<<21;
            for (int j=0;j<3;++j) sum+=a[i+stride*j]*k[j];
            return uint8_t(std::clamp(sum>>22,0,255));
        };
        if (mode&1) {
            for (int y=0;y<h;++y) for (int x=0;x<ow;++x) for (int c=0;c<3;++c)
                mid[3*(y*ow+x)+c]=pixel(src.data(),3,3*(y*w+hb[2*x])+c,weights+3*x);
        } else mid=src;
        if (mode&2) {
            for (int y=0;y<oh;++y) for (int x=0;x<ow;++x) for (int c=0;c<3;++c)
                expected[3*(y*ow+x)+c]=pixel(mid.data(),3*ow,3*(vb[2*y]*ow+x)+c,weights+3*y);
        } else expected=mid;
        if (!resize(src.data(),out.data(),w,h,ow,oh,(mode&1)?3:0,hb,weights,(mode&2)?3:0,vb,weights) || out!=expected)
            throw std::runtime_error("fixed-point resize mismatch");
    }
    std::puts("RGB horizontal, vertical and two-pass filters match every reference pixel");
    using rgb_fn=bool (*)(const uint8_t *,float *,size_t,const float *,const float *);
    auto reg=ggml_backend_reg_by_name("CUDA");
    auto rgb=reinterpret_cast<rgb_fn>(ggml_backend_reg_get_proc_address(reg,"kepler_normalize_rgb_u8"));
    if (!rgb) throw std::runtime_error("missing RGB conversion");
    std::vector<uint8_t> pixels(129*127*3);
    for (size_t i=0;i<pixels.size();++i) pixels[i]=uint8_t(i);
    std::vector<float> normalized(pixels.size(),-123);
    float mean[]={0.49f,0.22f,0.53f}, dev[]={0.28f,0.51f,0.33f};
    setenv("KEPLER_DEVICE_MIB","0",1);
    if (rgb(pixels.data(),normalized.data(),pixels.size(),mean,dev) ||
        !std::all_of(normalized.begin(),normalized.end(),[](float x){ return x==-123; }))
        throw std::runtime_error("RGB allocation refusal modified output");
    unsetenv("KEPLER_DEVICE_MIB");
    if (!rgb(pixels.data(),normalized.data(),pixels.size(),mean,dev)) throw std::runtime_error("RGB recovery failed");
    for (size_t i=0;i<pixels.size();++i)
        if (normalized[i]!=(pixels[i]/255.f-mean[i%3])/dev[i%3]) throw std::runtime_error("RGB mismatch");
    std::puts("RGB FP32 conversion exact for every byte value in each channel, allocation refusal and retry passed");
    for (int n : {1,7,32,257,1537}) {
        for (auto backend : {cpu,gpu}) {
            for (bool asc : {true,false}) check_rank(backend,n,n,asc,false);
            for (int k : {1,std::min(40,n),n}) check_rank(backend,n,k,false,true);
        }
    }
    auto threshold=threshold_graph(cpu), cuda_threshold=threshold_graph(gpu);
    for (size_t i=0;i<threshold.size();++i)
        if (!(std::abs(threshold[i]-cuda_threshold[i])<0.0001f)) throw std::runtime_error("candidate threshold mismatch");
    std::puts("Ranking, candidate counts, prefix sums and thresholds matched reference");
    for (bool circular : {false,true}) if (slot_indices(cpu,circular)!=slot_indices(gpu,circular)) throw std::runtime_error("recurrent slot-index mismatch");
    std::puts("ARANGE, SCALE, zero/circular PAD, I32 cast and strided integer copy match CPU exactly");
    auto cpu_tokens=sampled_tokens(cpu);
    if (cpu_tokens!=sampled_tokens(gpu)) throw std::runtime_error("sampling index mismatch");
    std::puts("ARGMAX and integer candidate gather match CPU for ties, infinities, NaN and strided rows");
    auto check=[&](int kind,int width,int tokens,int slots,bool vector_gate) {
        auto expected=run(cpu,kind,width,tokens,slots,vector_gate);
        auto actual=run(gpu,kind,width,tokens,slots,vector_gate);
        double worst=0;
        for (size_t i=0;i<actual.size();++i) {
            double err=std::abs(double(expected[i])-actual[i])/(1.+std::abs(double(expected[i])));
            worst=std::max(worst,err);
            // The pinned CPU GELU path looks up an FP16-rounded result. Check the
            // device result against the FP32 formula as well as the CPU table.
            double tolerance=0.00002;
            if (kind==GGML_UNARY_OP_GELU) {
                double x=(int(i%125)-62)*0.5;
                double oracle=0.5*x*(1.+std::tanh(0.7978845608028654*x*(1.+0.044715*x*x)));
                if (!(std::abs(actual[i]-oracle)<=0.000002*(1.+std::abs(oracle))))
                    throw std::runtime_error("FP32 GELU oracle mismatch");
                tolerance=0.00049;
            }
            if (!(err<=tolerance)) {
                std::fprintf(stderr,"kind=%d i=%zu cpu=%.9g gpu=%.9g error=%g\n",kind,i,expected[i],actual[i],err);
                throw std::runtime_error("numerical mismatch");
            }
        }
        std::printf("kind=%d width=%d tokens=%d snapshots=%d vector_gate=%d n=%zu max_scaled_error=%.9g\n",
                    kind,width,tokens,slots,vector_gate,actual.size(),worst);
    };
    for (int op=0; op<GGML_GLU_OP_COUNT; ++op) for (int layout : {0,1,2}) {
        const int kind=GGML_UNARY_OP_COUNT+2+op;
        auto ref=run(cpu,kind,65,1,layout,false);
        for (auto type : {GGML_TYPE_F32,GGML_TYPE_F16,GGML_TYPE_BF16}) {
            auto actual=run(gpu,kind,65,1,layout,false,type);
            const float tol=type==GGML_TYPE_F32 ? 0.00049f : type==GGML_TYPE_F16 ? 0.0015f : 0.009f;
            for (size_t i=0; i<actual.size(); ++i)
                if (!(std::abs(actual[i]-ref[i])<=tol*(1.f+std::abs(ref[i])))) {
                    std::fprintf(stderr,"GLU variant=%d layout=%d type=%d index=%zu CPU=%g device=%g\n",
                                 op,layout,type,i,ref[i],actual[i]);
                    throw std::runtime_error("GLU reference mismatch");
                }
        }
    }
    std::puts("All seven GLU variants matched CPU in split, packed and swapped layouts at three storage precisions");
    for (int k=0;k<GGML_UNARY_OP_COUNT;++k) check(k,65,1,1,false);
    for (auto type:{GGML_TYPE_F16,GGML_TYPE_BF16}) for (int k=0;k<GGML_UNARY_OP_COUNT;++k) {
        auto expected=run(cpu,k,65,1,1,false);
        auto actual=run(gpu,k,65,1,1,false,type);
        for (size_t i=0;i<actual.size();++i) {
            double value=expected[i];
            if (k==GGML_UNARY_OP_GELU) {
                double x=(int(i%125)-62)*0.5;
                value=0.5*x*(1.+std::tanh(0.7978845608028654*x*(1.+0.044715*x*x)));
            }
            float ref=type==GGML_TYPE_F16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(value)) :
                                           ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
            if (actual[i]==ref) continue;
            // One output ULP covers rounding on opposite sides of a midpoint.
            float epsilon=type==GGML_TYPE_F16 ? 0.000977f : 0.007813f;
            if (!std::isfinite(ref) || !std::isfinite(actual[i]) ||
                std::abs(actual[i]-ref)>epsilon*std::abs(ref)+0.00000012f)
                throw std::runtime_error("16-bit storage unary mismatch");
        }
    }
    std::puts("22 unary variants checked with FP16 and software BF16 storage");
    for (int width:{16,33,128}) for (int tokens:{1,7}) {
        check(GGML_UNARY_OP_COUNT,width,tokens,1,false);
        for (bool vector_gate:{false,true}) for (int slots:{1,4})
            check(GGML_UNARY_OP_COUNT+1,width,tokens,slots,vector_gate);
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
}
