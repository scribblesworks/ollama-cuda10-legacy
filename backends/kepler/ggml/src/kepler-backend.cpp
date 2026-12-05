#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "kepler-device.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>

extern "C" int device_finish();

namespace {
const size_t                    mib = 1024 * 1024;
std::mutex                      ledger;
size_t                          used = 0, peak = 0;
char                            gpu_name[256]{}, pci_id[32]{};
bool                            found = false;
std::atomic<unsigned long long> transferred[3]{}, copies[3]{}, completed[GGML_OP_COUNT]{};

// Accepted host submissions, divided by the native support and active backend set.
enum host_reason { unsupported, resident_elsewhere, device_excluded, reason_count };

std::atomic<unsigned long long> host_ops[reason_count][GGML_OP_COUNT]{};
std::atomic<unsigned long long> launch_ns{}, fence_ns{};
void                            copy_bytes(void * dst, const void * src, size_t n, int direction);

void report_stage(const char * stage) {
    if (!std::getenv("KEPLER_DEVICE_METRICS")) {
        return;
    }
    std::lock_guard<std::mutex> lock(ledger);
    std::ostringstream          line;
    line << "Kepler process metrics " << stage << ": buffers=" << used << " peak=" << peak;
    const char * directions[] = { "H2D", "D2H", "D2D" };
    for (int i = 0; i < 3; ++i) {
        line << ' ' << directions[i] << '=' << copies[i].load() << '/' << transferred[i].load();
    }
    line << " dispatch_ns=" << launch_ns.load() << " final_fence_ns=" << fence_ns.load();
    for (int op = 0; op < GGML_OP_COUNT; op++) {
        auto n = completed[op].load();
        if (n) {
            line << ' ' << ggml_op_name((ggml_op) op) << '=' << n;
        }
    }
    static const char * reasons[] = { "unsupported", "scheduler", "excluded" };
    for (int r = 0; r < reason_count; r++) {
        for (int op = 0; op < GGML_OP_COUNT; op++) {
            auto count = host_ops[r][op].load();
            if (count) {
                line << " host_" << reasons[r] << '_' << ggml_op_name((ggml_op) op) << '=' << count;
            }
        }
    }
    line << '\n';
    const auto record = line.str();
    std::fwrite(record.data(), 1, record.size(), stderr);
}

ggml_backend_buffer_type buffer_type;
ggml_backend_device      device;
ggml_backend_reg         registry;

size_t cap() {
    const char * s = std::getenv("KEPLER_DEVICE_MIB");
    if (!s || std::strcmp(s, "auto") == 0) {
        return std::numeric_limits<size_t>::max();
    }
    char *        end;
    unsigned long n = std::strtoul(s, &end, 10);
    return end != s && !*end && n <= 2048 ? n * mib : 0;
}

void memory(ggml_backend_dev_t, size_t * available, size_t * total) {
    size_t                      free = 0;
    std::lock_guard<std::mutex> lock(ledger);
    *total = 0;
    if (device_free_memory(&free, total)) {
        *available = 0;
        return;
    }
    *available = std::min(free - std::min(free, 256 * mib), cap() - std::min(cap(), used));
}

void verify(int e) {
    if (e) {
        GGML_ABORT("Kepler device I/O failed: %s", device_error(e));
    }
}

void copy_bytes(void * dst, const void * src, size_t bytes, int dir) {
    verify(device_copy(dst, src, bytes, dir));
    ++copies[dir];
    transferred[dir] += bytes;
}

void destroy(ggml_backend_buffer_t b) {
    std::lock_guard<std::mutex> lock(ledger);
    device_release(b->context);
    used -= b->size;
}

ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t t, size_t bytes) {
    std::lock_guard<std::mutex> lock(ledger);
    size_t                      free = 0, total = 0;
    void *                      p = nullptr;
    if (device_free_memory(&free, &total) || bytes > free - std::min(free, 256 * mib) ||
        bytes > cap() - std::min(cap(), used) || device_alloc(&p, std::max(size_t(1), bytes))) {
        std::fprintf(stderr, "Kepler device buffer refused %zu bytes, live free=%zu, accounted=%zu, cap=%zu\n", bytes,
                     free, used, cap());
        return nullptr;
    }
    ggml_backend_buffer_i f{};
    f.free_buffer = destroy;
    f.get_base    = [](ggml_backend_buffer_t b) {
        return b->context;
    };
    f.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * a, uint8_t v, size_t o, size_t n) {
        verify(device_fill((char *) a->data + o, v, n));
    };
    f.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * a, const void * p, size_t o, size_t n) {
        copy_bytes((char *) a->data + o, p, n, 0);
    };
    f.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * a, void * p, size_t o, size_t n) {
        copy_bytes(p, (char *) a->data + o, n, 1);
    };
    f.clear = [](ggml_backend_buffer_t b, uint8_t v) {
        verify(device_fill(b->context, v, b->size));
    };
    f.cpy_tensor = [](ggml_backend_buffer_t, const ggml_tensor * a, ggml_tensor * b) {
        auto owner = a->view_src ? a->view_src->buffer : a->buffer;
        if (!owner || owner->buft != &buffer_type) {
            return false;
        }
        copy_bytes(b->data, a->data, ggml_nbytes(a), 2);
        return true;
    };
    used += bytes;
    peak = std::max(peak, used);
    return ggml_backend_buffer_init(t, f, p, bytes);
}

// Input and destination are disjoint. mtmd discards partial output on failure.
bool normalize_rgb(const uint8_t *input,float *output,size_t elements,const float *mean,const float *deviation) {
    if (!elements || elements%3 || elements>(SIZE_MAX-3)/5) return false;
    size_t offset=(elements+3)&~size_t(3), bytes=elements*sizeof(float);
    auto buffer=allocate(&buffer_type,offset+bytes);
    if (!buffer) return false;
    auto base=static_cast<uint8_t *>(buffer->context);
    auto dst=reinterpret_cast<float *>(base+offset);
    rgb_parameters p{};
    std::copy_n(mean,3,p.mean);
    std::copy_n(deviation,3,p.deviation);
    int error=device_copy(base,input,elements,0);
    if (!error) {
        ++copies[0];
        transferred[0]+=elements;
        error=device_rgb_normalize(base,dst,elements,p);
    }
    if (!error) error=device_copy(output,dst,bytes,1);
    ggml_backend_buffer_free(buffer);
    if (error) {
        std::fprintf(stderr,"Kepler RGB normalization failed: %s\n",device_error(error));
        return false;
    }
    ++copies[1];
    transferred[1]+=bytes;
    return true;
}

// Reuse mtmd's pinned fixed-point filter tables. Keep the horizontal pass
// on device until the vertical pass completes. The caller owns output scratch.
bool resize_rgb(const uint8_t *src,uint8_t *dst,int w,int h,int ow,int oh,
                int ht,const int *hb,const int32_t *hw,int vt,const int *vb,const int32_t *vw) {
    for (int n : {w,h,ow,oh}) if (n<1 || n>65536) return false;
    if (ht<0 || vt<0 || (!ht && w!=ow) || (!vt && h!=oh) || (!ht && !vt)) return false;
    if ((ht && (!hb || !hw)) || (vt && (!vb || !vw))) return false;
    size_t input=size_t(w)*h*3, output=size_t(ow)*oh*3, mid=ht && vt ? size_t(ow)*h*3 : 0;
    size_t hb_bytes=ht ? sizeof(int)*2*ow : 0, hw_bytes=sizeof(int32_t)*ow*ht;
    size_t vb_bytes=vt ? sizeof(int)*2*oh : 0, vw_bytes=sizeof(int32_t)*oh*vt;
    auto buffer=allocate(&buffer_type,hb_bytes+hw_bytes+vb_bytes+vw_bytes+input+output+mid);
    if (!buffer) return false;
    auto base=static_cast<uint8_t *>(buffer->context);
    auto d_hb=reinterpret_cast<int *>(base), d_hw=reinterpret_cast<int32_t *>(base+hb_bytes);
    auto d_vb=reinterpret_cast<int *>(base+hb_bytes+hw_bytes);
    auto d_vw=reinterpret_cast<int32_t *>(base+hb_bytes+hw_bytes+vb_bytes);
    auto d_in=base+hb_bytes+hw_bytes+vb_bytes+vw_bytes, d_out=d_in+input, d_mid=d_out+output;
    int error=0;
    auto upload=[&](void *d,const void *s,size_t bytes) {
        if (error || !bytes) return;
        error=device_copy(d,s,bytes,0);
        if (!error) { ++copies[0]; transferred[0]+=bytes; }
    };
    upload(d_in,src,input);
    upload(d_hb,hb,hb_bytes); upload(d_hw,hw,hw_bytes);
    upload(d_vb,vb,vb_bytes); upload(d_vw,vw,vw_bytes);
    if (!error && ht) error=device_resample_axis(d_in,mid ? d_mid : d_out,w,ow,h,false,ht,d_hb,d_hw);
    if (!error && vt) error=device_resample_axis(mid ? d_mid : d_in,d_out,ow,ow,oh,true,vt,d_vb,d_vw);
    if (!error) error=device_copy(dst,d_out,output,1);
    ggml_backend_buffer_free(buffer);
    if (error) {
        std::fprintf(stderr,"Kepler RGB resampling failed: %s\n",device_error(error));
        return false;
    }
    ++copies[1]; transferred[1]+=output;
    return true;
}

bool real(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
}

bool weight_type(ggml_type t) {
    return real(t) || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K;
}

bool metadata(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

static_assert(GGML_UNARY_OP_COUNT == 22, "review newly added unary variants");
static_assert(int(unary_kind::abs) == GGML_UNARY_OP_ABS);
static_assert(int(unary_kind::sgn) == GGML_UNARY_OP_SGN);
static_assert(int(unary_kind::neg) == GGML_UNARY_OP_NEG);
static_assert(int(unary_kind::step) == GGML_UNARY_OP_STEP);
static_assert(int(unary_kind::tanh) == GGML_UNARY_OP_TANH);
static_assert(int(unary_kind::elu) == GGML_UNARY_OP_ELU);
static_assert(int(unary_kind::relu) == GGML_UNARY_OP_RELU);
static_assert(int(unary_kind::sigmoid) == GGML_UNARY_OP_SIGMOID);
static_assert(int(unary_kind::gelu) == GGML_UNARY_OP_GELU);
static_assert(int(unary_kind::gelu_quick) == GGML_UNARY_OP_GELU_QUICK);
static_assert(int(unary_kind::silu) == GGML_UNARY_OP_SILU);
static_assert(int(unary_kind::hardswish) == GGML_UNARY_OP_HARDSWISH);
static_assert(int(unary_kind::hardsigmoid) == GGML_UNARY_OP_HARDSIGMOID);
static_assert(int(unary_kind::exp) == GGML_UNARY_OP_EXP);
static_assert(int(unary_kind::expm1) == GGML_UNARY_OP_EXPM1);
static_assert(int(unary_kind::softplus) == GGML_UNARY_OP_SOFTPLUS);
static_assert(int(unary_kind::gelu_erf) == GGML_UNARY_OP_GELU_ERF);
static_assert(int(unary_kind::xielu) == GGML_UNARY_OP_XIELU);
static_assert(int(unary_kind::floor) == GGML_UNARY_OP_FLOOR);
static_assert(int(unary_kind::ceil) == GGML_UNARY_OP_CEIL);
static_assert(int(unary_kind::round) == GGML_UNARY_OP_ROUND);
static_assert(int(unary_kind::trunc) == GGML_UNARY_OP_TRUNC);

bool supports_delta(const ggml_tensor *d) {
    for (int i=0; i<6; ++i) if (!d->src[i] || d->src[i]->type!=GGML_TYPE_F32) return false;
    auto v=d->src[2], gate=d->src[3], beta=d->src[4], state=d->src[5];
    for (int i=0; i<2; ++i) {
        auto a=d->src[i];
        if (a->nb[0]!=sizeof(float) || a->ne[0]!=v->ne[0] || a->ne[2]!=v->ne[2] ||
            a->ne[1]<1 || a->ne[3]<1 || v->ne[3]%a->ne[3]) return false;
    }
    for (int i=1; i<4; ++i) if (gate->ne[i]!=v->ne[i] || beta->ne[i]!=v->ne[i]) return false;
    return d->type==GGML_TYPE_F32 && ggml_is_contiguous(d) && d->op_params[0]>=1 &&
           (gate->ne[0]==1 || gate->ne[0]==v->ne[0]) && gate->nb[0]==sizeof(float) && beta->ne[0]==1 &&
           state->ne[0]==v->ne[0] && state->ne[1]==v->ne[0] && state->ne[2]==v->ne[1] &&
           state->ne[3]==v->ne[3] && d->ne[0]==v->ne[0]*v->ne[1] &&
           d->ne[1]==v->ne[3]*(v->ne[2]+int64_t(d->op_params[0])*v->ne[0]) && d->ne[2]==1 && d->ne[3]==1;
}

bool supports(ggml_backend_dev_t, const ggml_tensor * d) {
    auto a = d->src[0], b = d->src[1];
    switch (d->op) {
        case GGML_OP_FILL:
            return a && real(d->type);
        case GGML_OP_SUB:
            return a && b && a->type==GGML_TYPE_F32 && b->type==a->type && d->type==a->type &&
                   ggml_are_same_shape(a,d) && ggml_can_repeat(b,a);
        case GGML_OP_LOG:
        case GGML_OP_CLAMP:
        case GGML_OP_CUMSUM:
            return a && a->type==GGML_TYPE_F32 && d->type==a->type && ggml_are_same_shape(a,d);
        case GGML_OP_SUM:
            return a && a->type==GGML_TYPE_F32 && d->type==a->type && ggml_nelements(d)==1;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return a && a->type==GGML_TYPE_F32 && d->type==GGML_TYPE_I32 && ggml_is_contiguous(d) &&
                   a->ne[0]<=INT32_MAX && d->ne[0]>0 && d->ne[0]<=a->ne[0] &&
                   a->ne[1]==d->ne[1] && a->ne[2]==d->ne[2] && a->ne[3]==d->ne[3];
        case GGML_OP_PAD:
            return a && a->type==GGML_TYPE_F32 && d->type==a->type && ggml_is_contiguous(d) &&
                   (!d->op_params[8] || !ggml_is_empty(a));
        case GGML_OP_ARANGE:
            return d->type==GGML_TYPE_F32 && ggml_is_vector(d) && ggml_is_contiguous(d);
        case GGML_OP_UPSCALE:
            return a && a->type==GGML_TYPE_F32 && d->type==GGML_TYPE_F32 &&
                   (d->op_params[0]&255)<GGML_SCALE_MODE_COUNT &&
                   !(d->op_params[0]&~(255|GGML_SCALE_FLAG_ALIGN_CORNERS|GGML_SCALE_FLAG_ANTIALIAS));
        case GGML_OP_ARGMAX:
            return a && a->type==GGML_TYPE_F32 && d->type==GGML_TYPE_I32 && ggml_is_matrix(a) &&
                   a->ne[0]>0 && a->ne[0]<=INT32_MAX && ggml_nelements(d)==a->ne[1];
        case GGML_OP_GATED_DELTA_NET:
            return supports_delta(d);
        case GGML_OP_SSM_CONV:
            return a && b && a->type==GGML_TYPE_F32 && b->type==GGML_TYPE_F32 && d->type==GGML_TYPE_F32 &&
                   b->ne[0]>0 && a->ne[0]==d->ne[1]+b->ne[0]-1 && a->ne[1]==d->ne[0] &&
                   b->ne[1]==d->ne[0] && a->ne[2]==d->ne[2] && a->ne[3]==1 && d->ne[3]==1 &&
                   b->ne[2]==1 && b->ne[3]==1;
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
            return a && ggml_nelements(a)==ggml_nelements(d) &&
                   ((real(a->type) && real(d->type)) || (a->type==GGML_TYPE_I32 && d->type==GGML_TYPE_F32) ||
                    (d->type==GGML_TYPE_I32 && (a->type==GGML_TYPE_I32 || a->type==GGML_TYPE_F32)));
        case GGML_OP_GLU:
            return a && (real(a->type) || a->type==GGML_TYPE_BF16) && d->type==a->type &&
                   a->ne[1]==d->ne[1] && a->ne[2]==d->ne[2] && a->ne[3]==d->ne[3] &&
                   (b ? (b->type==a->type && ggml_are_same_shape(a,b) && ggml_are_same_shape(a,d)) :
                        a->ne[0]/2==d->ne[0]) && unsigned(ggml_get_glu_op(d))<GGML_GLU_OP_COUNT;
        case GGML_OP_IM2COL:
            return a && b && real(b->type) && real(d->type) && d->op_params[6] == 1;
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return a && a->type==GGML_TYPE_F32 && d->type==GGML_TYPE_F32;
        case GGML_OP_UNARY:
            return a && (real(a->type) || a->type==GGML_TYPE_BF16) &&
                   (a->type==d->type || d->type==GGML_TYPE_F32) && ggml_are_same_shape(a,d) &&
                   unsigned(ggml_get_unary_op(d))<GGML_UNARY_OP_COUNT;
        case GGML_OP_MUL:
        case GGML_OP_ADD:
            return a && b && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && d->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(a, d) && ggml_can_repeat(b, a);
        case GGML_OP_GET_ROWS:
            return a && b && b->type == GGML_TYPE_I32 &&
                   ((weight_type(a->type) && d->type == GGML_TYPE_F32) ||
                    (a->type == GGML_TYPE_I32 && d->type == GGML_TYPE_I32));
        case GGML_OP_SET_ROWS:
            return a && b && d->src[2] && real(a->type) && real(d->type) &&
                   (b->type == GGML_TYPE_I32 || b->type == GGML_TYPE_I64) && d->view_src;
        case GGML_OP_CONCAT:
            // ggml_concat validates matching extents outside the concatenation axis.
            return a && b && real(a->type) && a->type == b->type && a->type == d->type &&
                   d->op_params[0] >= 0 && d->op_params[0] < GGML_MAX_DIMS;
        case GGML_OP_SCALE:
            return a && real(a->type) && a->type == d->type && ggml_are_same_shape(a, d);
        case GGML_OP_SOFT_MAX:
            return a && a->type == GGML_TYPE_F32 && d->type == GGML_TYPE_F32 && d->nb[0] == sizeof(float) &&
                   a->ne[0] < std::numeric_limits<int>::max() - 128 && a->ne[2] <= std::numeric_limits<int>::max() &&
                   (!b || (real(b->type) && b->ne[0] == a->ne[0] && b->ne[1] >= a->ne[1])) &&
                   (!d->src[2] || (d->src[2]->type == GGML_TYPE_F32 && d->src[2]->ne[0] == a->ne[2]));
        case GGML_OP_FLASH_ATTN_EXT:
            {
                auto v = d->src[2], m = d->src[3], rows = d->src[5];
                return a && b && v && real(a->type) && real(b->type) && real(v->type) &&
                       (!d->src[4] || (d->src[4]->type == GGML_TYPE_F32 && d->src[4]->ne[0] == a->ne[2])) && a->ne[0] == b->ne[0] && a->ne[0] <= 256 &&
                       v->ne[0] <= 256 && b->ne[1] == v->ne[1] && a->ne[2] % b->ne[2] == 0 &&
                       a->ne[2] % v->ne[2] == 0 &&
                       ((!rows && a->ne[3] == b->ne[3] && a->ne[3] == v->ne[3]) ||
                        (rows && rows->type == GGML_TYPE_I32 && m && rows->ne[1] == a->ne[3] && b->ne[3] == 1 &&
                         v->ne[3] == 1)) &&
                       (!m || (m->type == GGML_TYPE_F16 && m->ne[0] >= (rows ? rows->ne[0] : b->ne[1]) &&
                               m->ne[1] >= a->ne[1]));
            }
        case GGML_OP_ROPE:
            {
                const auto * p    = d->op_params;
                int          mode = p[2];
                return a && b && real(a->type) && b->type == GGML_TYPE_I32 && a->ne[0] % 2 == 0 &&
                       p[1] > 0 && p[1] % 2 == 0 && p[15] >= 0 && p[15] % 2 == 0 && p[15] + p[1] <= a->ne[0] &&
                       (mode == 0 || mode == 2 || mode == 8 || mode == 24 || mode == 40) &&
                       (!(mode & 8) || (p[11] + p[12] + p[13] + p[14] > 0)) &&
                       (mode != 24 || (p[15] == 0 && p[1] * 2 == a->ne[0] && !d->src[2]));
            }
        case GGML_OP_MUL_MAT:
            return a && b && weight_type(a->type) && real(b->type) && d->type == GGML_TYPE_F32 &&
                   a->ne[0] == b->ne[0] && (real(a->type) || !ggml_is_transposed(a));
        default:
            return metadata(d->op);
    }
}

void record_host(ggml_cgraph * graph, bool present) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        const auto * t = ggml_graph_node(graph, i);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || metadata(t->op) || ggml_is_empty(t)) {
            continue;
        }
        auto reason = !supports(&device, t) ? unsupported : present ? resident_elsewhere : device_excluded;
        ++host_ops[reason][t->op];
    }
}

device_tensor describe(const ggml_tensor * t) {
    device_tensor v{};
    if (!t) {
        return v;
    }
    v.data = (char *) t->data;
    std::copy_n(t->ne, 4, v.ne);
    std::copy_n(t->nb, 4, v.nb);
    switch (t->type) {
        case GGML_TYPE_BF16:
            v.type = bf16_storage;
            break;
        case GGML_TYPE_F16:
            v.type = fp16;
            break;
        case GGML_TYPE_I32:
            v.type = i32;
            break;
        case GGML_TYPE_I64:
            v.type = i64;
            break;
        case GGML_TYPE_Q4_0:
            v.type = q4_0;
            break;
        case GGML_TYPE_Q8_0:
            v.type = q8_0;
            break;
        case GGML_TYPE_Q4_K:
            v.type = q4_k;
            break;
        case GGML_TYPE_Q6_K:
            v.type = q6_k;
            break;
        default:
            v.type = fp32;
    }
    return v;
}

struct workspace {
    ggml_backend_buffer_t buffer         = nullptr;
    void *                handle         = nullptr;
    ggml_backend_buffer_t validity       = nullptr;
    bool                  enabled        = false;
    bool                  q8_activations = false;
    bool                  cpu_kv_rounding = false;
    bool                  fp32_decode = false;
    unsigned long long    gemm = 0, attention = 0, default_kernel = 0, k_block_projections = 0, fp32_decode_projections = 0;

    workspace() {
        const char * value = std::getenv("KEPLER_DEVICE_BLAS");
        enabled            = value && std::strcmp(value, "1") == 0;
        value = std::getenv("LLAMA_KEPLER_EXPERIMENTAL_DECODE");
        fp32_decode = value && std::strcmp(value, "1") == 0;
        value = std::getenv("KEPLER_CPU_KV_ROUNDING");
        cpu_kv_rounding = value && std::strcmp(value,"1")==0;
        value              = std::getenv("KEPLER_Q8_ACTIVATIONS");
        q8_activations     = value && std::strcmp(value, "1") == 0;
    }

    void acquire(bool & attempted) {
        if (!enabled || buffer || attempted) {
            return;
        }
        attempted = true;
        size_t available, total;
        memory(&device, &available, &total);
        if (available < mib) {
            return;
        }
        if (!handle) {
            handle = device_blas_create();
        }
        if (!handle) {
            return;
        }
        for (size_t n = 16 * mib; n >= mib; n /= 2) {
            if (n > available) {
                continue;
            }
            buffer = ggml_backend_buft_alloc_buffer(&buffer_type, n);
            if (buffer) {
                break;
            }
        }
    }

    ~workspace() {
        if (validity) {
            ggml_backend_buffer_free(validity);
        }
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        device_blas_destroy(handle);
        if (enabled) {
            std::fprintf(stderr,
                         "Kepler device BLAS completed matmul=%llu attention=%llu direct-kernel selections=%llu\n",
                         gemm, attention, default_kernel);
            if (fp32_decode_projections) std::fprintf(stderr, "Kepler completed FP32 decode projections=%llu\n", fp32_decode_projections);
            if (k_block_projections) std::fprintf(stderr, "Kepler completed Q8_K activation projections=%llu\n", k_block_projections);
        }
    }
};

ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    using clock      = std::chrono::steady_clock;
    const auto start = clock::now();
    auto &     work  = *static_cast<workspace *>(backend->context);
    bool       workspace_attempted = false;
    unsigned k_block_projections = 0, fp32_decode_projections = 0;
    unsigned   counts[GGML_OP_COUNT]{};
    if (!work.validity) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
            auto t = ggml_graph_node(graph, i);
            if (t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_GET_ROWS ||
                (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[5])) {
                work.validity = ggml_backend_buft_alloc_buffer(&buffer_type, sizeof(int));
                if (!work.validity) {
                    return GGML_STATUS_ALLOC_FAILED;
                }
                break;
            }
        }
    }
    int * flag = work.validity ? static_cast<int *>(work.validity->context) : nullptr;
    int   e    = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        if (metadata(t->op) || ggml_is_empty(t) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (!supports(&device, t)) {
            return GGML_STATUS_FAILED;
        }
        if (t->op == GGML_OP_CONCAT) {
            e = device_concat(describe(t), describe(t->src[0]), describe(t->src[1]), t->op_params[0]);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_SCALE) {
            float params[2];
            std::memcpy(params, t->op_params, sizeof(params));
            e = device_scale(describe(t), describe(t->src[0]), params[0], params[1]);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_SOFT_MAX) {
            float params[2];
            std::memcpy(params, t->op_params, sizeof(params));
            e = device_softmax(describe(t), describe(t->src[0]), describe(t->src[1]), describe(t->src[2]), params[0],
                               params[1]);
            if (e) {
                break;
            }
            ++counts[t->op];
            continue;
        }
        if (t->op==GGML_OP_ARGSORT || t->op==GGML_OP_TOP_K) {
            e=device_rank(describe(t),describe(t->src[0]),t->op==GGML_OP_TOP_K || t->op_params[0]==GGML_SORT_ORDER_DESC);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op==GGML_OP_SUM || t->op==GGML_OP_CUMSUM) {
            e=device_reduce(describe(t),describe(t->src[0]),t->op==GGML_OP_CUMSUM);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op==GGML_OP_CLAMP) {
            float bounds[2];
            std::memcpy(bounds,t->op_params,sizeof(bounds));
            e=device_clamp(describe(t),describe(t->src[0]),bounds[0],bounds[1]);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op==GGML_OP_ARANGE) {
            float params[3];
            std::memcpy(params,t->op_params,sizeof(params));
            e=device_arange(describe(t),params[0],params[2]);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op==GGML_OP_PAD) {
            padding_offsets offsets{};
            for (int dim=0;dim<4;++dim) offsets.left[dim]=t->op_params[dim*2];
            e=device_pad(describe(t),describe(t->src[0]),offsets,t->op_params[8]!=0);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_UPSCALE) {
            int flags=t->op_params[0];
            e=device_interpolate(describe(t),describe(t->src[0]),flags&255,
                                 flags&GGML_SCALE_FLAG_ALIGN_CORNERS,flags&GGML_SCALE_FLAG_ANTIALIAS);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_ARGMAX) {
            e=device_argmax(describe(t),describe(t->src[0]));
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_GLU && (ggml_get_glu_op(t)!=GGML_GLU_OP_SWIGLU || t->type!=GGML_TYPE_F32)) {
            static_assert(int(glu_kind::swiglu_clamp)+1==GGML_GLU_OP_COUNT,"Review the pinned GLU variants");
            float alpha,limit;
            std::memcpy(&alpha,t->op_params+2,sizeof(alpha));
            std::memcpy(&limit,t->op_params+3,sizeof(limit));
            e=device_glu(describe(t),describe(t->src[0]),describe(t->src[1]),
                         static_cast<glu_kind>(ggml_get_glu_op(t)),t->op_params[1]!=0,alpha,limit);
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_GATED_DELTA_NET || t->op == GGML_OP_SSM_CONV || t->op == GGML_OP_UNARY) {
            if (t->op == GGML_OP_GATED_DELTA_NET) {
                e=device_delta_net(describe(t), describe(t->src[0]), describe(t->src[1]), describe(t->src[2]),
                                   describe(t->src[3]), describe(t->src[4]), describe(t->src[5]), t->op_params[0]);
            } else if (t->op == GGML_OP_SSM_CONV) {
                e=device_ssm_conv(describe(t), describe(t->src[0]), describe(t->src[1]));
            } else {
                unary_parameters params{};
                std::memcpy(&params,t->op_params+1,sizeof(params));
                e=device_unary(describe(t),describe(t->src[0]),static_cast<unary_kind>(ggml_get_unary_op(t)),params);
            }
            if (e) break;
            ++counts[t->op];
            continue;
        }
        if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            float scale, bias, softcap;
            std::memcpy(&scale, t->op_params, sizeof(float));
            std::memcpy(&bias, t->op_params + 1, sizeof(float));
            std::memcpy(&softcap, t->op_params + 2, sizeof(float));
            if (work.enabled && !work.cpu_kv_rounding && !t->src[4] && bias == 0.f && softcap == 0.f && !t->src[5] && t->src[0]->ne[1] >= 8) {
                work.acquire(workspace_attempted);
                if (work.buffer) {
                    e = device_blas_attention(work.handle, (float *) work.buffer->context, work.buffer->size,
                                              describe(t), describe(t->src[0]), describe(t->src[1]),
                                              describe(t->src[2]), describe(t->src[3]), scale);
                    if (e == 0) {
                        ++work.attention;
                        ++counts[t->op];
                        continue;
                    }
                    if (e != -1) {
                        break;
                    }
                }
                ++work.default_kernel;
            }
            // The pinned x86 CPU implementation widens K/V and retains FP32
            // queries/accumulators in its 64-query tiled attention path.
            const bool reference_tiled = t->src[0]->ne[1] >= 64 && t->src[0]->type == GGML_TYPE_F32 &&
                    real(t->src[1]->type) && t->src[1]->type == t->src[2]->type;
            e = device_attention(describe(t), describe(t->src[0]), describe(t->src[1]), describe(t->src[2]),
                                 describe(t->src[3]), describe(t->src[5]), describe(t->src[4]), scale, bias, softcap, work.cpu_kv_rounding && !reference_tiled, flag);
            if (e) {
                break;
            }
            counts[t->op]++;
            continue;
        }
        if (t->op == GGML_OP_ROPE) {
            rotation_params p{};
            p.dims   = t->op_params[1];
            p.mode   = t->op_params[2];
            p.offset = t->op_params[15];
            std::copy_n(t->op_params + 11, 4, p.sections);
            std::memcpy(&p.base, t->op_params + 5, 4);
            if (work.cpu_kv_rounding && work.q8_activations && p.mode==0) {
                p.cpu_theta_step=std::pow(p.base,-2.f/p.dims);
            }
            std::memcpy(&p.freq_scale, t->op_params + 6, 4);
            std::memcpy(&p.magnitude, t->op_params + 8, 4);
            std::memcpy(&p.extrapolation, t->op_params + 7, sizeof(float));
            if (p.extrapolation != 0.f) {
                float fast, slow;
                std::memcpy(&fast, t->op_params + 9, sizeof(float));
                std::memcpy(&slow, t->op_params + 10, sizeof(float));
                ggml_rope_yarn_corr_dims(p.dims, t->op_params[4], p.base, fast, slow,
                                         ggml_rope_get_truncate(t), p.correction);
                p.magnitude *= 1.f + 0.1f * std::log(1.f / p.freq_scale);
            }
            e = device_rotate(describe(t), describe(t->src[0]), describe(t->src[1]), describe(t->src[2]), p);
            if (e) {
                break;
            }
            counts[t->op]++;
            continue;
        }
        if (t->op == GGML_OP_IM2COL) {
            const auto * v = t->op_params;
            image_params p = {
                { v[0], v[1] },
                { v[2], v[3] },
                { v[4], v[5] }
            };
            e = device_im2col(describe(t), describe(t->src[0]), describe(t->src[1]), p);
            if (e) {
                break;
            }
            counts[t->op]++;
            continue;
        }
        operation op;
        switch (t->op) {
            case GGML_OP_FILL: op=constant_fill; break;
            case GGML_OP_SUB: op=subtract; break;
            case GGML_OP_LOG: op=logarithm; break;
            case GGML_OP_RMS_NORM:
                op = rms;
                break;
            case GGML_OP_NORM:
                op = layer_norm;
                break;
            case GGML_OP_GLU:
                op = swiglu;
                break;
            case GGML_OP_ADD:
                op = add;
                break;
            case GGML_OP_MUL:
                op = multiply;
                break;
            case GGML_OP_SET_ROWS:
                op = scatter;
                break;
            case GGML_OP_GET_ROWS:
                op = gather;
                break;
            case GGML_OP_MUL_MAT:
                op = project;
                break;
            default:
                op = copy_values;
        }
        float eps = 0;
        std::memcpy(&eps, t->op_params, sizeof(eps));
        if (op == project && work.q8_activations &&
            (t->src[0]->type == GGML_TYPE_Q4_0 || t->src[0]->type == GGML_TYPE_Q8_0 ||
             (work.cpu_kv_rounding && (t->src[0]->type == GGML_TYPE_Q4_K || t->src[0]->type == GGML_TYPE_Q6_K))) &&
            t->src[1]->type == GGML_TYPE_F32) {
            // The pinned host BLAS backend expands packed weights for large
            // contiguous matrices. Its activations stay FP32. Match the CPU
            // reference used by this mode, including its smaller-row dot path.
            const bool fp32_single = work.fp32_decode && t->ne[1] == 1 && t->src[0]->buffer &&
                    !t->src[0]->view_src && ggml_backend_buffer_get_usage(t->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            const bool reference_blas = work.cpu_kv_rounding && t->ne[0] >= 32 &&
                (t->ne[1] >= 32 || fp32_single) && t->src[1]->ne[0] >= 32 &&
                ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t->src[1]) &&
                ggml_get_op_params_i32(t, 1) != GGML_HINT_SRC0_IS_HADAMARD;
            if (reference_blas && fp32_single) ++fp32_decode_projections;
            if (!reference_blas) {
                if (t->src[0]->type == GGML_TYPE_Q4_K || t->src[0]->type == GGML_TYPE_Q6_K) {
                    op = project_q8_k_input;
                } else {
                    op = work.cpu_kv_rounding ? project_q8_cpu_order : project_q8_input;
                }
            }
        }
        if (op == project && work.enabled && t->src[1]->ne[1] >= 8) {
            work.acquire(workspace_attempted);
            if (work.buffer) {
                e = device_blas_projection(work.handle, (float *) work.buffer->context, work.buffer->size, describe(t),
                                           describe(t->src[0]), describe(t->src[1]));
                if (e == 0) {
                    ++work.gemm;
                    ++counts[t->op];
                    continue;
                }
                if (e != -1) {
                    break;
                }
            }
            ++work.default_kernel;
        }
        if (op == swiglu) {
            eps = t->op_params[1];
        }
        e = device_execute(op, describe(t), describe(t->src[0]), describe(t->src[1]), eps, flag);
        if (e) {
            break;
        }
        if (op == project_q8_k_input) ++k_block_projections;
        counts[t->op]++;
    }
    const auto submitted = clock::now();
    int        sync      = device_finish();
    const auto ended     = clock::now();
    launch_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(submitted - start).count();
    fence_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(ended - submitted).count();
    if (!e) {
        e = sync;
    }
    if (e) {
        std::fprintf(stderr, "Kepler graph failed: %s\n", device_error(e));
        return GGML_STATUS_FAILED;
    }
    work.k_block_projections += k_block_projections;
    work.fp32_decode_projections += fp32_decode_projections;
    for (int i = 0; i < GGML_OP_COUNT; i++) {
        if (counts[i]) {
            completed[i] += counts[i];
        }
    }
    if (counts[GGML_OP_MUL_MAT] && std::getenv("KEPLER_DEVICE_PROOF")) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
            std::fprintf(stderr, "Kepler synchronized native projection graph: MUL_MAT=%u\n", counts[GGML_OP_MUL_MAT]);
        }
    }
    if (std::getenv("KEPLER_DEVICE_TRACE")) {
        std::fprintf(stderr, "Kepler device graph");
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (counts[i]) {
                std::fprintf(stderr, " %s=%u", ggml_op_name((ggml_op) i), counts[i]);
            }
        }
        std::fputc('\n', stderr);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_backend_t init(ggml_backend_dev_t d, const char *) {
    static ggml_guid id = { 0x76, 0x10, 0x2,  0xc3, 0x66, 0x20, 0xf1, 0xe3,
                            0xb3, 0x23, 0x40, 0x72, 0x31, 0xae, 0x17, 0x91 };
    ggml_backend_i   f{};
    f.get_name = [](ggml_backend_t) {
        return "Kepler";
    };
    f.free = [](ggml_backend_t b) {
        delete static_cast<workspace *>(b->context);
        report_stage("backend-free");
        delete b;
    };
    f.graph_compute = compute;
    auto * work     = new (std::nothrow) workspace;
    if (!work) {
        return nullptr;
    }
    auto * backend = new (std::nothrow) ggml_backend{ &id, f, d, work };
    if (!backend) {
        delete work;
    }
    return backend;
}
}  // namespace

extern "C" ggml_backend_reg_t ggml_backend_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        int major = 0, minor = 0;
        found = device_identity(gpu_name, sizeof gpu_name, pci_id, sizeof pci_id, &major, &minor) == 0;
        if (found) {
            std::fprintf(stderr, "CUDA10 backend: Device 0: %s, compute capability %d.%d, PCI %s\n", gpu_name, major,
                         minor, pci_id);
        }
        buffer_type.device         = &device;
        buffer_type.iface.get_name = [](ggml_backend_buffer_type_t) {
            // Ollama matches each buffer log to the device name from --list-devices.
            return ggml_backend_dev_name(buffer_type.device);
        };
        buffer_type.iface.get_alignment = [](ggml_backend_buffer_type_t) {
            return size_t(256);
        };
        buffer_type.iface.alloc_buffer = allocate;
        device.reg                     = &registry;
        device.iface.get_name          = [](ggml_backend_dev_t) {
            return "CUDA0";
        };
        device.iface.get_description = [](ggml_backend_dev_t) {
            return (const char *) gpu_name;
        };
        device.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        device.iface.get_memory = memory;
        device.iface.get_props  = [](ggml_backend_dev_t d, ggml_backend_dev_props * p) {
            *p             = {};
            p->name        = d->iface.get_name(d);
            p->description = d->iface.get_description(d);
            p->device_id   = pci_id;
            p->type        = d->iface.get_type(d);
            memory(d, &p->memory_free, &p->memory_total);
        };
        device.iface.init_backend    = init;
        device.iface.get_buffer_type = [](ggml_backend_dev_t) {
            return &buffer_type;
        };
        device.iface.supports_op   = supports;
        device.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
            return b == &buffer_type;
        };
        registry.api_version    = GGML_BACKEND_API_VERSION;
        registry.iface.get_name = [](ggml_backend_reg_t) {
            return "CUDA";
        };
        registry.iface.get_device_count = [](ggml_backend_reg_t) {
            return size_t(found);
        };
        registry.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "ggml_backend_get_features") == 0) {
                static auto features = +[](ggml_backend_reg_t) -> ggml_backend_feature * {
                    static ggml_backend_feature values[] = {
                        { "ARCHS",         "300"   },
                        { "NATIVE_CUDA10", "1"     },
                        { nullptr,         nullptr }
                    };
                    return values;
                };
                return reinterpret_cast<void *>(features);
            }
            if (std::strcmp(name,"kepler_resize_rgb_u8") == 0) return reinterpret_cast<void *>(resize_rgb);
            if (std::strcmp(name,"kepler_normalize_rgb_u8") == 0) return reinterpret_cast<void *>(normalize_rgb);
            if (std::strcmp(name, "kepler_record_host_submission") == 0) {
                return reinterpret_cast<void *>(record_host);
            }
            return std::strcmp(name, "kepler_report_cumulative") == 0 ? reinterpret_cast<void *>(report_stage) :
                                                                        nullptr;
        };
        registry.iface.get_device = [](ggml_backend_reg_t, size_t i) {
            return i == 0 ? &device : nullptr;
        };
    });
    return &registry;
}
