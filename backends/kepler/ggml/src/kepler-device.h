#pragma once
#include <stddef.h>
#include <stdint.h>

struct device_tensor {
    char *  data;
    int64_t ne[4];
    size_t  nb[4];
    int     type;
};

enum scalar_type { fp32, fp16, i32, i64, q8_0, q4_0, q4_k, q6_k, bf16_storage };

enum operation {
    copy_values,
    add,
    multiply,
    silu,
    rms,
    layer_norm,
    scatter,
    gather,
    project,
    swiglu,
    gelu_erf,
    gelu_tanh,
    project_q8_input,
    project_q8_cpu_order, project_q8_k_input, affine_scale, subtract, logarithm, constant_fill, clamp_value
};

extern "C" {
int  device_identity(char * name, size_t name_size, char * pci, size_t pci_size, int * major, int * minor);
int  device_free_memory(size_t * available, size_t * total);
int  device_alloc(void ** ptr, size_t bytes);
void device_release(void * ptr);
int  device_fill(void * target, int value, size_t bytes);
int  device_copy(void * target, const void * source, size_t bytes, int direction);
int  device_concat(device_tensor dst, device_tensor left, device_tensor right, int axis);
int  device_scale(device_tensor dst, device_tensor src, float scale, float bias);
int  device_execute(operation op, device_tensor out, device_tensor a, device_tensor b, float epsilon, int * validity);
const char * device_error(int code);
}

struct rotation_params {
    int   dims, mode, offset, sections[4];
    float base, freq_scale, magnitude, extrapolation, correction[2], cpu_theta_step;
};

extern "C" int device_rotate(device_tensor   dst,
                             device_tensor   src,
                             device_tensor   ids,
                             device_tensor   factors,
                             rotation_params p);
extern "C" int device_attention(device_tensor dst,
                                device_tensor q,
                                device_tensor k,
                                device_tensor v,
                                device_tensor mask,
                                device_tensor rows,
                                device_tensor sinks,
                                float         scale,
                                float         max_bias,
                                float         softcap,
                                bool          cpu_rounding,
                                int *         validity);

struct image_params {
    int stride[2], pad[2], dilation[2];
};

extern "C" int device_im2col(device_tensor dst, device_tensor filter, device_tensor image, image_params p);

extern "C" void * device_blas_create();
extern "C" void   device_blas_destroy(void *);
extern "C" int    device_blas_projection(void *        handle,
                                         float *       scratch,
                                         size_t        bytes,
                                         device_tensor out,
                                         device_tensor a,
                                         device_tensor b);
extern "C" int    device_blas_attention(void *        handle,
                                        float *       scratch,
                                        size_t        bytes,
                                        device_tensor out,
                                        device_tensor q,
                                        device_tensor k,
                                        device_tensor v,
                                        device_tensor mask,
                                        float         scale);

extern "C" int device_softmax(device_tensor dst,
                              device_tensor src,
                              device_tensor mask,
                              device_tensor sinks,
                              float         scale,
                              float         bias);

enum class unary_kind {
    abs, sgn, neg, step, tanh, elu, relu, sigmoid, gelu, gelu_quick, silu,
    hardswish, hardsigmoid, exp, expm1, softplus, gelu_erf, xielu, floor, ceil, round, trunc
};
struct unary_parameters { float alpha_n, alpha_p, beta, eps; };
extern "C" int device_reduce(device_tensor out,device_tensor in,bool prefix);
extern "C" int device_rank(device_tensor out,device_tensor in,bool desc);
extern "C" int device_clamp(device_tensor out,device_tensor in,float lo,float hi);
struct padding_offsets { int left[4]; };
extern "C" int device_pad(device_tensor out, device_tensor in, padding_offsets padding, bool circular);
extern "C" int  device_arange(device_tensor out, float start, float step);
enum class glu_kind { reglu, geglu, swiglu, swiglu_oai, geglu_erf, geglu_quick, swiglu_clamp };
extern "C" int device_glu(device_tensor out, device_tensor gate, device_tensor up, glu_kind kind,
                          bool swapped, float alpha, float limit);
extern "C" int device_unary(device_tensor dst, device_tensor src, unary_kind kind, unary_parameters params);
extern "C" int device_ssm_conv(device_tensor dst, device_tensor src, device_tensor weights);
extern "C" int device_delta_net(device_tensor dst, device_tensor q, device_tensor k, device_tensor v,
                                device_tensor gate, device_tensor beta, device_tensor state, int snapshots);
extern "C" int device_argmax(device_tensor dst, device_tensor src);
struct rgb_parameters { float mean[3], deviation[3]; };
extern "C" int device_rgb_normalize(const uint8_t *input, float *output, size_t elements, rgb_parameters parameters);
extern "C" int device_resample_axis(const uint8_t *src,uint8_t *dst,int src_width,int out_width,int out_height,
                                    bool vertical,int taps,const int *bounds,const int32_t *weights);
extern "C" int device_interpolate(device_tensor dst,device_tensor src,int mode,bool align,bool antialias);
