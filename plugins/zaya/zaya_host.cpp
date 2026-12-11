#include <rad_abi.h>
#include <rad_plugin.h>
#include "zaya_math.h"

namespace {
using namespace zaya_math;
template<class T> T* ptr(const RadArgs* a,int i) {
    const RadTensor* t=rad_arg_in(a,i);
    return t? static_cast<T*>(t->data):nullptr;
}
int dim(const RadArgs* a,int i,int d) { return int(rad_arg_in(a,i)->shape[d]); }
}

extern "C" int zaya_cca_host(const RadArgs* a,RadStream) {
    const auto* st=rad_arg_in(a,9);
    if (!st || st->rank!=3 || st->shape[1]!=History || st->shape[2]!=2) return RAD_E_SHAPE;
    const auto* q=ptr<Bf>(a,0);
    const auto* k=ptr<Bf>(a,1);
    const auto* vc=ptr<Bf>(a,2);
    const auto* vd=ptr<Bf>(a,3);
    const auto* dw=ptr<Bf>(a,4);
    const auto* db=ptr<Bf>(a,5);
    const auto* gw=ptr<Bf>(a,6);
    const auto* gb=ptr<Bf>(a,7);
    const auto* temp=ptr<Bf>(a,8);
    auto* store_state=ptr<Bf>(a,9);
    const auto* cu=ptr<int32_t>(a,10);
    const auto* slots=ptr<int32_t>(a,11);
    const auto* past=ptr<int32_t>(a,12);
    auto* oq=ptr<Bf>(a,13);
    auto* ok=ptr<Bf>(a,14);
    auto* ov=ptr<Bf>(a,15);
    for (int s=0;s<dim(a,11,0);++s) {
        if (slots[s]<0 || cu[s]==cu[s+1]) continue;
        if (slots[s]>=st->shape[0]) return RAD_E_INVAL;
        auto* state=store_state+size_t(slots[s])*History*2;
        if (!past[s]) std::memset(state,0,History*2*sizeof(Bf));
        for (int r=cu[s];r<cu[s+1];++r) {
            const Bf* qr=q+size_t(r)*Q;
            const Bf* kr=k+size_t(r)*K;
            for (int h=0;h<QH+KH;++h) {
                Bf before[H], now[H];
                float mixed[H], square[H];
                for(int d=0;d<H;++d) {
                    const int c=h*H+d;
                    const Bf cur=h<QH? qr[c]:kr[c-Q];
                    Bf* p=state+c*2;
                    before[d]=depthwise(p[0],p[1],dw+c*2,db[c]);
                    now[d]=depthwise(p[1],cur,dw+c*2,db[c]);
                    p[0]=p[1];
                    p[1]=cur;
                }
                for(int d=0;d<H;++d) {
                    const int c=h*H+d;
                    const Bf* w=gw+size_t(c)*H*2;
                    float x=load(gb[c]);
                    for (int j=0;j<H;++j) {
                        x=fmaf(load(before[j]),load(w[2*j]),x);
                        x=fmaf(load(now[j]),load(w[2*j+1]),x);
                    }
                    mixed[d]=bf(bf(x)+(h<QH?q_residual(qr,kr,h,d):k_residual(qr,kr,h-QH,d)));
                    square[d]=mixed[d]*mixed[d];
                }
                for (int stride=H/2;stride;stride/=2)
                    for (int d=0;d<stride;++d) square[d]+=square[d+stride];
                const float inv=bf(sqrtf(float(H))/fmaxf(bf(sqrtf(square[0])),0.0078125f));
                for (int d=0;d<H;++d) {
                    const float x=bf(mixed[d]*inv);
                    if(h<QH) oq[size_t(r)*Q+h*H+d]=store(x);
                    else ok[size_t(r)*K+(h-QH)*H+d]=store(x*load(temp[h-QH]));
                }
            }
            for (int d=0;d<HalfV;++d) {
                Bf* p=state+(C+d)*2;
                ov[size_t(r)*K+d]=vc[size_t(r)*HalfV+d];
                ov[size_t(r)*K+HalfV+d]=p[1];
                p[0]=p[1];
                p[1]=vd[size_t(r)*HalfV+d];
            }
        }
    }
    return RAD_OK;
}

extern "C" int zaya_residual_host(const RadArgs* a,RadStream) {
    const int n=dim(a,0,1), count=dim(a,0,0)*n;
    const auto* in=ptr<Bf>(a,0);
    const auto* hs=ptr<Bf>(a,1);
    const auto* hb=ptr<Bf>(a,2);
    const auto* rs=ptr<Bf>(a,3);
    const auto* rb=ptr<Bf>(a,4);
    auto* r=ptr<float>(a,5);
    for(int i=0;i<count;++i) {
        const int c=i%n;
        const float arm=affine_arm(in[i],hs[c],hb[c]);
        r[i]=rs?arm+(r[i]+load(rb[c]))*load(rs[c]):arm;
    }
    return RAD_OK;
}
extern "C" int zaya_route_in_host(const RadArgs* a,RadStream) {
    const int n=dim(a,0,1), count=dim(a,0,0)*n;
    auto* x=ptr<Bf>(a,0);
    const auto* bias=ptr<Bf>(a,1);
    auto* prev=ptr<Bf>(a,2);
    const auto* scale=ptr<Bf>(a,3);
    for(int i=0;i<count;++i) {
        const int c=i%n;
        const float v=bf(load(x[i])+load(bias[c]));
        x[i]=prev[i]=store(scale?v+bf(load(prev[i])*load(scale[c])):v);
    }
    return RAD_OK;
}
extern "C" int zaya_bias_gelu_host(const RadArgs* a,RadStream) {
    const int n=dim(a,0,1), count=dim(a,0,0)*n;
    auto* x=ptr<Bf>(a,0);
    const auto* bias=ptr<Bf>(a,1);
    for(int i=0;i<count;++i) {
        const float v=bf(load(x[i])+load(bias[i%n]));
        x[i]=store(0.5f*v*(1.0f+erff(v*0.7071067811865475f)));
    }
    return RAD_OK;
}
extern "C" int zaya_select_host(const RadArgs* a,RadStream) {
    const auto* x=ptr<Bf>(a,0);
    const auto* bias=ptr<float>(a,1);
    auto* id=ptr<int32_t>(a,2);
    auto* w=ptr<float>(a,3);
    for(int i=0;i<dim(a,0,0);++i) select(x+i*Classes,bias,id[i],w[i]);
    return RAD_OK;
}
